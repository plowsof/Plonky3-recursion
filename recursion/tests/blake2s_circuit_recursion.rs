//! A circuit proof made with BLAKE2s everywhere (non-hiding BLAKE2s Merkle trees and a BLAKE2s
//! transcript) checked inside a second BLAKE2s recursion circuit: the layer a proof of proofs of
//! proofs needs. The first circuit hashes its public inputs and exports the digest as its
//! statement; the second checks the first's proof against that statement, with the relation taken
//! from the retained verifier. A changed sibling, or a changed statement, fails.

use p3_circuit::ops::NpoTypeId;
use p3_circuit::ops::{ByteHash, DIGEST_LIMBS, bytes_to_limbs, generate_recompose_trace};
use p3_circuit::{CircuitBuilder, ExprId, StatementExport};
use p3_circuit_prover::batch_stark_prover::{
    BatchStarkProver, Blake2sCompressAirBuilder, Blake2sCompressPreprocessor, CircuitVerifier,
    Blake2sCompressProver, recompose_air_builders,
};
use p3_circuit_prover::common::{NpoAirBuilder, NpoPreprocessor};
use p3_circuit_prover::{
    ConstraintProfile, RecomposePreprocessor, StatementAirBuilder, StatementPreprocessor,
    StatementProver, TablePacking,
};
use p3_commit::ExtensionMmcs;
use p3_dft::Radix2DitParallel;
use p3_field::PrimeCharacteristicRing;
use p3_field::extension::BinomialExtensionField;
use p3_fri::{FriParameters, TwoAdicFriPcs};
use p3_koala_bear::KoalaBear;
use p3_lookup::logup::LogUpGadget;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_recursion::pcs::fri::{
    ByteCapTargets, FriProofTargets, FriVerifierParams, InputProofTargets, RecByteMmcs,
    RecExtensionValMmcs, Witness,
};
use p3_recursion::pcs::restore_fri_query_paths_with;
use p3_recursion::verifier::trusted_batch_tables;
use p3_recursion::{
    Blake2sFieldChallenger, OpeningTranscript, Poseidon2Config, observe_opened_values,
    replay_trusted_batch_layer_transcript, verify_trusted_p3_batch_proof_circuit_with_challenger,
};
use p3_symmetric::{CompressionFunctionFromHasher, CryptographicHasher, SerializingHasher};
use p3_uni_stark::StarkConfig;
use pq_blake2s_hash::Blake2sHash;
use pq_blake2s_hash::challenger::Blake2sChallenger;

type F = KoalaBear;
type EF = BinomialExtensionField<F, 8>;
const D: usize = 8;
const DIGEST: usize = 32;

type Hash = SerializingHasher<Blake2sHash>;
type Compress = CompressionFunctionFromHasher<Blake2sHash, 2, DIGEST>;
type ValMmcs = MerkleTreeMmcs<F, u8, Hash, Compress, 2, DIGEST>;
type ChallengeMmcs = ExtensionMmcs<F, EF, ValMmcs>;
type Challenger = Blake2sChallenger<F>;
type Dft = Radix2DitParallel<F>;
type Pcs = TwoAdicFriPcs<F, Dft, ValMmcs, ChallengeMmcs>;
type Config = StarkConfig<Pcs, EF, Challenger>;

type RecVal = RecByteMmcs<F, Hash, Compress>;
type InnerFri = FriProofTargets<
    F,
    EF,
    RecExtensionValMmcs<F, EF, DIGEST, RecVal>,
    InputProofTargets<F, EF, RecVal>,
    Witness<F>,
>;

fn val_mmcs() -> ValMmcs {
    ValMmcs::new(Hash::new(Blake2sHash), Compress::new(Blake2sHash), 0)
}

fn fri_params() -> FriParameters<ChallengeMmcs> {
    FriParameters::new_testing(ChallengeMmcs::new(val_mmcs()), 0)
}

fn config() -> Config {
    Config::new(
        Pcs::new(Dft::default(), val_mmcs(), fri_params()),
        Challenger::new(Vec::new()),
    )
}

/// The NPO plugins both layers use, in the order the table provers are registered.
fn plugins(
    schema: &p3_circuit::StatementSchema,
) -> (
    Vec<Box<dyn NpoPreprocessor<F>>>,
    Vec<Box<dyn NpoAirBuilder<Config, D>>>,
) {
    let preprocessors: Vec<Box<dyn NpoPreprocessor<F>>> = vec![
        Box::new(Blake2sCompressPreprocessor),
        Box::new(RecomposePreprocessor::new(true)),
        Box::new(StatementPreprocessor::new(schema.clone())),
    ];
    let mut air_builders: Vec<Box<dyn NpoAirBuilder<Config, D>>> =
        vec![Box::new(Blake2sCompressAirBuilder::<D>)];
    air_builders.extend(recompose_air_builders(1, true));
    air_builders.push(Box::new(StatementAirBuilder::<D>::new(schema.clone())));
    (preprocessors, air_builders)
}

fn prover(schema: &p3_circuit::StatementSchema) -> BatchStarkProver<Config> {
    let packing = TablePacking::new(4, 4).with_npo_min_height(NpoTypeId::statement(), 32);
    let mut prover = BatchStarkProver::new(config()).with_table_packing(packing);
    prover.register_table_prover(Box::new(Blake2sCompressProver::<D>));
    prover.register_recompose_table::<D>(true);
    prover.register_table_prover(Box::new(StatementProver::<D>::new(schema.clone())));
    prover
}

#[test]
fn a_blake2s_circuit_proof_verifies_in_a_blake2s_circuit() {
    // The first layer: hash five public inputs, export the digest.
    let mut b = CircuitBuilder::<EF>::new();
    b.enable_blake2s_compress::<F>();
    b.enable_recompose::<F>(generate_recompose_trace::<F, EF>);
    let message: Vec<ExprId> = (0..5).map(|_| b.public_input()).collect();
    let digest = b
        .byte_hash_field_elements::<F>(ByteHash::Blake2s, &message)
        .unwrap();
    let exports: Vec<_> = digest.iter().map(|&t| StatementExport::Base(t)).collect();
    let schema = b.set_statement_exports::<F>(&exports).unwrap();
    let first = b.build().unwrap();
    let values: Vec<F> = (1..=5).map(F::from_u32).collect();
    let statement: Vec<F> =
        bytes_to_limbs(&Hash::new(Blake2sHash).hash_iter(values.iter().copied()))
            .into_iter()
            .map(F::from_u16)
            .collect();
    let (preprocessors, air_builders) = plugins(&schema);
    let prepared = prover(&schema)
        .prepare_circuit::<EF, D>(
            &first,
            &preprocessors,
            &air_builders,
            ConstraintProfile::Standard,
        )
        .unwrap();
    let mut runner = first.runner();
    runner
        .set_public_inputs(&values.iter().map(|&v| EF::from(v)).collect::<Vec<_>>())
        .unwrap();
    let proof = prepared.prove(&runner.run().unwrap()).unwrap();
    let verifier = prepared.verifier();
    verifier.verify(&proof, &statement).unwrap();

    // The verifier saved as a pin and rebuilt from it, without the circuit, checks the same proof.
    let pin = postcard::to_allocvec(&verifier.pin().unwrap()).unwrap();
    let rebuilt =
        CircuitVerifier::<Config>::from_pin(config(), postcard::from_bytes(&pin).unwrap()).unwrap();
    rebuilt.verify(&proof, &statement).unwrap();
    let mut wrong = statement.clone();
    wrong[0] += F::ONE;
    assert!(rebuilt.verify(&proof, &wrong).is_err(), "the rebuilt verifier took a changed statement");

    // The second layer: the first's proof checked in a circuit.
    let fri = fri_params();
    let params = FriVerifierParams::with_mmcs(
        fri.log_blowup,
        fri.log_final_poly_len,
        fri.max_log_arity,
        fri.commit_proof_of_work_bits,
        fri.query_proof_of_work_bits,
        fri.num_queries,
        // Unused: the Merkle trees hash with BLAKE2s.
        Poseidon2Config::KOALA_BEAR_D4_W16,
    )
    .with_byte_hash(ByteHash::Blake2s);
    let mut b = CircuitBuilder::<EF>::new();
    b.enable_blake2s_compress::<F>();
    b.enable_recompose::<F>(generate_recompose_trace::<F, EF>);
    let challenger = Blake2sFieldChallenger::new::<F, EF>(&mut b).unwrap();
    let (inputs, op_ids) = verify_trusted_p3_batch_proof_circuit_with_challenger::<
        Config,
        ByteCapTargets<F>,
        InputProofTargets<F, EF, RecVal>,
        InnerFri,
        LogUpGadget,
        _,
        D,
    >(
        &verifier,
        &mut b,
        &proof,
        &statement,
        &params,
        &LogUpGadget::new(),
        challenger,
    )
    .unwrap();
    assert!(
        op_ids.is_empty(),
        "BLAKE2s openings take their siblings as private inputs"
    );
    let second = b.build().unwrap();

    let mut wrong = statement.clone();
    wrong[0] += F::ONE;
    let mut b2 = CircuitBuilder::<EF>::new();
    b2.enable_blake2s_compress::<F>();
    b2.enable_recompose::<F>(generate_recompose_trace::<F, EF>);
    let challenger2 = Blake2sFieldChallenger::new::<F, EF>(&mut b2).unwrap();
    assert!(
        verify_trusted_p3_batch_proof_circuit_with_challenger::<
            Config,
            ByteCapTargets<F>,
            InputProofTargets<F, EF, RecVal>,
            InnerFri,
            LogUpGadget,
            _,
            D,
        >(
            &verifier,
            &mut b2,
            &proof,
            &wrong,
            &params,
            &LogUpGadget::new(),
            challenger2
        )
        .is_err(),
        "a changed statement verified"
    );

    let tables = trusted_batch_tables::<Config, D>(&verifier, &statement).unwrap();
    let (public, mut private) =
        inputs.pack_values(&tables.public_values, &proof.proof, verifier.common_data());
    let advice = private.len();
    let OpeningTranscript {
        mut challenger,
        commitments_with_opening_points,
    } = replay_trusted_batch_layer_transcript::<Config, D>(&verifier, &proof, &statement).unwrap();
    observe_opened_values::<Config>(
        &mut challenger,
        &commitments_with_opening_points,
        fri.batch_proof_of_work_bits,
    );
    let claims: Vec<_> = commitments_with_opening_points
        .iter()
        .cloned()
        .map(Into::into)
        .collect();
    let paths = restore_fri_query_paths_with(
        &fri,
        &val_mmcs(),
        &val_mmcs(),
        &proof.proof.opening_proof,
        &mut challenger,
        &claims,
    )
    .expect("the paths restore");
    for query in &paths {
        for path in query.input.iter().chain(&query.commit_phase) {
            for sibling in path {
                private.extend(bytes_to_limbs(sibling).into_iter().map(EF::from_u16));
            }
        }
    }
    assert!(private.len() > advice, "the proof has siblings");
    assert_eq!((private.len() - advice) % DIGEST_LIMBS, 0);

    let run = |public: &[EF], private: &[EF]| {
        let mut runner = second.runner();
        runner
            .set_public_inputs(public)
            .map_err(|e| format!("{e:?}"))?;
        runner
            .set_private_inputs(private)
            .map_err(|e| format!("{e:?}"))?;
        runner.run().map_err(|e| format!("{e:?}"))
    };
    let traces = run(&public, &private).expect("the first layer's proof verifies in the circuit");
    let compressions = traces
        .non_primitive_traces
        .get(&NpoTypeId::blake2s_compress())
        .map_or(0, |t| t.rows());
    println!(
        "second layer: {} public and {} private inputs, {compressions} BLAKE2s compressions",
        public.len(),
        private.len()
    );
    for at in [advice, private.len() - 1] {
        let mut bad = private.clone();
        bad[at] += EF::ONE;
        assert!(run(&public, &bad).is_err(), "a changed sibling verified");
    }
}
