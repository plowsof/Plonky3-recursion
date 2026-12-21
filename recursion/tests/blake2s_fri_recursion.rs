//! Recursive verification of a batch-STARK proof whose FRI commitments are hiding BLAKE2s
//! Merkle trees and whose transcript is the BLAKE2s field challenger: the configuration of the
//! post-quantum migration proofs, at test size. The honest proof runs; a changed sibling digest
//! or salt does not.

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_batch_stark::{ProverData, StarkInstance, prove_batch, verify_batch};
use p3_circuit::CircuitBuilder;
use p3_circuit::ops::{DIGEST_LIMBS, bytes_to_limbs, generate_recompose_trace};
use p3_circuit_prover::batch_stark_prover::{
    BatchStarkProver, Blake2sCompressAirBuilder, Blake2sCompressPreprocessor, Blake2sCompressProver,
    recompose_air_builders,
};
use p3_circuit_prover::common::{NpoAirBuilder, NpoPreprocessor};
use p3_circuit_prover::{ConstraintProfile, RecomposePreprocessor, config};
use p3_commit::ExtensionMmcs;
use p3_dft::Radix2DitParallel;
use p3_field::extension::BinomialExtensionField;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_fri::{FriParameters, HidingFriPcs};
use p3_koala_bear::KoalaBear;
use p3_lookup::logup::LogUpGadget;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::{MerkleTreeHidingMmcs, MerkleTreeMmcs};
use p3_recursion::pcs::fri::{
    ByteCapTargets, FriVerifierParams, HidingFriProofTargets, InputProofTargets,
    RecByteHidingMmcs, RecExtensionValMmcs, Witness,
};
use p3_recursion::pcs::restore_hiding_fri_query_paths_with;
use p3_recursion::{
    BatchStarkVerifierInputsBuilder, Blake2sFieldChallenger, OpeningTranscript, Poseidon2Config,
    merge_hiding_random_openings, observe_opened_values, replay_batch_stark_transcript,
    verify_batch_circuit_with_challenger,
};
use p3_symmetric::{CompressionFunctionFromHasher, SerializingHasher};
use p3_uni_stark::StarkConfig;
use pq_blake2s_hash::Blake2sHash;
use pq_blake2s_hash::challenger::Blake2sChallenger;
use rand::SeedableRng;
use rand::rngs::StdRng;

type F = KoalaBear;
type EF = BinomialExtensionField<F, 8>;
const SALT_ELEMS: usize = 4;
const DIGEST: usize = 32;
/// Random codewords the hiding PCS adds; one per extension coefficient.
const RANDOM_CODEWORDS: usize = 8;

type Hash = SerializingHasher<Blake2sHash>;
type Compress = CompressionFunctionFromHasher<Blake2sHash, 2, DIGEST>;
type ValMmcs = MerkleTreeHidingMmcs<F, u8, Hash, Compress, StdRng, 2, DIGEST, SALT_ELEMS>;
type Tree = MerkleTreeMmcs<F, u8, Hash, Compress, 2, DIGEST>;
type ChallengeMmcs = ExtensionMmcs<F, EF, ValMmcs>;
type Challenger = Blake2sChallenger<F>;
type Dft = Radix2DitParallel<F>;
type Pcs = HidingFriPcs<F, Dft, ValMmcs, ChallengeMmcs, StdRng>;
type Config = StarkConfig<Pcs, EF, Challenger>;

type RecVal = RecByteHidingMmcs<F, SALT_ELEMS, Hash, Compress, StdRng>;
type InnerFri = HidingFriProofTargets<
    F,
    EF,
    RecExtensionValMmcs<F, EF, DIGEST, RecVal>,
    InputProofTargets<F, EF, RecVal>,
    Witness<F>,
>;

#[derive(Clone, Copy)]
struct AddAir;

impl<Val: Field> BaseAir<Val> for AddAir {
    fn width(&self) -> usize {
        3
    }
}

impl<AB: AirBuilder> Air<AB> for AddAir
where
    AB::F: Field,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row = main.current_slice();
        builder.assert_zero(row[0] + row[1] - row[2]);
    }
}

fn add_trace(rows: usize) -> RowMajorMatrix<F> {
    let mut values = Vec::with_capacity(rows * 3);
    for i in 0..rows {
        let a = F::from_usize(i);
        let b = F::from_usize(3 * i + 1);
        values.extend([a, b, a + b]);
    }
    RowMajorMatrix::new(values, 3)
}

fn val_mmcs(seed: u64) -> ValMmcs {
    ValMmcs::new(Hash::new(Blake2sHash), Compress::new(Blake2sHash), 0, StdRng::seed_from_u64(seed))
}

fn fri_params(seed: u64) -> FriParameters<ChallengeMmcs> {
    FriParameters::new_testing(ChallengeMmcs::new(val_mmcs(seed)), 0)
}

fn config(seed: u64) -> Config {
    Config::new(
        Pcs::new(Dft::default(), val_mmcs(seed), fri_params(seed + 1), RANDOM_CODEWORDS, StdRng::seed_from_u64(seed + 2)),
        Challenger::new(Vec::new()),
    )
}

#[test]
fn blake2s_hiding_fri_proof_verifies_in_circuit() {
    let air = AddAir;
    let trace = add_trace(1 << 6);
    let pvs = vec![vec![]];

    let prover_config = config(10);
    let instances = vec![StarkInstance { air: &air, trace: &trace, public_values: vec![] }];
    let prover_data = ProverData::from_instances(&prover_config, &instances).unwrap();
    let common = &prover_data.common;
    let proof = prove_batch(&prover_config, &instances, &prover_data).unwrap();
    verify_batch(&prover_config, &[air], &proof, &pvs, common).unwrap();

    // The circuit.
    let verifier_config = config(20);
    let fri = fri_params(30);
    let fri_verifier_params = FriVerifierParams::with_mmcs(
        fri.log_blowup,
        fri.log_final_poly_len,
        fri.max_log_arity,
        fri.commit_proof_of_work_bits,
        fri.query_proof_of_work_bits,
        fri.num_queries,
        // Unused: the Merkle trees hash with BLAKE2s.
        Poseidon2Config::KOALA_BEAR_D4_W16,
    )
    .with_byte_hash(p3_circuit::ops::ByteHash::Blake2s);

    let mut builder = CircuitBuilder::<EF>::new();
    builder.enable_blake2s_compress::<F>();
    builder.enable_recompose::<F>(generate_recompose_trace::<F, EF>);
    let lookup_gadget = LogUpGadget::new();
    let verifier_inputs =
        BatchStarkVerifierInputsBuilder::<Config, ByteCapTargets<F>, InnerFri>::allocate(
            &mut builder,
            &proof,
            common,
            &[0],
        )
        .unwrap();
    let challenger = Blake2sFieldChallenger::new::<F, EF>(&mut builder).unwrap();
    let op_ids = verify_batch_circuit_with_challenger(
        &verifier_config,
        &[air],
        &mut builder,
        &verifier_inputs.proof_targets,
        &verifier_inputs.air_public_targets,
        &fri_verifier_params,
        &verifier_inputs.common_data,
        &lookup_gadget,
        challenger,
    )
    .unwrap();
    assert!(op_ids.is_empty(), "BLAKE2s openings take their siblings as private inputs");
    let circuit = builder.build().unwrap();
    let (public_inputs, mut private_inputs) = verifier_inputs.pack_values(&pvs, &proof, common);
    let advice_len = private_inputs.len();

    // The sibling digests, restored from the pruned proof by replaying the native transcript.
    let OpeningTranscript { mut challenger, mut commitments_with_opening_points } =
        replay_batch_stark_transcript(&[air], &verifier_config, &proof, &pvs, common, &lookup_gadget)
            .expect("the transcript replays")
            .0;
    merge_hiding_random_openings::<Config>(&mut commitments_with_opening_points, &proof.opening_proof.0)
        .expect("the random openings match");
    observe_opened_values::<Config>(&mut challenger, &commitments_with_opening_points, 0);
    let claims: Vec<_> = commitments_with_opening_points.iter().cloned().map(Into::into).collect();
    let tree = Tree::new(Hash::new(Blake2sHash), Compress::new(Blake2sHash), 0);
    let paths = restore_hiding_fri_query_paths_with(
        &fri_params(40),
        &val_mmcs(41),
        &tree,
        &tree,
        &proof.opening_proof.1,
        &mut challenger,
        &claims,
    )
    .expect("the salted paths restore");
    for query in &paths {
        for path in query.input.iter().chain(&query.commit_phase) {
            for sibling in path {
                private_inputs.extend(bytes_to_limbs(sibling).into_iter().map(EF::from_u16));
            }
        }
    }
    let sibling_count: usize =
        paths.iter().map(|q| q.input.iter().chain(&q.commit_phase).map(Vec::len).sum::<usize>()).sum();
    assert_eq!(private_inputs.len(), advice_len + sibling_count * DIGEST_LIMBS);

    let run = |private: &[EF]| {
        let mut runner = circuit.runner();
        runner.set_public_inputs(&public_inputs).unwrap();
        runner.set_private_inputs(private).map_err(|e| format!("{e:?}"))?;
        runner.run().map(|_| ()).map_err(|e| format!("{e:?}"))
    };
    run(&private_inputs).expect("the honest proof verifies");

    // Prove the verification circuit's run with the BLAKE2s compression table, then verify.
    let mut runner = circuit.runner();
    runner.set_public_inputs(&public_inputs).unwrap();
    runner.set_private_inputs(&private_inputs).unwrap();
    let traces = runner.run().unwrap();
    let compressions = traces
        .non_primitive_traces
        .get(&p3_circuit::ops::NpoTypeId::blake2s_compress())
        .map_or(0, |t| t.rows());
    let preprocessors: Vec<Box<dyn NpoPreprocessor<F>>> =
        vec![Box::new(Blake2sCompressPreprocessor), Box::new(RecomposePreprocessor::new(true))];
    let mut air_builders: Vec<Box<dyn NpoAirBuilder<config::KoalaBearConfig, 8>>> =
        vec![Box::new(Blake2sCompressAirBuilder::<8>)];
    air_builders.extend(recompose_air_builders(1, true));
    let mut prover = BatchStarkProver::new(config::koala_bear());
    prover.register_table_prover(Box::new(Blake2sCompressProver::<8>));
    prover.register_recompose_table::<8>(true);
    let prepared = prover
        .prepare_circuit::<EF, 8>(&circuit, &preprocessors, &air_builders, ConstraintProfile::Standard)
        .unwrap();
    let start = std::time::Instant::now();
    let outer = prepared.prove(&traces).unwrap();
    let prove_time = start.elapsed();
    prepared.verifier().verify(&outer, &[]).unwrap();
    println!("BLAKE2s compressions: {compressions}, outer proof in {prove_time:?}");

    // A changed sibling digest fails: the first one (an input batch path) and the last one (a
    // commit-phase path).
    for at in [advice_len, private_inputs.len() - 1] {
        let mut bad_sibling = private_inputs.clone();
        bad_sibling[at] += EF::ONE;
        assert!(run(&bad_sibling).is_err(), "a changed sibling limb {at} must not verify");
    }

    // A changed salt (the first salt value) fails.
    assert!(advice_len > 0, "the hiding tree has salts");
    let mut bad_salt = private_inputs.clone();
    bad_salt[advice_len - 1] += EF::ONE;
    assert!(run(&bad_salt).is_err(), "a changed salt must not verify");
}
