//! In-circuit openings of a BLAKE2s `MerkleTreeMmcs` batch commitment over KoalaBear, the hash
//! and field of the post-quantum migration proofs: each index runs, tampering does not, and one
//! opening is proved and verified with the BLAKE2s compression table, in a degree-8 circuit.

use blake2::{Blake2s256, Digest};
use p3_circuit::ops::{ByteHash, DIGEST_LIMBS, bytes_to_limbs};
use p3_circuit::{Circuit, CircuitBuilder, ExprId};
use p3_circuit_prover::batch_stark_prover::{
    BatchStarkProver, Blake2sCompressAirBuilder, Blake2sCompressPreprocessor, Blake2sCompressProver,
};
use p3_circuit_prover::common::{NpoAirBuilder, NpoPreprocessor};
use p3_circuit_prover::{ConstraintProfile, config};
use p3_commit::Mmcs;
use p3_field::PrimeCharacteristicRing;
use p3_field::extension::BinomialExtensionField;
use p3_koala_bear::KoalaBear;
use p3_matrix::Matrix;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{CompressionFunctionFromHasher, CryptographicHasher, SerializingHasher};

type F = KoalaBear;
type EF = BinomialExtensionField<KoalaBear, 8>;
const D: usize = 8;

/// BLAKE2s-256 as a byte hasher, as the migration prover uses it.
#[derive(Clone, Copy, Debug)]
struct Blake2sHash;

impl CryptographicHasher<u8, [u8; 32]> for Blake2sHash {
    fn hash_iter<I: IntoIterator<Item = u8>>(&self, input: I) -> [u8; 32] {
        let bytes: Vec<u8> = input.into_iter().collect();
        Blake2s256::digest(&bytes).into()
    }

    fn hash_iter_slices<'a, I: IntoIterator<Item = &'a [u8]>>(&self, input: I) -> [u8; 32] {
        let mut h = Blake2s256::new();
        input.into_iter().for_each(|s| h.update(s));
        h.finalize().into()
    }
}

type NativeMmcs = MerkleTreeMmcs<
    F,
    u8,
    SerializingHasher<Blake2sHash>,
    CompressionFunctionFromHasher<Blake2sHash, 2, 32>,
    2,
    32,
>;

type Shape = &'static [(usize, usize)];
/// Two tallest matrices, then one at each lower level; odd heights pad as natively.
const SHAPE: Shape = &[(12, 9), (12, 2), (6, 21), (3, 1)];
const LOG_MAX: usize = 4;

fn matrices() -> Vec<RowMajorMatrix<F>> {
    SHAPE
        .iter()
        .enumerate()
        .map(|(m, &(height, width))| {
            let values = (0..(width * height) as u32)
                .map(|i| F::from_u32((i + 1).wrapping_mul(2_654_435_761 ^ m as u32) >> 4))
                .collect();
            RowMajorMatrix::new(values, width)
        })
        .collect()
}

struct Opening {
    rows: Vec<Vec<F>>,
    siblings: Vec<[u8; 32]>,
    cap: Vec<[u8; 32]>,
}

fn opening(cap_height: usize, index: usize) -> Opening {
    let mmcs = NativeMmcs::new(
        SerializingHasher::new(Blake2sHash),
        CompressionFunctionFromHasher::new(Blake2sHash),
        cap_height,
    );
    let matrices = matrices();
    let dims: Vec<_> = matrices.iter().map(Matrix::dimensions).collect();
    let (commitment, data) = mmcs.commit(matrices);
    let opened = mmcs.open_batch(index, &data);
    mmcs.verify_batch(&commitment, &dims, index, (&opened).into())
        .expect("the native opening verifies");
    Opening {
        rows: opened.opened_values.clone(),
        siblings: opened.opening_proof.clone(),
        cap: commitment.roots().to_vec(),
    }
}

fn circuit(cap_height: usize) -> Circuit<EF> {
    let mut builder = CircuitBuilder::<EF>::new();
    builder.enable_blake2s_compress::<F>();
    let mut inputs = |n: usize| -> Vec<ExprId> { (0..n).map(|_| builder.public_input()).collect() };
    let rows: Vec<Vec<ExprId>> = SHAPE.iter().map(|&(_, width)| inputs(width)).collect();
    let bits = inputs(LOG_MAX);
    let siblings: Vec<Vec<ExprId>> = (0..LOG_MAX - cap_height).map(|_| inputs(DIGEST_LIMBS)).collect();
    let cap: Vec<Vec<ExprId>> = (0..1 << cap_height).map(|_| inputs(DIGEST_LIMBS)).collect();
    let heights: Vec<usize> = SHAPE.iter().map(|&(h, _)| h).collect();
    builder
        .verify_byte_hash_mmcs_opening::<F>(ByteHash::Blake2s, &rows, &heights, &bits, &siblings, &cap)
        .unwrap();
    builder.build().unwrap()
}

fn public(opening: &Opening, index: usize) -> Vec<EF> {
    let digest = |d: &[u8; 32]| bytes_to_limbs(d).into_iter().map(EF::from_u16);
    opening
        .rows
        .iter()
        .flatten()
        .map(|&x| EF::from(x))
        .chain((0..LOG_MAX).map(|i| EF::from_bool(index >> i & 1 == 1)))
        .chain(opening.siblings.iter().flat_map(digest))
        .chain(opening.cap.iter().flat_map(digest))
        .collect()
}

fn runs(circuit: &Circuit<EF>, values: &[EF]) -> bool {
    let mut runner = circuit.runner();
    runner.set_public_inputs(values).is_ok() && runner.run().is_ok()
}

#[test]
fn every_index_runs_and_tampering_does_not() {
    for cap_height in [0, 1] {
        let circuit = circuit(cap_height);
        for index in 0..12 {
            let honest = opening(cap_height, index);
            assert!(runs(&circuit, &public(&honest, index)), "index {index}");

            let mut wrong_row = opening(cap_height, index);
            wrong_row.rows[SHAPE.len() - 1][0] += F::ONE;
            assert!(!runs(&circuit, &public(&wrong_row, index)));

            let mut wrong_sibling = opening(cap_height, index);
            wrong_sibling.siblings[0][31] ^= 0x80;
            assert!(!runs(&circuit, &public(&wrong_sibling, index)));

            assert!(!runs(&circuit, &public(&honest, index ^ 0b10)));
        }
    }
}

#[test]
fn an_opening_proves_and_verifies() {
    let circuit = circuit(1);
    let values = public(&opening(1, 5), 5);
    let preprocessors: Vec<Box<dyn NpoPreprocessor<F>>> = vec![Box::new(Blake2sCompressPreprocessor)];
    let air_builders: Vec<Box<dyn NpoAirBuilder<config::KoalaBearConfig, D>>> =
        vec![Box::new(Blake2sCompressAirBuilder::<D>)];
    let mut prover = BatchStarkProver::new(config::koala_bear());
    prover.register_table_prover(Box::new(Blake2sCompressProver::<D>));
    let prepared = prover
        .prepare_circuit::<EF, D>(&circuit, &preprocessors, &air_builders, ConstraintProfile::Standard)
        .unwrap();
    let mut runner = circuit.runner();
    runner.set_public_inputs(&values).unwrap();
    let traces = runner.run().unwrap();
    let blake2s_rows = traces
        .non_primitive_traces
        .get(&p3_circuit::ops::NpoTypeId::blake2s_compress())
        .map_or(0, |t| t.rows());
    println!("BLAKE2s compressions: {blake2s_rows}");
    let proof = prepared.prove(&traces).unwrap();
    prepared.verifier().verify(&proof, &[]).unwrap();
}
