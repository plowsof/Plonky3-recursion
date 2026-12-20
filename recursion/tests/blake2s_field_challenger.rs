//! The BLAKE2s field transcript in a circuit draws what the native `Blake2sChallenger` draws.

use p3_challenger::{CanObserve, CanSample, CanSampleBits, FieldChallenger, GrindingChallenger};
use p3_circuit::CircuitBuilder;
use p3_circuit::ops::generate_recompose_trace;
use p3_field::extension::BinomialExtensionField;
use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
use p3_koala_bear::KoalaBear;
use p3_recursion::{Blake2sFieldChallenger, RecursiveChallenger};
use pq_blake2s_hash::challenger::Blake2sChallenger;

type F = KoalaBear;
type EF = BinomialExtensionField<F, 8>;

/// Observed values: zero, p - 1 and values next to the 2^24 edge of the canonical check.
fn values() -> Vec<F> {
    [0u32, 1, 0x7f00_0000, 0x00ff_ffff, 0x0100_0000, 0x7eff_ffff, 123_456_789].into_iter().map(F::from_u32).collect()
}

fn ext(seed: u32) -> EF {
    EF::from_basis_coefficients_fn(|i| F::from_u32(seed.wrapping_mul(2_654_435_761).wrapping_add(i as u32 * 97)))
}

/// Builds the script, returns the circuit and the private inputs it takes.
fn script(pow_bits: usize) -> (p3_circuit::Circuit<EF>, Vec<EF>) {
    let mut native = Blake2sChallenger::<F>::new(Vec::new());
    let mut builder = CircuitBuilder::<EF>::new();
    builder.enable_blake2s_compress::<F>();
    builder.enable_recompose::<F>(generate_recompose_trace::<F, EF>);
    let mut circuit = Blake2sFieldChallenger::new::<F, EF>(&mut builder).unwrap();
    let mut inputs = vec![];

    for (round, v) in values().into_iter().enumerate() {
        let t = builder.alloc_private_input("observed");
        inputs.push(EF::from(v));
        native.observe(v);
        RecursiveChallenger::<F, EF>::observe(&mut circuit, &mut builder, t);
        // samples of every kind, from every position in a digest
        let want: F = native.sample();
        let got = RecursiveChallenger::<F, EF>::sample(&mut circuit, &mut builder);
        let want = builder.define_const(EF::from(want));
        builder.connect(got, want);
        let bits = 3 + 4 * round;
        let want = native.sample_bits(bits);
        let got = RecursiveChallenger::<F, EF>::sample_bits(&mut circuit, &mut builder, bits).unwrap();
        for (i, b) in got.into_iter().enumerate() {
            let w = builder.define_const(EF::from_u32(((want >> i) & 1) as u32));
            builder.connect(b, w);
        }
    }
    let e = ext(7);
    let t = builder.alloc_private_input("observed extension");
    inputs.push(e);
    native.observe_algebra_element(e);
    RecursiveChallenger::<F, EF>::observe_ext(&mut circuit, &mut builder, t);
    for _ in 0..3 {
        let want: EF = native.sample_algebra_element();
        let got = RecursiveChallenger::<F, EF>::sample_ext(&mut circuit, &mut builder);
        let want = builder.define_const(want);
        builder.connect(got, want);
    }
    // proof of work: the witness the native prover grinds passes the circuit
    native.observe(F::from_u32(42));
    let c = builder.define_const(EF::from_u32(42));
    RecursiveChallenger::<F, EF>::observe(&mut circuit, &mut builder, c);
    let witness = native.grind(pow_bits);
    let t = builder.alloc_private_input("proof-of-work witness");
    inputs.push(EF::from(witness));
    RecursiveChallenger::<F, EF>::check_pow_witness(&mut circuit, &mut builder, pow_bits, t).unwrap();
    let want: F = native.sample();
    let got = RecursiveChallenger::<F, EF>::sample(&mut circuit, &mut builder);
    let want = builder.define_const(EF::from(want));
    builder.connect(got, want);
    (builder.build().unwrap(), inputs)
}

#[test]
fn circuit_transcript_matches_native() {
    let (circuit, inputs) = script(12);
    let mut runner = circuit.runner();
    runner.set_private_inputs(&inputs).unwrap();
    runner.run().unwrap();
}

#[test]
fn a_changed_observation_or_witness_is_refused() {
    let (circuit, inputs) = script(12);
    for i in [0, 3, inputs.len() - 2, inputs.len() - 1] {
        let mut bad = inputs.clone();
        bad[i] += EF::ONE;
        let mut runner = circuit.runner();
        runner.set_private_inputs(&bad).unwrap();
        assert!(runner.run().is_err(), "input {i} changed and still accepted");
    }
}
