//! Circuit transcript matching `pq_blake2s_hash::challenger::Blake2sChallenger`: BLAKE2s over bytes
//! for a 31-bit prime field (KoalaBear).
//!
//! - Observing a base element absorbs its canonical value as 4 little-endian bytes. The value is
//!   split into 31 Boolean bits and held canonical (below p), so a prover cannot absorb `v + p`
//!   in place of `v`.
//! - Sampling a base element draws 24 bytes and takes them mod p: a fixed number of bytes, unlike
//!   rejection sampling, so the circuit's shape does not depend on the transcript.
//! - Sampling bits masks a 4-byte little-endian word.
//! - A proof-of-work check first hashes what is pending and drops one byte, then observes the
//!   witness and samples the bits.

use alloc::vec::Vec;
use core::hash::Hash;

use p3_circuit::ops::ByteHash;
use p3_circuit::{CircuitBuilder, CircuitBuilderError};
use p3_field::{ExtensionField, PrimeField64};

use crate::Target;
use crate::challenger::BinaryTower128Challenger;
use crate::traits::RecursiveChallenger;

/// Bytes drawn for one base element.
pub const SAMPLE_BYTES: usize = 24;
/// KoalaBear, `2^31 - 2^24 + 1`: the canonical check below is written for its shape.
const KOALA_BEAR: u64 = 0x7f00_0001;

#[derive(Clone, Debug)]
pub struct Blake2sFieldChallenger {
    bytes: BinaryTower128Challenger,
}

impl Blake2sFieldChallenger {
    /// An empty transcript. The circuit must have the BLAKE2s compression op enabled.
    ///
    /// # Panics
    /// On a base field other than KoalaBear.
    pub fn new<BF, EF>(circuit: &mut CircuitBuilder<EF>) -> Result<Self, CircuitBuilderError>
    where
        BF: PrimeField64,
        EF: ExtensionField<BF> + Eq + Hash,
    {
        assert_eq!(BF::ORDER_U64, KOALA_BEAR, "the BLAKE2s field transcript is written for KoalaBear");
        Ok(Self { bytes: BinaryTower128Challenger::with_initial_bytes::<BF, EF>(circuit, ByteHash::Blake2s, &[])? })
    }

    /// The 4 little-endian bytes of `value`'s canonical integer.
    fn canonical_bytes<BF, EF>(circuit: &mut CircuitBuilder<EF>, value: Target) -> Result<[Target; 4], CircuitBuilderError>
    where
        BF: PrimeField64,
        EF: ExtensionField<BF>,
    {
        let bits = circuit.decompose_to_bits::<BF>(value, 31)?;
        // 31 bits name v or v + p for v < 2^24 - 1, and p itself; only the integer below p is
        // canonical. Those have all of bits 24..31 set and a nonzero low part, so: when the top 7
        // bits are all set, the low 24 bits are zero.
        let mut top = bits[24];
        for &b in &bits[25..31] {
            top = circuit.mul(top, b);
        }
        let low = Self::pack(circuit, &bits[..24]);
        let both = circuit.mul(top, low);
        circuit.assert_zero(both);
        Ok([
            Self::pack(circuit, &bits[0..8]),
            Self::pack(circuit, &bits[8..16]),
            Self::pack(circuit, &bits[16..24]),
            Self::pack(circuit, &bits[24..31]),
        ])
    }

    /// `sum bits[i] 2^i`.
    fn pack<EF: p3_field::Field>(circuit: &mut CircuitBuilder<EF>, bits: &[Target]) -> Target {
        let mut acc = circuit.define_const(EF::ZERO);
        let mut weight = EF::ONE;
        for &b in bits {
            let w = circuit.define_const(weight);
            let term = circuit.mul(w, b);
            acc = circuit.add(acc, term);
            weight = weight.double();
        }
        acc
    }

    fn try_observe<BF, EF>(&mut self, circuit: &mut CircuitBuilder<EF>, value: Target) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        EF: ExtensionField<BF> + Eq + Hash,
    {
        let bytes = Self::canonical_bytes::<BF, EF>(circuit, value)?;
        self.bytes.observe_bytes::<BF, EF>(circuit, &bytes)
    }

    /// Observes raw bytes (a commitment's digest), each constrained to `0..=255`.
    ///
    /// # Errors
    /// As [`BinaryTower128Challenger::observe_bytes`].
    pub fn observe_bytes<BF, EF>(&mut self, circuit: &mut CircuitBuilder<EF>, bytes: &[Target]) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        EF: ExtensionField<BF> + Eq + Hash,
    {
        self.bytes.observe_bytes::<BF, EF>(circuit, bytes)
    }

    fn try_sample<BF, EF>(&mut self, circuit: &mut CircuitBuilder<EF>) -> Result<Target, CircuitBuilderError>
    where
        BF: PrimeField64,
        EF: ExtensionField<BF> + Eq + Hash,
    {
        let bytes = self.bytes.sample_bytes::<BF, EF>(circuit, SAMPLE_BYTES)?;
        // the little-endian integer of the bytes, mod p: a sum with constant weights 256^i mod p
        let mut acc = circuit.define_const(EF::ZERO);
        let mut weight = BF::ONE;
        let base = BF::from_u16(256);
        for b in bytes {
            let w = circuit.define_const(EF::from(weight));
            let term = circuit.mul(w, b);
            acc = circuit.add(acc, term);
            weight *= base;
        }
        Ok(acc)
    }

    fn try_sample_bits<BF, EF>(&mut self, circuit: &mut CircuitBuilder<EF>, num_bits: usize) -> Result<Vec<Target>, CircuitBuilderError>
    where
        BF: PrimeField64,
        EF: ExtensionField<BF> + Eq + Hash,
    {
        if num_bits >= 32 || (1u64 << num_bits) >= BF::ORDER_U64 {
            return Err(CircuitBuilderError::BinaryDecompositionTooManyBits { expected: 31, n_bits: num_bits });
        }
        let bits = self.bytes.sample_byte_bits_with_host::<p3_circuit::ops::binary_encoding::PrimeBinaryEncoding<BF>, EF>(circuit, 4)?;
        Ok(bits[..num_bits].to_vec())
    }
}

impl<BF, EF> RecursiveChallenger<BF, EF> for Blake2sFieldChallenger
where
    BF: PrimeField64,
    EF: ExtensionField<BF> + Eq + Hash,
{
    fn observe(&mut self, circuit: &mut CircuitBuilder<EF>, value: Target) {
        self.try_observe::<BF, EF>(circuit, value).expect("BLAKE2s transcript observe");
    }

    fn sample(&mut self, circuit: &mut CircuitBuilder<EF>) -> Target {
        self.try_sample::<BF, EF>(circuit).expect("BLAKE2s transcript sample")
    }

    fn observe_ext(&mut self, circuit: &mut CircuitBuilder<EF>, value: Target) {
        let coeffs = circuit.decompose_ext_to_base_coeffs_with_coeff_lookups::<BF>(value).expect("extension coefficients");
        for c in coeffs {
            RecursiveChallenger::<BF, EF>::observe(self, circuit, c);
        }
    }

    fn sample_ext(&mut self, circuit: &mut CircuitBuilder<EF>) -> Target {
        let coeffs: Vec<_> = (0..EF::DIMENSION).map(|_| RecursiveChallenger::<BF, EF>::sample(self, circuit)).collect();
        circuit.recompose_base_coeffs_to_ext_with_coeff_lookups::<BF>(&coeffs).expect("extension from coefficients")
    }

    fn sample_bits(&mut self, circuit: &mut CircuitBuilder<EF>, num_bits: usize) -> Result<Vec<Target>, CircuitBuilderError> {
        self.try_sample_bits::<BF, EF>(circuit, num_bits)
    }

    fn check_pow_witness(&mut self, circuit: &mut CircuitBuilder<EF>, witness_bits: usize, witness: Target) -> Result<(), CircuitBuilderError> {
        if witness_bits == 0 {
            return Ok(());
        }
        // hash what is pending, dropping one byte, as the native squeeze does
        let _ = self.bytes.sample_bytes::<BF, EF>(circuit, 1)?;
        self.try_observe::<BF, EF>(circuit, witness)?;
        for bit in self.try_sample_bits::<BF, EF>(circuit, witness_bits)? {
            circuit.assert_zero(bit);
        }
        Ok(())
    }

    /// A commitment of a BLAKE2s Merkle tree: its digests' bytes.
    fn observe_commitment(&mut self, circuit: &mut CircuitBuilder<EF>, targets: &[Target]) {
        self.bytes.observe_bytes::<BF, EF>(circuit, targets).expect("BLAKE2s transcript commitment");
    }

    fn clear(&mut self, circuit: &mut CircuitBuilder<EF>) {
        *self = Self::new::<BF, EF>(circuit).expect("BLAKE2s transcript");
    }
}
