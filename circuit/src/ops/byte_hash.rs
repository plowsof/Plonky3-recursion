//! Gadgets shared by the byte-oriented hashes (Keccak-256 and BLAKE3): canonical field-element
//! serialization and Merkle path verification.
//!
//! Byte strings travel as little-endian 16-bit limbs, two bytes per limb; a 32-byte digest is
//! [`DIGEST_LIMBS`] limbs.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use p3_field::{ExtensionField, Field, PrimeField64};
use p3_util::log2_ceil_usize;

use super::binary_host::BinaryCircuitHost;
use crate::builder::CircuitBuilderError;
use crate::types::ExprId;

mod arity;

pub use arity::MmcsAritySchedule;

/// Bits per limb.
const LIMB_BITS: usize = 16;
/// 16-bit limbs in a 32-byte digest.
pub const DIGEST_LIMBS: usize = 16;

/// A 32-byte hash available as a circuit gadget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ByteHash {
    /// Keccak-256 (`p3_keccak::Keccak256Hash`), over the Keccak-f\[1600\] operation.
    Keccak256,
    /// BLAKE3 (`p3_blake3::Blake3`), over the BLAKE3 compression operation.
    Blake3,
    /// BLAKE2s-256 (`blake2::Blake2s256`), over the BLAKE2s compression operation.
    Blake2s,
}

impl<F> crate::CircuitBuilder<F>
where
    F: Field + Eq + core::hash::Hash,
{
    /// Each element's serialized little-endian bytes, as 16-bit limbs: the byte stream a
    /// `SerializingHasher` feeds its byte hash.
    ///
    /// Plonky3 serializes an element as a unique integer below `p`, which is not always its
    /// canonical value: Montgomery fields (BabyBear, KoalaBear) serialize `x·2^32 mod p`. Both
    /// forms are `x·u(1)` for the serialization `u(1)` of one, so each element is scaled by that
    /// constant and then decomposed into canonical bits (`value < p`), which stops a prover from
    /// substituting the encoding of `y + p` for `y`.
    ///
    /// # Errors
    ///
    /// As [`Self::decompose_to_bits`].
    ///
    /// # Panics
    ///
    /// If `BF`'s serialization is not linear in the element, which no Plonky3 prime field is.
    pub fn serialize_field_elements_to_limbs<BF>(
        &mut self,
        elements: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        let limbs_per_element = BF::NUM_BYTES / 2;
        let serialized = |x: BF| -> u64 {
            BF::into_byte_stream([x])
                .into_iter()
                .enumerate()
                .fold(0, |acc, (i, byte)| acc | (u64::from(byte) << (8 * i)))
        };
        let scale = BF::from_u64(serialized(BF::ONE));
        assert_eq!(
            serialized(BF::GENERATOR),
            (BF::GENERATOR * scale).as_canonical_u64(),
            "field serialization must be x -> x * u(1)"
        );
        let scale = self.define_const(F::from(scale));

        let mut limbs = Vec::with_capacity(elements.len() * limbs_per_element);
        for &element in elements {
            let serialized_value = self.mul(element, scale);
            let bits = self.decompose_to_bits::<BF>(serialized_value, BF::bits())?;
            for chunk in 0..limbs_per_element {
                let mut limb = self.define_const(F::ZERO);
                for (i, &bit) in bits
                    .iter()
                    .skip(chunk * LIMB_BITS)
                    .take(LIMB_BITS)
                    .enumerate()
                {
                    let weight = self.define_const(F::from_u32(1 << i));
                    limb = self.mul_add(bit, weight, limb);
                }
                limbs.push(limb);
            }
        }
        Ok(limbs)
    }

    /// As [`Self::serialize_field_elements_to_limbs`], but each limb is a hinted value tied to the
    /// element by one constraint, `u(1)·x = lo + 2^16·hi`, with no bit decomposition.
    ///
    /// Sound only when every returned limb goes into a table that constrains it to 16 bits, as
    /// the BLAKE2s compression table does with each input limb. Then the limbs are an integer
    /// below `2^32`, and so up to three encodings (`y`, `y + p`, `y + 2p`) of one element pass,
    /// not only the canonical one. That is harmless for a Merkle leaf: the digest fixes the
    /// bytes, and the bytes fix the element, so an opening still names one element at each
    /// position. Never use it for a transcript, where the choice of encoding would change the
    /// challenges.
    ///
    /// # Errors
    ///
    /// [`CircuitBuilderError::NonPrimitiveOpArity`] unless `BF` serializes to two limbs.
    ///
    /// # Panics
    ///
    /// As [`Self::serialize_field_elements_to_limbs`].
    pub fn serialize_field_elements_to_range_checked_limbs<BF>(
        &mut self,
        elements: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        if BF::NUM_BYTES != 4 {
            return Err(CircuitBuilderError::NonPrimitiveOpArity {
                op: "serialize_field_elements_to_range_checked_limbs",
                expected: "a 4-byte field".into(),
                got: BF::NUM_BYTES,
            });
        }
        let serialized = |x: BF| -> u64 {
            BF::into_byte_stream([x])
                .into_iter()
                .enumerate()
                .fold(0, |acc, (i, byte)| acc | (u64::from(byte) << (8 * i)))
        };
        let scale = BF::from_u64(serialized(BF::ONE));
        assert_eq!(
            serialized(BF::GENERATOR),
            (BF::GENERATOR * scale).as_canonical_u64(),
            "field serialization must be x -> x * u(1)"
        );
        let scale = self.define_const(F::from(scale));
        let shift = self.define_const(F::from_u32(1 << LIMB_BITS));

        let mut limbs = Vec::with_capacity(elements.len() * 2);
        for &element in elements {
            let serialized_value = self.mul(element, scale);
            let split = self
                .push_unconstrained_op(
                    vec![vec![serialized_value]],
                    2,
                    LimbSplitHint::<BF>::new(),
                    "range_checked_limbs",
                )
                .2;
            let (lo, hi) = match split.as_slice() {
                [Some(lo), Some(hi)] => (*lo, *hi),
                _ => return Err(CircuitBuilderError::MissingOutput),
            };
            let joined = self.mul_add(hi, shift, lo);
            self.connect(serialized_value, joined);
            limbs.push(lo);
            limbs.push(hi);
        }
        Ok(limbs)
    }

    /// The canonical integer of a KoalaBear element as two little-endian 16-bit words, for a
    /// transcript that absorbs them whole into a hash whose table constrains each input word to
    /// 16 bits (BLAKE2s). The high word is decomposed into bits here, which checks its range and
    /// that the integer is below `p`; the low word's range is left to the hash, so both words
    /// must be hashed.
    ///
    /// # Errors
    ///
    /// As [`Self::decompose_to_bits`].
    ///
    /// # Panics
    ///
    /// On a base field other than KoalaBear.
    pub fn koala_bear_canonical_words<BF>(
        &mut self,
        value: ExprId,
    ) -> Result<[ExprId; 2], CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        assert_eq!(BF::ORDER_U64, 0x7f00_0001, "written for KoalaBear");
        let split = self
            .push_unconstrained_op(
                vec![vec![value]],
                2,
                LimbSplitHint::<BF>::new(),
                "canonical_words",
            )
            .2;
        let (lo, hi) = match split.as_slice() {
            [Some(lo), Some(hi)] => (*lo, *hi),
            _ => return Err(CircuitBuilderError::MissingOutput),
        };
        let shift = self.define_const(F::from_u32(1 << LIMB_BITS));
        let joined = self.mul_add(hi, shift, lo);
        self.connect(value, joined);
        // below p = 0x7f00_0001: hi < 0x8000, and if hi >= 0x7f00 then hi = 0x7f00 and lo = 0
        let bits = self.decompose_to_bits::<BF>(hi, LIMB_BITS)?;
        self.assert_zero(bits[15]);
        let mut top = bits[8];
        for &b in &bits[9..15] {
            top = self.mul(top, b);
        }
        let mut low_byte = self.define_const(F::ZERO);
        for (i, &b) in bits[..8].iter().enumerate() {
            let weight = self.define_const(F::from_u32(1 << i));
            low_byte = self.mul_add(b, weight, low_byte);
        }
        // both terms are below 2^16 + 2^8, so their sum is zero only if both are
        let rest = self.add(low_byte, lo);
        let both = self.mul(top, rest);
        self.assert_zero(both);
        Ok([lo, hi])
    }

    /// `hash` of a message given as little-endian 16-bit limbs; returns the 32-byte digest as
    /// [`DIGEST_LIMBS`] limbs.
    ///
    /// # Errors
    ///
    /// As [`Self::keccak256_limbs`] or [`Self::blake3_limbs`].
    pub fn byte_hash_limbs<BF>(
        &mut self,
        hash: ByteHash,
        message: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        match hash {
            ByteHash::Keccak256 => self.keccak256_limbs::<BF>(message),
            ByteHash::Blake3 => self.blake3_limbs::<BF>(message),
            ByteHash::Blake2s => self.blake2s_limbs::<BF>(message),
        }
    }

    /// `hash` of an exact byte string, including an odd number of bytes.
    /// Returns the 32-byte digest as [`DIGEST_LIMBS`] little-endian limbs.
    /// Each input is constrained to a base-field integer in `0..=255`.
    ///
    /// # Errors
    ///
    /// As [`Self::decompose_to_bits`] and the selected hash gadget.
    pub fn byte_hash_bytes<BF>(
        &mut self,
        hash: ByteHash,
        message: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        for &byte in message {
            self.decompose_to_bits::<BF>(byte, 8)?;
        }
        let scale = self.define_const(F::from_u16(256));
        let limbs: Vec<_> = message
            .chunks(2)
            .map(|pair| match *pair {
                [low, high] => self.mul_add(high, scale, low),
                [low] => low,
                _ => unreachable!("nonempty byte pairs"),
            })
            .collect();
        match hash {
            ByteHash::Keccak256 => self.keccak256_packed_bytes::<BF>(&limbs, message.len()),
            ByteHash::Blake3 => self.blake3_packed_bytes(&limbs, message.len()),
            ByteHash::Blake2s => self.blake2s_packed_bytes(&limbs, message.len()),
        }
    }

    /// `SerializingHasher<hash>` of base-field elements, the leaf hash of a `hash` Merkle tree.
    ///
    /// # Errors
    ///
    /// As [`Self::serialize_field_elements_to_limbs`] and [`Self::byte_hash_limbs`].
    pub fn byte_hash_field_elements<BF>(
        &mut self,
        hash: ByteHash,
        elements: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        let limbs = self.serialize_field_elements_to_limbs::<BF>(elements)?;
        self.byte_hash_limbs::<BF>(hash, &limbs)
    }

    /// `CompressionFunctionFromHasher<hash, 2, 32>`: `hash` of the 64-byte concatenation of two
    /// digests, the node compression of a `hash` Merkle tree.
    ///
    /// # Errors
    ///
    /// [`CircuitBuilderError::NonPrimitiveOpArity`] for a digest of the wrong width, or as the
    /// hash's own gadget.
    pub fn byte_hash_compress<BF>(
        &mut self,
        hash: ByteHash,
        left: &[ExprId],
        right: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        match hash {
            ByteHash::Keccak256 => self.keccak256_compress(left, right),
            ByteHash::Blake3 => self.blake3_compress_digests::<BF>(left, right),
            ByteHash::Blake2s => self.blake2s_compress_digests::<BF>(left, right),
        }
    }

    /// Constrains an opening of a `hash` `MerkleTreeMmcs` batch commitment at one index.
    ///
    /// This mirrors the native binary-arity `verify_batch`:
    ///
    /// - `rows[m]` is matrix `m`'s opened row (base-field elements), in commitment order, and
    ///   `heights[m]` its height. Heights need not be powers of two, but as natively, each must be
    ///   `ceil(max_height / 2^k)` for some `k`; the tree has `index_bits.len() =
    ///   ceil(log2(max_height))` levels, and a matrix of height `h` sits `ceil(log2(h))` levels
    ///   above the root.
    /// - The index, whose little-endian bits are `index_bits`, is constrained below `max_height`.
    /// - The leaf digest hashes the concatenated rows of every tallest matrix
    ///   (`SerializingHasher<hash>`).
    /// - Level `i` compresses the pair ordered by `index_bits[i]` (set: the current node is the
    ///   right child) with `siblings[i]`; then, if some matrices sit at the level just reached,
    ///   the digest becomes `compress(digest, hash(their rows))`.
    /// - After `index_bits.len() - log2(cap.len())` levels, the remaining index bits select the
    ///   cap root the digest must equal.
    ///
    /// Digests are [`DIGEST_LIMBS`] limbs. Every index bit is constrained to be boolean.
    ///
    /// # Errors
    ///
    /// - [`CircuitBuilderError::NonPrimitiveOpArity`] if the rows and heights, the path and the
    ///   index, or a digest's width disagree; if a height is not reachable from the tallest; if
    ///   the cap is not a power-of-two root count at most `2^index_bits.len()`; or if some matrix
    ///   sits below the cap layer.
    /// - As [`Self::byte_hash_field_elements`] and [`Self::byte_hash_compress`].
    #[allow(clippy::too_many_arguments)]
    pub fn verify_byte_hash_mmcs_opening<BF>(
        &mut self,
        hash: ByteHash,
        rows: &[Vec<ExprId>],
        heights: &[usize],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
    ) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        self.verify_byte_hash_mmcs_opening_with(
            rows,
            heights,
            index_bits,
            siblings,
            cap,
            |builder, row| match hash {
                // The BLAKE2s table constrains every input limb to 16 bits.
                ByteHash::Blake2s => {
                    let limbs =
                        builder.serialize_field_elements_to_range_checked_limbs::<BF>(row)?;
                    builder.blake2s_limbs::<BF>(&limbs)
                }
                _ => builder.byte_hash_field_elements::<BF>(hash, row),
            },
            |builder, left, right| builder.byte_hash_compress::<BF>(hash, left, right),
        )
    }

    /// Constrains a byte-hash MMCS opening whose rows are already serialized as
    /// little-endian 16-bit limbs.
    ///
    /// Each row's limbs are concatenated directly, without host-field serialization.
    /// This is the leaf encoding for represented binary tower elements: a
    /// `BinaryField128` contributes eight limbs in raw coordinate order. Every
    /// supplied row limb is constrained to a base-field integer in `0..=65535`.
    /// Heights, index bits, siblings and caps follow [`Self::verify_byte_hash_mmcs_opening`].
    /// The caller must check each row's serialized width against its native matrix.
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_mmcs_opening`], [`Self::decompose_to_bits`] and
    /// [`Self::byte_hash_limbs`].
    #[allow(clippy::too_many_arguments)]
    pub fn verify_byte_hash_mmcs_opening_limbs<BF>(
        &mut self,
        hash: ByteHash,
        rows: &[Vec<ExprId>],
        heights: &[usize],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
    ) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        self.verify_byte_hash_mmcs_opening_with(
            rows,
            heights,
            index_bits,
            siblings,
            cap,
            |builder, row| {
                for &limb in row {
                    builder.decompose_to_bits::<BF>(limb, LIMB_BITS)?;
                }
                builder.byte_hash_limbs::<BF>(hash, row)
            },
            |builder, left, right| builder.byte_hash_compress::<BF>(hash, left, right),
        )
    }

    /// Constrains a byte-hash MMCS opening whose rows are serialized as exact
    /// byte strings. Each row byte is constrained to `0..=255`, and the rows
    /// at one height are concatenated in commitment order before hashing.
    /// This supports odd-width rows, including `BinaryField8` commitments.
    /// The caller must check each row's byte width against its native matrix.
    /// Heights and digests follow [`Self::verify_byte_hash_mmcs_opening`].
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_mmcs_opening`] and [`Self::byte_hash_bytes`].
    #[allow(clippy::too_many_arguments)]
    pub fn verify_byte_hash_mmcs_opening_bytes<BF>(
        &mut self,
        hash: ByteHash,
        rows: &[Vec<ExprId>],
        heights: &[usize],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
    ) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        self.verify_byte_hash_mmcs_opening_with(
            rows,
            heights,
            index_bits,
            siblings,
            cap,
            |builder, row| builder.byte_hash_bytes::<BF>(hash, row),
            |builder, left, right| builder.byte_hash_compress::<BF>(hash, left, right),
        )
    }

    /// Authenticates exact serialized byte rows using an explicit circuit host.
    ///
    /// Row widths and native serialization belong to the caller's trusted
    /// matrix geometry. Each byte is checked by the host encoding. Digests
    /// retain sixteen low-first words; all mixed-height injection, index and
    /// cap checks are shared with the prime-field API above.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_byte_hash_mmcs_opening_bytes_with_host<H>(
        &mut self,
        hash: ByteHash,
        rows: &[Vec<ExprId>],
        heights: &[usize],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
    ) -> Result<(), CircuitBuilderError>
    where
        H: BinaryCircuitHost<F>,
    {
        H::check_hash(hash)?;
        self.verify_byte_hash_mmcs_opening_with(
            rows,
            heights,
            index_bits,
            siblings,
            cap,
            |builder, row| {
                let digest = H::hash_bytes(builder, hash, row)?;
                H::words_from_bytes(builder, &digest)
            },
            |builder, left, right| H::compress(builder, hash, left, right),
        )
    }

    /// [`Self::verify_byte_hash_mmcs_opening_bytes_with_host`] for rows of
    /// low-first sixteen-bit words.
    ///
    /// Each word stands for its two little-endian bytes, so a row of `n` words
    /// authenticates the same `2n`-byte string. Rows hash with
    /// [`BinaryCircuitHost::hash_words`], which range-checks every word (a
    /// native host absorbs each one as a hash block input: a Keccak lane limb
    /// or a BLAKE3 block word), and their digest words are used directly.
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_mmcs_opening_bytes_with_host`].
    #[allow(clippy::too_many_arguments)]
    pub fn verify_byte_hash_mmcs_opening_words_with_host<H>(
        &mut self,
        hash: ByteHash,
        rows: &[Vec<ExprId>],
        heights: &[usize],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
    ) -> Result<(), CircuitBuilderError>
    where
        H: BinaryCircuitHost<F>,
    {
        H::check_hash(hash)?;
        self.verify_byte_hash_mmcs_opening_with(
            rows,
            heights,
            index_bits,
            siblings,
            cap,
            |builder, row| H::hash_words(builder, hash, row),
            |builder, left, right| H::compress(builder, hash, left, right),
        )
    }

    /// Constrains every leaf of one complete aligned subtree of a single-matrix
    /// byte-hash MMCS commitment of `height` rows.
    ///
    /// `leaves[i]` is the exact byte row at position `(upper << k) | i`, where
    /// `leaves.len() = 2^k` divides `height` and `index_bits` are the
    /// little-endian bits of `upper`. Leaves hash as in
    /// [`Self::verify_byte_hash_mmcs_opening_bytes`] and compress pairwise, even
    /// position on the left, for `k` levels. The subtree root then takes the
    /// `siblings` above it to the cap root selected by the high index bits, as
    /// a leaf of a tree of `height / 2^k` rows.
    ///
    /// # Errors
    ///
    /// [`CircuitBuilderError::NonPrimitiveOpArity`] if the leaf count is not a
    /// power of two dividing `height`, or as
    /// [`Self::verify_byte_hash_mmcs_opening_bytes`] at the reduced height.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_byte_hash_mmcs_subtree_bytes<BF>(
        &mut self,
        hash: ByteHash,
        leaves: &[Vec<ExprId>],
        height: usize,
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
    ) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        self.verify_byte_hash_mmcs_subtree_with(
            leaves,
            height,
            index_bits,
            siblings,
            cap,
            |builder, row| builder.byte_hash_bytes::<BF>(hash, row),
            |builder, left, right| builder.byte_hash_compress::<BF>(hash, left, right),
        )
    }

    /// [`Self::verify_byte_hash_mmcs_subtree_bytes`] under an explicit circuit
    /// host, hashing and compressing as
    /// [`Self::verify_byte_hash_mmcs_opening_bytes_with_host`].
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_mmcs_subtree_bytes`] and the host's hash.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_byte_hash_mmcs_subtree_bytes_with_host<H>(
        &mut self,
        hash: ByteHash,
        leaves: &[Vec<ExprId>],
        height: usize,
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
    ) -> Result<(), CircuitBuilderError>
    where
        H: BinaryCircuitHost<F>,
    {
        H::check_hash(hash)?;
        self.verify_byte_hash_mmcs_subtree_with(
            leaves,
            height,
            index_bits,
            siblings,
            cap,
            |builder, row| {
                let digest = H::hash_bytes(builder, hash, row)?;
                H::words_from_bytes(builder, &digest)
            },
            |builder, left, right| H::compress(builder, hash, left, right),
        )
    }

    /// [`Self::verify_byte_hash_mmcs_subtree_bytes_with_host`] for leaves of
    /// low-first sixteen-bit words.
    ///
    /// `leaves[i]` serializes as two little-endian bytes per word, so a leaf
    /// of any even byte length hashes with [`BinaryCircuitHost::hash_words`]
    /// and its digest words are used directly. The host's word hash
    /// range-checks every leaf word; a native host absorbs each one as a raw
    /// Keccak limb. A single leaf authenticates one row under its full index
    /// and path.
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_mmcs_subtree_bytes`] and the host's hash.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_byte_hash_mmcs_subtree_words_with_host<H>(
        &mut self,
        hash: ByteHash,
        leaves: &[Vec<ExprId>],
        height: usize,
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
    ) -> Result<(), CircuitBuilderError>
    where
        H: BinaryCircuitHost<F>,
    {
        H::check_hash(hash)?;
        self.verify_byte_hash_mmcs_subtree_with(
            leaves,
            height,
            index_bits,
            siblings,
            cap,
            |builder, words| H::hash_words(builder, hash, words),
            |builder, left, right| H::compress(builder, hash, left, right),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_byte_hash_mmcs_subtree_with(
        &mut self,
        leaves: &[Vec<ExprId>],
        height: usize,
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
        mut hash_leaf: impl FnMut(&mut Self, &[ExprId]) -> Result<Vec<ExprId>, CircuitBuilderError>,
        compress: impl Fn(&mut Self, &[ExprId], &[ExprId]) -> Result<Vec<ExprId>, CircuitBuilderError>
        + Copy,
    ) -> Result<(), CircuitBuilderError> {
        if !leaves.len().is_power_of_two() || !height.is_multiple_of(leaves.len()) {
            return Err(CircuitBuilderError::NonPrimitiveOpArity {
                op: "MmcsSubtreeOpening",
                expected: format!("a power-of-two leaf count dividing the height {height}"),
                got: leaves.len(),
            });
        }
        // The subtree root is the single leaf digest of the reduced tree, so
        // every shape check at that height precedes any leaf hashing.
        self.verify_byte_hash_mmcs_opening_with(
            &[Vec::new()],
            &[height / leaves.len()],
            index_bits,
            siblings,
            cap,
            |builder, _| {
                let mut layer = leaves
                    .iter()
                    .map(|leaf| hash_leaf(builder, leaf))
                    .collect::<Result<Vec<_>, _>>()?;
                while layer.len() > 1 {
                    layer = layer
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[left, right]| compress(builder, left, right))
                        .collect::<Result<_, _>>()?;
                }
                Ok(layer.pop().expect("a power-of-two leaf count is nonempty"))
            },
            compress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_byte_hash_mmcs_opening_with(
        &mut self,
        rows: &[Vec<ExprId>],
        heights: &[usize],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        cap: &[Vec<ExprId>],
        mut hash_rows: impl FnMut(&mut Self, &[ExprId]) -> Result<Vec<ExprId>, CircuitBuilderError>,
        mut compress: impl FnMut(
            &mut Self,
            &[ExprId],
            &[ExprId],
        ) -> Result<Vec<ExprId>, CircuitBuilderError>,
    ) -> Result<(), CircuitBuilderError> {
        let shape_error = |expected: alloc::string::String, got: usize| {
            CircuitBuilderError::NonPrimitiveOpArity {
                op: "MmcsOpening",
                expected,
                got,
            }
        };
        let log_max = index_bits.len();
        if log_max >= usize::BITS as usize {
            return Err(shape_error(
                format!("fewer than {} index bits", usize::BITS),
                log_max,
            ));
        }
        if rows.is_empty() || rows.len() != heights.len() {
            return Err(shape_error(
                format!("one height per opened row ({})", rows.len()),
                heights.len(),
            ));
        }
        let max_height = heights.iter().copied().max().unwrap_or(0);
        if max_height == 0 || log2_ceil_usize(max_height) != log_max {
            return Err(shape_error(
                format!("a tallest matrix of height needing {log_max} index bits"),
                max_height,
            ));
        }
        // As natively: a height `h` sits `k = log_max - ceil(log2(h))` levels up and must be
        // `ceil(max_height / 2^k)`, so each level holds at most one height.
        for &height in heights {
            let reduced = log_max - log2_ceil_usize(height.max(1));
            if height != ((max_height - 1) >> reduced) + 1 {
                return Err(shape_error(
                    format!("a height of ceil({max_height} / 2^k)"),
                    height,
                ));
            }
        }
        let log_heights: Vec<usize> = heights.iter().map(|&h| log2_ceil_usize(h)).collect();
        if !cap.len().is_power_of_two() || cap.len() > 1 << log_max {
            return Err(shape_error(
                format!("a power-of-two cap of at most 2^{log_max} roots"),
                cap.len(),
            ));
        }
        let cap_height = cap.len().trailing_zeros() as usize;
        let levels = log_max - cap_height;
        if siblings.len() != levels {
            return Err(shape_error(format!("{levels} siblings"), siblings.len()));
        }
        if let Some(&short) = log_heights.iter().find(|&&h| h < cap_height) {
            return Err(shape_error(
                format!("matrices at least as tall as the cap layer (log-height {cap_height})"),
                short,
            ));
        }
        for digest in siblings.iter().chain(cap) {
            if digest.len() != DIGEST_LIMBS {
                return Err(shape_error(
                    format!("{DIGEST_LIMBS} limbs per digest"),
                    digest.len(),
                ));
            }
        }

        // The concatenated rows of every matrix of one log-height, in commitment order.
        let rows_at = |log_height: usize| -> Vec<ExprId> {
            rows.iter()
                .zip(&log_heights)
                .filter(|&(_, &h)| h == log_height)
                .flat_map(|(row, _)| row.iter().copied())
                .collect()
        };

        for &bit in index_bits {
            self.assert_bool(bit);
        }
        if !max_height.is_power_of_two() {
            self.assert_bits_at_most(index_bits, max_height - 1);
        }

        let leaf = rows_at(log_max);
        let mut node = hash_rows(self, &leaf)?;
        for (level, (&bit, sibling)) in index_bits.iter().zip(siblings).enumerate() {
            let (left, right) = self.order_digest_pair(bit, &node, sibling);
            node = compress(self, &left, &right)?;

            let reached = log_max - level - 1;
            if log_heights.contains(&reached) {
                let injected = rows_at(reached);
                let digest = hash_rows(self, &injected)?;
                node = compress(self, &node, &digest)?;
            }
        }

        // The remaining index bits pick the cap root, one multiplexer layer per bit.
        let mut candidates: Vec<Vec<ExprId>> = cap.to_vec();
        for &bit in &index_bits[levels..] {
            candidates = candidates
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    let digest = pair[0]
                        .iter()
                        .zip(&pair[1])
                        .map(|(&even, &odd)| self.select(bit, odd, even))
                        .collect();
                    self.check_construction_limits()?;
                    Ok(digest)
                })
                .collect::<Result<_, CircuitBuilderError>>()?;
        }
        for (&computed, &expected) in node.iter().zip(&candidates[0]) {
            self.connect(computed, expected);
        }
        self.check_construction_limits()?;
        Ok(())
    }

    /// Orders the digest `node` with its `sibling` under the Boolean `bit`: `(node, sibling)`
    /// when clear, `(sibling, node)` when set.
    ///
    /// In characteristic two, with `d = sibling + node`, the pair is `(node + bit * d,
    /// sibling + bit * d)`: three gates per limb instead of the four of two selects. A constant
    /// `bit` folds away under [`Self::select`].
    pub(super) fn order_digest_pair(
        &mut self,
        bit: ExprId,
        node: &[ExprId],
        sibling: &[ExprId],
    ) -> (Vec<ExprId>, Vec<ExprId>) {
        node.iter()
            .zip(sibling)
            .map(|(&current, &other)| {
                if F::TWO == F::ZERO && !self.is_const_bit(bit) {
                    let diff = self.add(other, current);
                    (
                        self.mul_add(bit, diff, current),
                        self.mul_add(bit, diff, other),
                    )
                } else {
                    (
                        self.select(bit, other, current),
                        self.select(bit, current, other),
                    )
                }
            })
            .unzip()
    }

    /// Constrains the number whose little-endian (boolean) bits are `bits` to be at most `bound`.
    fn assert_bits_at_most(&mut self, bits: &[ExprId], bound: usize) {
        // `above` is whether the bits read so far, from the least significant, exceed `bound`'s
        // bits of the same positions: a set bit over a clear one exceeds it, a clear bit over a
        // set one does not, and equal bits leave the lower positions to decide.
        let mut above = self.define_const(F::ZERO);
        for (i, &bit) in bits.iter().enumerate() {
            let both = self.mul(bit, above);
            above = if bound >> i & 1 == 1 {
                both
            } else {
                let either = self.add(bit, above);
                self.sub(either, both)
            };
        }
        let zero = self.define_const(F::ZERO);
        self.connect(above, zero);
    }

    /// Constrains a single-matrix Merkle opening under `hash`: `leaf` sits at the position
    /// whose little-endian bits are `index_bits`, under a one-root cap `root`.
    ///
    /// [`Self::verify_byte_hash_mmcs_opening`] for one matrix and a one-root cap.
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_mmcs_opening`].
    pub fn verify_byte_hash_merkle_path<BF>(
        &mut self,
        hash: ByteHash,
        leaf: &[ExprId],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        root: &[ExprId],
    ) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        if index_bits.len() >= usize::BITS as usize {
            return Err(CircuitBuilderError::NonPrimitiveOpArity {
                op: "MmcsOpening",
                expected: format!("fewer than {} index bits", usize::BITS),
                got: index_bits.len(),
            });
        }
        self.verify_byte_hash_mmcs_opening::<BF>(
            hash,
            &[leaf.to_vec()],
            &[1 << index_bits.len()],
            index_bits,
            siblings,
            &[root.to_vec()],
        )
    }

    /// [`Self::verify_byte_hash_merkle_path`] under Keccak-256.
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_merkle_path`].
    pub fn verify_keccak_merkle_path<BF>(
        &mut self,
        leaf: &[ExprId],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        root: &[ExprId],
    ) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        self.verify_byte_hash_merkle_path::<BF>(
            ByteHash::Keccak256,
            leaf,
            index_bits,
            siblings,
            root,
        )
    }

    /// [`Self::verify_byte_hash_merkle_path`] under BLAKE3.
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_merkle_path`].
    pub fn verify_blake3_merkle_path<BF>(
        &mut self,
        leaf: &[ExprId],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        root: &[ExprId],
    ) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        self.verify_byte_hash_merkle_path::<BF>(ByteHash::Blake3, leaf, index_bits, siblings, root)
    }

    /// [`Self::verify_byte_hash_merkle_path`] under BLAKE2s.
    ///
    /// # Errors
    ///
    /// As [`Self::verify_byte_hash_merkle_path`].
    pub fn verify_blake2s_merkle_path<BF>(
        &mut self,
        leaf: &[ExprId],
        index_bits: &[ExprId],
        siblings: &[Vec<ExprId>],
        root: &[ExprId],
    ) -> Result<(), CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        self.verify_byte_hash_merkle_path::<BF>(ByteHash::Blake2s, leaf, index_bits, siblings, root)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use p3_baby_bear::BabyBear;
    use p3_field::PrimeCharacteristicRing;

    use super::*;
    use crate::CircuitBuilder;

    #[test]
    fn cap_selection_checks_each_digest_pair() {
        use p3_binary_field::Poly64;

        use crate::CircuitConstructionLimits;

        let mut b = CircuitBuilder::<Poly64>::with_construction_limits(CircuitConstructionLimits {
            max_expression_nodes: 600,
            max_pending_connects: 1024,
            max_non_primitive_calls: 1024,
            max_non_primitive_slots: 4096,
        })
        .unwrap();
        let bits = b.alloc_private_input_array::<5>("cap index");
        let cap: Vec<_> = (0..32)
            .map(|_| b.alloc_private_input_array::<16>("cap root").to_vec())
            .collect();
        let result = b.verify_byte_hash_mmcs_opening_with(
            &[vec![ExprId::ZERO]],
            &[32],
            &bits,
            &[],
            &cap,
            |_, _| Ok(vec![ExprId::ZERO; 16]),
            |_, _, _| unreachable!("leaf-layer cap has no sibling compression"),
        );
        assert!(matches!(
            result,
            Err(CircuitBuilderError::ConstructionLimitExceeded { .. })
        ));
        assert!(b.construction_usage().unwrap().expression_nodes <= 648);
        assert!(b.build().is_err());
    }

    /// Orders two digests under `bit`, a public input when `None`, checks the ordered pair at
    /// every value the bit takes, and returns the ALU rows the ordering costs.
    fn digest_pair_ordering_rows<F>(bit: Option<bool>, limb: impl Fn(u64) -> F) -> usize
    where
        F: Field + Eq + core::hash::Hash,
    {
        let mut builder = CircuitBuilder::<F>::new();
        let selector = match bit {
            None => builder.public_input(),
            Some(set) => builder.define_const(F::from_bool(set)),
        };
        let node: Vec<ExprId> = (0..DIGEST_LIMBS).map(|_| builder.public_input()).collect();
        let sibling: Vec<ExprId> = (0..DIGEST_LIMBS).map(|_| builder.public_input()).collect();
        let (left, right) = builder.order_digest_pair(selector, &node, &sibling);
        let circuit = builder.build().unwrap();

        let node_values: Vec<F> = (0..DIGEST_LIMBS as u64).map(&limb).collect();
        let sibling_values: Vec<F> = (100..100 + DIGEST_LIMBS as u64).map(&limb).collect();
        for set in bit.map_or_else(|| vec![false, true], |set| vec![set]) {
            let public: Vec<F> = bit
                .is_none()
                .then(|| F::from_bool(set))
                .into_iter()
                .chain(node_values.iter().chain(&sibling_values).copied())
                .collect();
            let mut runner = circuit.runner();
            runner.set_public_inputs(&public).unwrap();
            let traces = runner.run().unwrap();
            let read = |digest: &[ExprId]| -> Vec<F> {
                digest
                    .iter()
                    .map(|id| {
                        *traces
                            .witness_trace
                            .get_value(circuit.expr_to_widx[id])
                            .unwrap()
                    })
                    .collect()
            };
            let (first, second) = if set {
                (&sibling_values, &node_values)
            } else {
                (&node_values, &sibling_values)
            };
            assert_eq!(read(&left), *first);
            assert_eq!(read(&right), *second);
        }
        circuit
            .ops
            .iter()
            .filter(|op| matches!(op, crate::ops::Op::Alu { .. }))
            .count()
    }

    /// A pairwise Merkle level orders its digest pair under an index bit. In characteristic
    /// two that costs an add and two multiply-adds per limb, a quarter less than the four rows
    /// of two selects that odd characteristic keeps, and a constant bit costs nothing.
    #[test]
    fn digest_pair_ordering_costs_three_alu_rows_per_limb_in_characteristic_two() {
        use p3_binary_field::{BinaryField128, TowerLevel};

        let binary =
            |i: u64| BinaryField128::from_repr((0x0123_4567_89ab_cdef_u128 << 64) | u128::from(i));
        let prime = |i: u64| BabyBear::from_u64(i + 1);
        assert_eq!(digest_pair_ordering_rows(None, binary), 3 * DIGEST_LIMBS);
        assert_eq!(digest_pair_ordering_rows(None, prime), 4 * DIGEST_LIMBS);
        for set in [false, true] {
            assert_eq!(digest_pair_ordering_rows(Some(set), binary), 0);
            assert_eq!(digest_pair_ordering_rows(Some(set), prime), 0);
        }
    }

    #[test]
    fn the_index_bound_admits_exactly_the_indices_up_to_it() {
        for bound in 0..8usize {
            let mut builder = CircuitBuilder::<BabyBear>::new();
            let bits: Vec<ExprId> = (0..3).map(|_| builder.public_input()).collect();
            builder.assert_bits_at_most(&bits, bound);
            let circuit = builder.build().unwrap();
            for index in 0..8usize {
                let public: Vec<BabyBear> = (0..3)
                    .map(|i| BabyBear::from_bool(index >> i & 1 == 1))
                    .collect();
                let mut runner = circuit.runner();
                let runs = runner.set_public_inputs(&public).is_ok() && runner.run().is_ok();
                assert_eq!(runs, index <= bound, "index {index}, bound {bound}");
            }
        }
    }
}

/// Splits a base-field element (the first coefficient of its witness) into its canonical
/// little-endian 16-bit limbs. Unconstrained: the caller ties the limbs to the element.
#[derive(Debug, Clone)]
struct LimbSplitHint<BF> {
    _phantom: core::marker::PhantomData<BF>,
}

impl<BF> LimbSplitHint<BF> {
    const fn new() -> Self {
        Self {
            _phantom: core::marker::PhantomData,
        }
    }
}

impl<BF, EF> crate::ops::executor::HintExecutor<EF> for LimbSplitHint<BF>
where
    BF: PrimeField64,
    EF: ExtensionField<BF>,
{
    fn execute(
        &self,
        inputs: &[crate::WitnessId],
        outputs: &[crate::WitnessId],
        witness: &mut [Option<EF>],
    ) -> Result<(), crate::CircuitError> {
        let [input] = inputs else {
            return Err(crate::CircuitError::UnconstrainedOpInputLengthMismatch {
                op: "LimbSplitHint".into(),
                expected: 1,
                got: inputs.len(),
            });
        };
        let value = witness
            .get(input.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(crate::CircuitError::WitnessNotSet { witness_id: *input })?
            .as_basis_coefficients_slice()[0]
            .as_canonical_u64();
        for (i, out) in outputs.iter().enumerate() {
            let limb = EF::from_u64(value >> (LIMB_BITS * i) & 0xffff);
            let slot = witness
                .get_mut(out.0 as usize)
                .ok_or(crate::CircuitError::WitnessIdOutOfBounds { witness_id: *out })?;
            match slot {
                Some(existing) if *existing != limb => {
                    return Err(crate::CircuitError::WitnessConflict {
                        witness_id: *out,
                        existing: format!("{existing:?}"),
                        new: format!("{limb:?}"),
                        expr_ids: Vec::new(),
                    });
                }
                _ => *slot = Some(limb),
            }
        }
        Ok(())
    }

    fn boxed(&self) -> alloc::boxed::Box<dyn crate::ops::executor::HintExecutor<EF>> {
        alloc::boxed::Box::new(self.clone())
    }
}
