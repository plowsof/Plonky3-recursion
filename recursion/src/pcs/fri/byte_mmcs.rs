//! FRI Merkle openings for trees hashed with a byte hash such as BLAKE2s.
//!
//! The native tree is a (hiding) `MerkleTreeMmcs` whose leaves are
//! `SerializingHasher<hash>` of the row (plus its salt) and whose nodes are
//! `CompressionFunctionFromHasher<hash, 2, 32>`. Commitments are 32-byte digests, carried as one
//! target per byte; the opening gadget works on sixteen-bit limbs, so each cap digest is packed
//! two bytes to a limb, low byte first. Sibling digests are private inputs of
//! [`DIGEST_LIMBS`] limbs each, allocated here in verification order: per query, the input
//! batches in order, then the commit-phase rounds in order, each path leaf level first. That is
//! the order of [`crate::pcs::FriQueryPaths`], so the host fills them from it.

use alloc::vec::Vec;

use p3_circuit::CircuitBuilder;
use p3_circuit::ops::{ByteHash, DIGEST_LIMBS};
use p3_field::{ExtensionField, PrimeField64};
use p3_matrix::Dimensions;

use crate::Target;
use crate::verifier::VerificationError;

/// Packs a 32-byte cap digest, one target per byte, into sixteen-bit limbs, low byte first.
pub(crate) fn cap_limbs_from_bytes<EF: ExtensionField<F>, F: PrimeField64>(
    builder: &mut CircuitBuilder<EF>,
    bytes: &[Target],
) -> Result<Vec<Target>, VerificationError> {
    if bytes.len() != 2 * DIGEST_LIMBS {
        return Err(VerificationError::InvalidProofShape(alloc::format!(
            "byte-hash cap digest has {} bytes, expected {}",
            bytes.len(),
            2 * DIGEST_LIMBS
        )));
    }
    let base = builder.define_const(EF::from(F::from_u16(256)));
    Ok(bytes
        .chunks_exact(2)
        .map(|pair| {
            let hi = builder.mul(pair[1], base);
            builder.add(pair[0], hi)
        })
        .collect())
}

/// Splits a commitment's observation targets (its digests' bytes) into cap digests of limbs.
pub(crate) fn cap_from_observation<EF: ExtensionField<F>, F: PrimeField64>(
    builder: &mut CircuitBuilder<EF>,
    bytes: &[Target],
) -> Result<Vec<Vec<Target>>, VerificationError> {
    if bytes.is_empty() || bytes.len() % (2 * DIGEST_LIMBS) != 0 {
        return Err(VerificationError::InvalidProofShape(alloc::format!(
            "byte-hash commitment of {} bytes is not whole digests",
            bytes.len()
        )));
    }
    bytes
        .chunks_exact(2 * DIGEST_LIMBS)
        .map(|digest| cap_limbs_from_bytes::<EF, F>(builder, digest))
        .collect()
}

/// Constrains one query's opening of a byte-hash batch commitment.
///
/// `rows[m]` holds matrix `m`'s opened base-field values and `salts`, when present, its salt,
/// which a hiding tree appends to the row before hashing. `index_bits` are the little-endian
/// bits of the leaf index, one per tree level. Returns the sibling targets it allocated.
pub(crate) fn verify_byte_hash_batch<F, EF>(
    builder: &mut CircuitBuilder<EF>,
    hash: ByteHash,
    cap: &[Vec<Target>],
    dimensions: &[Dimensions],
    index_bits: &[Target],
    rows: &[Vec<Target>],
    salts: Option<&[Vec<Target>]>,
) -> Result<Vec<Vec<Target>>, VerificationError>
where
    F: PrimeField64,
    EF: ExtensionField<F>,
{
    if rows.len() != dimensions.len() || salts.is_some_and(|s| s.len() != rows.len()) {
        return Err(VerificationError::InvalidProofShape(
            "byte-hash opening: rows, salts and dimensions disagree".into(),
        ));
    }
    if !cap.len().is_power_of_two() || cap.len() > (1usize << index_bits.len()) {
        return Err(VerificationError::InvalidProofShape(
            "byte-hash opening: bad cap size".into(),
        ));
    }
    let cap_height = cap.len().trailing_zeros() as usize;
    let siblings: Vec<Vec<Target>> = (0..index_bits.len() - cap_height)
        .map(|_| builder.alloc_private_inputs(DIGEST_LIMBS, "byte-hash Merkle sibling"))
        .collect();

    let leaves: Vec<Vec<Target>> = rows
        .iter()
        .enumerate()
        .map(|(m, row)| {
            let mut leaf = row.clone();
            if let Some(salts) = salts {
                leaf.extend(salts[m].iter().copied());
            }
            leaf
        })
        .collect();
    let heights: Vec<usize> = dimensions.iter().map(|d| d.height).collect();

    builder
        .verify_byte_hash_mmcs_opening::<F>(hash, &leaves, &heights, index_bits, &siblings, cap)
        .map_err(|e| {
            VerificationError::InvalidProofShape(alloc::format!("byte-hash opening: {e:?}"))
        })?;
    Ok(siblings)
}

/// [`verify_byte_hash_batch`] for rows of extension elements, which the native extension MMCS
/// flattens to their base coefficients before hashing.
pub(crate) fn verify_byte_hash_batch_extension<F, EF>(
    builder: &mut CircuitBuilder<EF>,
    hash: ByteHash,
    cap: &[Vec<Target>],
    dimensions: &[Dimensions],
    index_bits: &[Target],
    rows: &[Vec<Target>],
    salts: Option<&[Vec<Target>]>,
) -> Result<Vec<Vec<Target>>, VerificationError>
where
    F: PrimeField64,
    EF: ExtensionField<F>,
{
    // The leaf hash decomposes every coefficient into canonical base-field bits, which holds
    // each one to the base field, so the fresh decomposition needs no further check.
    let mut base_rows = Vec::with_capacity(rows.len());
    for row in rows {
        let mut base = Vec::with_capacity(row.len() * EF::DIMENSION);
        for &ext in row {
            let coeffs = builder
                .decompose_ext_to_base_coeffs_fresh_via_alu::<F>(ext)
                .map_err(|e| {
                    VerificationError::InvalidProofShape(alloc::format!(
                        "byte-hash opening: {e:?}"
                    ))
                })?;
            base.extend(coeffs);
        }
        base_rows.push(base);
    }
    verify_byte_hash_batch::<F, EF>(builder, hash, cap, dimensions, index_bits, &base_rows, salts)
}
