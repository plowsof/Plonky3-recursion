//! [`Blake2sCompressAir`] proves the circuit's BLAKE2s compressions.
//!
//! The main trace is `p3-blake2s-circuit-air`'s [`Blake2sAir`] trace, one compression per row,
//! followed by one column per exchanged limb: 56 input limbs (block, chaining value, t0, t1, f0,
//! f1), then 16 output limbs, each the little-endian packing of 16 of `Blake2sAir`'s boolean
//! columns. The lookups read these single columns, as in the BLAKE3 table.
//!
//! # Preprocessed columns
//!
//! Per row: `active`, `in_idx_0 … in_idx_55`, `out_idx_0 … out_idx_15`, `out_mult_0 … out_mult_15`.
//! Padding rows are zero, which disables every lookup; their main rows compress zero inputs.
//!
//! # Lookups (per row, on the `WitnessChecks` bus)
//!
//! - **Send** `[in_idx_j, input limb j, 0, …]` with multiplicity `-active`.
//! - **Receive** `[out_idx_j, output limb j, 0, …]` with multiplicity `out_mult_j`.

use alloc::vec;
use alloc::vec::Vec;
use core::borrow::{Borrow, BorrowMut};
use core::marker::PhantomData;

use p3_air::utils::pack_bits_le;
use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_blake2s_circuit_air::{Blake2sAir, Blake2sCols, NUM_BLAKE2S_COLS, generate_trace_row};
use p3_circuit::ops::{
    BLAKE2S_INPUT_LIMBS, BLAKE2S_INPUT_WORDS, BLAKE2S_OUTPUT_LIMBS, Blake2sCompressCircuitRow,
    blake2s_compress, words_to_limbs,
};
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use p3_uni_stark::SubAirBuilder;

/// Preprocessed values the circuit emits per call: `[active, in_idx × 56, (out_idx, out_mult) × 16]`.
pub const BLAKE2S_PREP_OP_WIDTH: usize = 1 + BLAKE2S_INPUT_LIMBS + 2 * BLAKE2S_OUTPUT_LIMBS;
/// Preprocessed columns per row: `[active, in_idx × 56, out_idx × 16, out_mult × 16]`.
pub const BLAKE2S_PREP_ROW_WIDTH: usize = BLAKE2S_PREP_OP_WIDTH;
/// Limb columns appended after the `Blake2sCols` block.
pub const BLAKE2S_LIMB_COLS: usize = BLAKE2S_INPUT_LIMBS + BLAKE2S_OUTPUT_LIMBS;
/// Main trace width.
pub const BLAKE2S_COMPRESS_WIDTH: usize = NUM_BLAKE2S_COLS + BLAKE2S_LIMB_COLS;

/// AIR for the BLAKE2s compression table.
#[derive(Debug, Clone)]
pub struct Blake2sCompressAir<F, const D: usize> {
    /// Per-call preprocessed values, [`BLAKE2S_PREP_OP_WIDTH`] per call.
    pub(crate) preprocessed: Vec<F>,
    pub(crate) min_height: usize,
    _phantom: PhantomData<F>,
}

impl<F: PrimeField64, const D: usize> Blake2sCompressAir<F, D> {
    /// An AIR over the given per-call preprocessed values.
    pub const fn new_with_preprocessed(preprocessed: Vec<F>, min_height: usize) -> Self {
        Self {
            preprocessed,
            min_height,
            _phantom: PhantomData,
        }
    }

    /// Calls described by the preprocessed values.
    pub const fn num_ops(&self) -> usize {
        self.preprocessed.len() / BLAKE2S_PREP_OP_WIDTH
    }

    /// Trace height: a power of two holding every call, at least `min_height`.
    pub fn height_for(num_ops: usize, min_height: usize) -> usize {
        num_ops
            .max(1)
            .next_power_of_two()
            .max(min_height.next_power_of_two())
    }

    /// Main trace for the given calls at exactly `height` rows; padding rows compress zeros.
    pub fn trace_to_matrix(ops: &[Blake2sCompressCircuitRow], height: usize) -> RowMajorMatrix<F> {
        assert!(height.is_power_of_two() && height >= ops.len());
        let mut values = F::zero_vec(height * BLAKE2S_COMPRESS_WIDTH);
        values
            .par_chunks_exact_mut(BLAKE2S_COMPRESS_WIDTH)
            .enumerate()
            .for_each(|(i, row)| {
                let input = ops.get(i).map_or([0; BLAKE2S_INPUT_WORDS], |op| op.input);
                let (cols, limbs) = row.split_at_mut(NUM_BLAKE2S_COLS);
                let cols: &mut Blake2sCols<F> = cols.borrow_mut();
                generate_trace_row(cols, &input);
                let mut words = input.to_vec();
                words.extend_from_slice(&blake2s_compress(&input));
                for (limb, value) in limbs.iter_mut().zip(words_to_limbs(&words)) {
                    *limb = F::from_u16(value);
                }
            });
        RowMajorMatrix::new(values, BLAKE2S_COMPRESS_WIDTH)
    }
}

impl<F: PrimeField64, const D: usize> BaseAir<F> for Blake2sCompressAir<F, D> {
    fn width(&self) -> usize {
        BLAKE2S_COMPRESS_WIDTH
    }

    fn preprocessed_width(&self) -> usize {
        BLAKE2S_PREP_ROW_WIDTH
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        let height = Self::height_for(self.num_ops(), self.min_height);
        let mut values = F::zero_vec(height * BLAKE2S_PREP_ROW_WIDTH);
        for (row, prep) in values
            .as_chunks_mut::<BLAKE2S_PREP_ROW_WIDTH>()
            .0
            .iter_mut()
            .zip(self.preprocessed.as_chunks::<BLAKE2S_PREP_OP_WIDTH>().0.iter())
        {
            row[..1 + BLAKE2S_INPUT_LIMBS].copy_from_slice(&prep[..1 + BLAKE2S_INPUT_LIMBS]);
            let outputs = &prep[1 + BLAKE2S_INPUT_LIMBS..];
            for (j, pair) in outputs.as_chunks::<2>().0.iter().enumerate() {
                row[1 + BLAKE2S_INPUT_LIMBS + j] = pair[0];
                row[1 + BLAKE2S_INPUT_LIMBS + BLAKE2S_OUTPUT_LIMBS + j] = pair[1];
            }
        }
        Some(RowMajorMatrix::new(values, BLAKE2S_PREP_ROW_WIDTH))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn preprocessed_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB, const D: usize> Air<AB> for Blake2sCompressAir<AB::F, D>
where
    AB: AirBuilder + InteractionBuilder,
    AB::F: PrimeField64,
{
    fn eval(&self, builder: &mut AB) {
        let mut sub = SubAirBuilder::<AB, Blake2sAir, AB::Var>::new(builder, 0..NUM_BLAKE2S_COLS);
        Blake2sAir {}.eval(&mut sub);

        let main = builder.main();
        let row = main.current_slice();
        let local: &Blake2sCols<AB::Var> = row[..NUM_BLAKE2S_COLS].borrow();
        let limbs = &row[NUM_BLAKE2S_COLS..];
        let prep = builder.preprocessed().clone();
        let prep_local = prep.current_slice();

        // Input words in the circuit's order (block, chaining value, t0, t1, f0, f1), then the
        // output words; each limb column packs 16 boolean columns.
        let words = local
            .inputs
            .iter()
            .chain(local.chaining_values.iter().flatten())
            .chain([
                &local.counter_low,
                &local.counter_hi,
                &local.final_low,
                &local.final_hi,
            ])
            .chain(local.outputs.iter().flatten());
        for (bits, pair) in words.zip(limbs.as_chunks::<2>().0.iter()) {
            let lo: AB::Expr = pack_bits_le(bits[..16].iter().copied());
            let hi: AB::Expr = pack_bits_le(bits[16..].iter().copied());
            builder.assert_eq(pair[0], lo);
            builder.assert_eq(pair[1], hi);
        }

        let tuple = |idx: AB::Expr, limb: AB::Var| {
            let mut values: Vec<AB::Expr> = Vec::with_capacity(1 + D);
            values.push(idx);
            values.push(limb.into());
            values.resize(1 + D, AB::Expr::ZERO);
            values
        };
        let active: AB::Expr = prep_local[0].into();
        for (j, &limb) in limbs[..BLAKE2S_INPUT_LIMBS].iter().enumerate() {
            builder.push_interaction(
                "WitnessChecks",
                tuple(prep_local[1 + j].into(), limb),
                Count::bounded(-active.clone(), 1),
            );
        }
        for (j, &limb) in limbs[BLAKE2S_INPUT_LIMBS..].iter().enumerate() {
            let idx = prep_local[1 + BLAKE2S_INPUT_LIMBS + j].into();
            let mult: AB::Expr =
                prep_local[1 + BLAKE2S_INPUT_LIMBS + BLAKE2S_OUTPUT_LIMBS + j].into();
            builder.push_interaction("WitnessChecks", tuple(idx, limb), Count::bounded(mult, 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use p3_air::check_constraints;
    use p3_koala_bear::KoalaBear;
    use p3_matrix::Matrix;

    use super::*;

    /// Filled rows satisfy `Blake2sAir`, and their limb columns hold the input and the native
    /// compression.
    #[test]
    fn filled_rows_satisfy_the_air_and_hold_the_compression() {
        let inputs: Vec<[u32; BLAKE2S_INPUT_WORDS]> = (1..4u32)
            .map(|seed| core::array::from_fn(|i| seed.wrapping_mul(0x9e37_79b9).rotate_left(i as u32)))
            .collect();
        let ops: Vec<_> = inputs
            .iter()
            .map(|&input| Blake2sCompressCircuitRow { input_wids: vec![], output_wids: vec![], input })
            .collect();
        let trace = Blake2sCompressAir::<KoalaBear, 8>::trace_to_matrix(&ops, 4);
        let block: Vec<KoalaBear> = trace
            .values
            .chunks_exact(BLAKE2S_COMPRESS_WIDTH)
            .flat_map(|row| row[..NUM_BLAKE2S_COLS].iter().copied())
            .collect();
        check_constraints(&Blake2sAir {}, &RowMajorMatrix::new(block, NUM_BLAKE2S_COLS), &[]);
        assert_eq!(trace.height(), 4);
        for (row, input) in trace.values.chunks_exact(BLAKE2S_COMPRESS_WIDTH).zip(&inputs) {
            let limb_cols: Vec<u16> =
                row[NUM_BLAKE2S_COLS..].iter().map(|v| v.as_canonical_u64() as u16).collect();
            let mut words = input.to_vec();
            words.extend_from_slice(&blake2s_compress(input));
            assert_eq!(limb_cols, words_to_limbs(&words));
        }
    }
}
