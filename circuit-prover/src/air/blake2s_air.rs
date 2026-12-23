//! [`Blake2sCompressAir`] proves the circuit's BLAKE2s compressions.
//!
//! The main trace is `p3-blake2s-circuit-air`'s round rows (`ROWS_PER_COMPRESSION` rows a
//! compression, `ROUNDS_PER_ROW` rounds a row), then [`BUS_SLOTS`] bus columns. Each row
//! exchanges up to [`BUS_SLOTS`] limbs: rows 0 to 3 send the 56 input limbs, the last row
//! receives the 16 output limbs. A bus column equals the limb its row and slot carry, chosen by
//! the row selectors, so each lookup reads one column.
//!
//! # Preprocessed columns
//!
//! Per row: `idx_0 … idx_15`, `mult_0 … mult_15`, then one selector per row of a compression.
//! A slot carrying input limb `j` has the call's `in_idx_j` and multiplicity `-1`; a slot
//! carrying output limb `j` has `out_idx_j` and `out_mult_j`; other slots are zero. The selectors
//! are one-hot on every row of a compression. Padding rows are zero, which disables every lookup
//! and every row-specific constraint; their main rows are zero.
//!
//! # Lookups (per row, on the `WitnessChecks` bus)
//!
//! - `[idx_s, bus_s, 0, …]` with multiplicity `mult_s`, for each slot `s`.

use alloc::vec;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::marker::PhantomData;

use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_blake2s_circuit_air::{
    Blake2sRoundRowCols, NUM_ROUND_ROW_COLS, ROWS_PER_COMPRESSION, eval_round_row,
    generate_round_rows, input_limbs,
};
use p3_circuit::ops::{
    BLAKE2S_INPUT_LIMBS, BLAKE2S_INPUT_WORDS, BLAKE2S_OUTPUT_LIMBS, Blake2sCompressCircuitRow,
    blake2s_compress, words_to_limbs,
};
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_lookup::{Count, InteractionBuilder};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;

/// Preprocessed values the circuit emits per call: `[active, in_idx × 56, (out_idx, out_mult) × 16]`.
pub const BLAKE2S_PREP_OP_WIDTH: usize = 1 + BLAKE2S_INPUT_LIMBS + 2 * BLAKE2S_OUTPUT_LIMBS;
/// Limbs a row exchanges on the bus.
pub const BUS_SLOTS: usize = 16;
/// Offset of the multiplicities in a preprocessed row.
const MULT: usize = BUS_SLOTS;
/// Offset of the row selectors in a preprocessed row.
const SEL: usize = 2 * BUS_SLOTS;
/// Preprocessed columns per row: `[idx × 16, mult × 16, sel × rows]`.
pub const BLAKE2S_PREP_ROW_WIDTH: usize = SEL + ROWS_PER_COMPRESSION;
/// Main trace width.
pub const BLAKE2S_COMPRESS_WIDTH: usize = NUM_ROUND_ROW_COLS + BUS_SLOTS;

/// What a row's bus slot carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Input(usize),
    Output(usize),
    Empty,
}

/// The limb row `p` of a compression exchanges in slot `s`. Input limbs are in the circuit's
/// order: block 0..32, chaining value 32..48, t0, t1, f0, f1 48..56.
const fn slot(p: usize, s: usize) -> Slot {
    if p == ROWS_PER_COMPRESSION - 1 {
        return Slot::Output(s);
    }
    match (p, s) {
        (0, 0..8) => Slot::Input(48 + s),
        (0, _) => Slot::Input(s - 8),
        (1, _) => Slot::Input(8 + s),
        (2, 0..8) => Slot::Input(24 + s),
        (2, _) => Slot::Input(32 + s - 8),
        (3, 0..8) => Slot::Input(40 + s),
        _ => Slot::Empty,
    }
}

const _: () = assert!(ROWS_PER_COMPRESSION > 4);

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

    /// Trace height: a power of two holding every call's rows, at least `min_height`.
    pub fn height_for(num_ops: usize, min_height: usize) -> usize {
        (num_ops.max(1) * ROWS_PER_COMPRESSION)
            .next_power_of_two()
            .max(min_height.next_power_of_two())
    }

    /// Main trace for the given calls at exactly `height` rows; padding rows are zero.
    pub fn trace_to_matrix(ops: &[Blake2sCompressCircuitRow], height: usize) -> RowMajorMatrix<F> {
        assert!(height.is_power_of_two() && height >= ops.len() * ROWS_PER_COMPRESSION);
        let mut values = F::zero_vec(height * BLAKE2S_COMPRESS_WIDTH);
        values
            .par_chunks_exact_mut(BLAKE2S_COMPRESS_WIDTH * ROWS_PER_COMPRESSION)
            .zip(ops.par_iter())
            .for_each(|(chunk, op)| fill_call(&op.input, chunk));
        RowMajorMatrix::new(values, BLAKE2S_COMPRESS_WIDTH)
    }

    /// The last [`BUS_SLOTS`] columns of [`Self::trace_to_matrix`] alone.
    ///
    /// They hold every call's input and output limbs, which determine the other columns, and they
    /// are the only main columns the lookups read.
    pub fn bus_trace_to_matrix(
        ops: &[Blake2sCompressCircuitRow],
        height: usize,
    ) -> RowMajorMatrix<F> {
        assert!(height.is_power_of_two() && height >= ops.len() * ROWS_PER_COMPRESSION);
        let mut values = F::zero_vec(height * BUS_SLOTS);
        values
            .par_chunks_exact_mut(BUS_SLOTS * ROWS_PER_COMPRESSION)
            .zip(ops.par_iter())
            .for_each(|(chunk, op)| {
                let mut words = op.input.to_vec();
                words.extend_from_slice(&blake2s_compress(&op.input));
                let limbs = words_to_limbs(&words);
                for (p, out) in chunk.chunks_exact_mut(BUS_SLOTS).enumerate() {
                    fill_bus_row(&limbs, p, out);
                }
            });
        RowMajorMatrix::new(values, BUS_SLOTS)
    }

    /// Write the table of [`Self::trace_to_matrix`] into `out`, which holds zeros, from its last
    /// [`BUS_SLOTS`] columns alone ([`Self::bus_trace_to_matrix`]).
    ///
    /// Padding rows are left untouched. Returns false, with `out` unfinished, if `bus` does not
    /// hold such a table's columns.
    pub fn trace_from_bus(bus: &[F], out: &mut [F]) -> bool {
        const BUS: usize = BUS_SLOTS * ROWS_PER_COMPRESSION;
        const ALL: usize = BLAKE2S_COMPRESS_WIDTH * ROWS_PER_COMPRESSION;
        let height = bus.len() / BUS_SLOTS;
        let padding = bus.chunks_exact(BUS).remainder();
        if bus.len() != height * BUS_SLOTS
            || out.len() != height * BLAKE2S_COMPRESS_WIDTH
            || !padding.iter().all(F::is_zero)
        {
            return false;
        }
        out.par_chunks_exact_mut(ALL)
            .zip(bus.par_chunks_exact(BUS))
            .all(|(rows, given)| {
                // No compression has only zeros as its inputs and outputs.
                if given.iter().all(F::is_zero) {
                    return true;
                }
                let mut limbs = [0u16; BLAKE2S_INPUT_LIMBS];
                for (i, value) in given.iter().enumerate() {
                    if let Slot::Input(j) = slot(i / BUS_SLOTS, i % BUS_SLOTS) {
                        let Ok(limb) = u16::try_from(value.as_canonical_u64()) else {
                            return false;
                        };
                        limbs[j] = limb;
                    }
                }
                let input: [u32; BLAKE2S_INPUT_WORDS] = core::array::from_fn(|i| {
                    u32::from(limbs[2 * i]) | (u32::from(limbs[2 * i + 1]) << 16)
                });
                fill_call(&input, rows);
                rows.chunks_exact(BLAKE2S_COMPRESS_WIDTH)
                    .zip(given.chunks_exact(BUS_SLOTS))
                    .all(|(row, last)| row[NUM_ROUND_ROW_COLS..] == *last)
            })
    }
}

/// One compression's rows of the main trace.
fn fill_call<F: PrimeField64>(input: &[u32; BLAKE2S_INPUT_WORDS], out: &mut [F]) {
    let mut rows = F::zero_vec(ROWS_PER_COMPRESSION * NUM_ROUND_ROW_COLS);
    {
        let (prefix, cols, suffix) = unsafe { rows.align_to_mut::<Blake2sRoundRowCols<F>>() };
        assert!(
            prefix.is_empty() && suffix.is_empty(),
            "Alignment should match"
        );
        generate_round_rows(cols, input);
    }
    let mut words = input.to_vec();
    words.extend_from_slice(&blake2s_compress(input));
    let limbs = words_to_limbs(&words);
    for (p, (out, row)) in out
        .chunks_exact_mut(BLAKE2S_COMPRESS_WIDTH)
        .zip(rows.chunks_exact(NUM_ROUND_ROW_COLS))
        .enumerate()
    {
        out[..NUM_ROUND_ROW_COLS].copy_from_slice(row);
        fill_bus_row(&limbs, p, &mut out[NUM_ROUND_ROW_COLS..]);
    }
}

/// Row `p`'s bus columns for a compression with these input and output limbs.
fn fill_bus_row<F: PrimeCharacteristicRing>(limbs: &[u16], p: usize, out: &mut [F]) {
    for (s, cell) in out.iter_mut().enumerate() {
        *cell = match slot(p, s) {
            Slot::Input(j) => F::from_u16(limbs[j]),
            Slot::Output(j) => F::from_u16(limbs[BLAKE2S_INPUT_LIMBS + j]),
            Slot::Empty => F::ZERO,
        };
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
        values
            .par_chunks_exact_mut(BLAKE2S_PREP_ROW_WIDTH * ROWS_PER_COMPRESSION)
            .zip(self.preprocessed.par_chunks_exact(BLAKE2S_PREP_OP_WIDTH))
            .for_each(|(rows, prep)| {
                let active = prep[0];
                let outputs = &prep[1 + BLAKE2S_INPUT_LIMBS..];
                for (p, row) in rows.chunks_exact_mut(BLAKE2S_PREP_ROW_WIDTH).enumerate() {
                    row[SEL + p] = F::ONE;
                    for s in 0..BUS_SLOTS {
                        let (idx, mult) = match slot(p, s) {
                            Slot::Input(j) => (prep[1 + j], -active),
                            Slot::Output(j) => (outputs[2 * j], outputs[2 * j + 1]),
                            Slot::Empty => (F::ZERO, F::ZERO),
                        };
                        row[s] = idx;
                        row[MULT + s] = mult;
                    }
                }
            });
        Some(RowMajorMatrix::new(values, BLAKE2S_PREP_ROW_WIDTH))
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        Blake2sRoundRowCols::<F>::next_row_columns()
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
        let main = builder.main();
        let local_row = main.current_slice();
        let local: &Blake2sRoundRowCols<AB::Var> = local_row[..NUM_ROUND_ROW_COLS].borrow();
        let next: &Blake2sRoundRowCols<AB::Var> = main.next_slice()[..NUM_ROUND_ROW_COLS].borrow();
        let bus = &local_row[NUM_ROUND_ROW_COLS..];
        let prep = builder.preprocessed().clone();
        let prep_local = prep.current_slice();
        let sel: [AB::Expr; ROWS_PER_COMPRESSION] =
            core::array::from_fn(|p| prep_local[SEL + p].into());

        eval_round_row(builder, local, next, &sel);

        // Each bus column is the limb its row and slot carry.
        let inputs = input_limbs::<AB>(local);
        for (s, &value) in bus.iter().enumerate() {
            let chosen =
                (0..ROWS_PER_COMPRESSION).fold(AB::Expr::ZERO, |acc, p| match slot(p, s) {
                    Slot::Input(j) => acc + sel[p].clone() * inputs[j].clone(),
                    Slot::Output(j) => acc + sel[p].clone() * local.outputs[j / 2][j % 2],
                    Slot::Empty => acc,
                });
            builder.assert_eq(value, chosen);
        }

        for (s, &value) in bus.iter().enumerate() {
            let mut values: Vec<AB::Expr> = Vec::with_capacity(1 + D);
            values.push(prep_local[s].into());
            values.push(value.into());
            values.resize(1 + D, AB::Expr::ZERO);
            builder.push_interaction(
                "WitnessChecks",
                values,
                Count::bounded(prep_local[MULT + s].into(), 1),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use p3_koala_bear::KoalaBear;
    use p3_matrix::Matrix;

    use super::*;

    /// The bus trace is the full trace's last columns, padding rows included.
    #[test]
    fn bus_trace_is_the_last_columns() {
        let ops: Vec<_> = (1..6u32)
            .map(|seed| Blake2sCompressCircuitRow {
                input_wids: vec![],
                output_wids: vec![],
                input: core::array::from_fn(|i| {
                    seed.wrapping_mul(0x9e37_79b9).rotate_left(i as u32)
                }),
            })
            .collect();
        let height = Blake2sCompressAir::<KoalaBear, 8>::height_for(ops.len(), 128);
        let full = Blake2sCompressAir::<KoalaBear, 8>::trace_to_matrix(&ops, height);
        let bus = Blake2sCompressAir::<KoalaBear, 8>::bus_trace_to_matrix(&ops, height);
        assert_eq!(bus.height(), height);
        for (all, last) in full
            .values
            .chunks_exact(BLAKE2S_COMPRESS_WIDTH)
            .zip(bus.values.chunks_exact(BUS_SLOTS))
        {
            assert_eq!(&all[NUM_ROUND_ROW_COLS..], last);
        }
    }

    /// The whole table comes back from the bus trace, and a changed limb is noticed.
    #[test]
    fn table_from_the_bus_trace() {
        let mut inputs: Vec<[u32; BLAKE2S_INPUT_WORDS]> = (1..6u32)
            .map(|seed| {
                core::array::from_fn(|i| seed.wrapping_mul(0x9e37_79b9).rotate_left(i as u32))
            })
            .collect();
        // Not padding, though every input is zero.
        inputs.insert(2, [0; BLAKE2S_INPUT_WORDS]);
        let ops: Vec<_> = inputs
            .iter()
            .map(|&input| Blake2sCompressCircuitRow {
                input_wids: vec![],
                output_wids: vec![],
                input,
            })
            .collect();
        type Table = Blake2sCompressAir<KoalaBear, 8>;
        let height = Table::height_for(ops.len(), 128);
        let full = Table::trace_to_matrix(&ops, height).values;
        let bus = Table::bus_trace_to_matrix(&ops, height).values;
        let mut made = KoalaBear::zero_vec(full.len());
        assert!(Table::trace_from_bus(&bus, &mut made));
        assert_eq!(made, full);

        let output = (ROWS_PER_COMPRESSION - 1) * BUS_SLOTS;
        let padding = ops.len() * ROWS_PER_COMPRESSION * BUS_SLOTS;
        for changed in [0, output, 4 * BUS_SLOTS, padding, bus.len() - 1] {
            let mut bus = bus.clone();
            bus[changed] += KoalaBear::ONE;
            let mut made = KoalaBear::zero_vec(full.len());
            assert!(!Table::trace_from_bus(&bus, &mut made), "limb {changed}");
        }
        assert!(!Table::trace_from_bus(&bus, &mut made[1..]));
    }

    /// The last row of each compression holds its output limbs.
    #[test]
    fn last_rows_hold_the_compression() {
        let inputs: Vec<[u32; BLAKE2S_INPUT_WORDS]> = (1..4u32)
            .map(|seed| {
                core::array::from_fn(|i| seed.wrapping_mul(0x9e37_79b9).rotate_left(i as u32))
            })
            .collect();
        let ops: Vec<_> = inputs
            .iter()
            .map(|&input| Blake2sCompressCircuitRow {
                input_wids: vec![],
                output_wids: vec![],
                input,
            })
            .collect();
        let height = Blake2sCompressAir::<KoalaBear, 8>::height_for(ops.len(), 1);
        let trace = Blake2sCompressAir::<KoalaBear, 8>::trace_to_matrix(&ops, height);
        assert_eq!(trace.height(), height);
        for (c, input) in inputs.iter().enumerate() {
            let r = (c + 1) * ROWS_PER_COMPRESSION - 1;
            let row = &trace.values
                [r * BLAKE2S_COMPRESS_WIDTH..r * BLAKE2S_COMPRESS_WIDTH + NUM_ROUND_ROW_COLS];
            let row: &Blake2sRoundRowCols<KoalaBear> = row.borrow();
            let got: Vec<u16> = row
                .outputs
                .iter()
                .flatten()
                .map(|v| v.as_canonical_u64() as u16)
                .collect();
            assert_eq!(got, words_to_limbs(&blake2s_compress(input)));
            let r = (c + 1) * ROWS_PER_COMPRESSION - 1;
            let bus: Vec<u16> = trace.values
                [r * BLAKE2S_COMPRESS_WIDTH + NUM_ROUND_ROW_COLS..(r + 1) * BLAKE2S_COMPRESS_WIDTH]
                .iter()
                .map(|v| v.as_canonical_u64() as u16)
                .collect();
            assert_eq!(bus, got);
        }
    }
}
