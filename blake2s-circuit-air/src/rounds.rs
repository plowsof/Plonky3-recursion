//! The BLAKE2s compression over several rows: `ROUNDS_PER_ROW` rounds a row, `ROWS_PER_COMPRESSION`
//! rows a compression. The table is about a sixth as wide as the one-row layout, so a proof opens
//! far fewer values per query.
//!
//! Each row carries the state going in, its rounds, the 16 block words as limbs, the 8 chaining
//! words as bits, the permuted block words its rounds read, a scratch area and the 8 output words
//! as limbs. The row's place in its compression comes from one-hot selectors the caller supplies
//! (preprocessed columns in the circuit table):
//!
//! - every row: its rounds, the bits, the permuted block words, and the outputs computed from the
//!   chaining bits, the scratch area and the row's last state;
//! - all rows but the last: the next row starts from this row's last state and carries the same
//!   block and chaining words;
//! - row 0: the state going in is the initial state; scratch holds t0, t1, f0, f1 as bits and
//!   range-checks block limbs 0..8;
//! - row 1: scratch range-checks block limbs 8..24; row 2: block limbs 24..32;
//! - the last row: scratch holds v[8..12] as bits and v[0..4] xor v[8..12], which the outputs use.
//!
//! An all-zero row satisfies every constraint with all selectors zero, so padding rows are zero.

use core::array;
use core::borrow::{Borrow, BorrowMut};
use core::mem::size_of;

use p3_air::AirBuilder;
use p3_air::utils::{pack_bits_le, u32_to_bits_le, xor_32_shift};
use p3_field::{PrimeCharacteristicRing, PrimeField64};

use crate::constants::{BITS_PER_LIMB, IV, ROUNDS, SIGMA, U32_LIMBS};
use crate::generation::{INPUT_WORDS, OUTPUT_WORDS, generate_trace_row_for_round, initial_state};
use crate::{Blake2sAir, Blake2sState, FullRound};

/// Rounds proved in one row.
pub const ROUNDS_PER_ROW: usize = 1;
/// Rows of one compression.
pub const ROWS_PER_COMPRESSION: usize = ROUNDS / ROUNDS_PER_ROW;
/// Bits in a row's scratch area.
pub const SCRATCH_BITS: usize = 256;
/// Limbs of the block words.
pub const BLOCK_LIMBS: usize = 16 * U32_LIMBS;

const _: () = assert!(ROUNDS.is_multiple_of(ROUNDS_PER_ROW));
// Rows 0, 1 and 2 range-check the block; the last row must be another.
const _: () = assert!(ROWS_PER_COMPRESSION >= 4);

/// Where each block limb is range-checked: `(row, scratch slot of 16 bits)`.
const fn block_limb_slot(limb: usize) -> (usize, usize) {
    if limb < 8 {
        (0, 8 + limb)
    } else if limb < 24 {
        (1, limb - 8)
    } else {
        (2, limb - 24)
    }
}

/// One row.
#[repr(C)]
pub struct Blake2sRoundRowCols<T> {
    /// The state before this row's rounds.
    pub state_in: Blake2sState<T>,
    pub rounds: [FullRound<T>; ROUNDS_PER_ROW],
    /// The 16 block words as 16-bit limbs.
    pub block: [[T; U32_LIMBS]; 16],
    /// The block words in the order each round reads them.
    pub block_permuted: [[[T; U32_LIMBS]; 16]; ROUNDS_PER_ROW],
    /// The 8 chaining words as bits.
    pub chaining: [[T; 32]; 8],
    pub scratch: [T; SCRATCH_BITS],
    /// The 8 output words as 16-bit limbs; only the last row's are the compression's output.
    pub outputs: [[T; U32_LIMBS]; OUTPUT_WORDS],
}

pub const NUM_ROUND_ROW_COLS: usize = size_of::<Blake2sRoundRowCols<u8>>();

impl<T> Borrow<Blake2sRoundRowCols<T>> for [T] {
    fn borrow(&self) -> &Blake2sRoundRowCols<T> {
        debug_assert_eq!(self.len(), NUM_ROUND_ROW_COLS);
        let (prefix, shorts, suffix) = unsafe { self.align_to::<Blake2sRoundRowCols<T>>() };
        debug_assert!(prefix.is_empty(), "Alignment should match");
        debug_assert!(suffix.is_empty(), "Alignment should match");
        debug_assert_eq!(shorts.len(), 1);
        &shorts[0]
    }
}

impl<T> BorrowMut<Blake2sRoundRowCols<T>> for [T] {
    fn borrow_mut(&mut self) -> &mut Blake2sRoundRowCols<T> {
        debug_assert_eq!(self.len(), NUM_ROUND_ROW_COLS);
        let (prefix, shorts, suffix) = unsafe { self.align_to_mut::<Blake2sRoundRowCols<T>>() };
        debug_assert!(prefix.is_empty(), "Alignment should match");
        debug_assert!(suffix.is_empty(), "Alignment should match");
        debug_assert_eq!(shorts.len(), 1);
        &mut shorts[0]
    }
}

impl<T: Copy> Blake2sRoundRowCols<T> {
    /// The state after this row's rounds.
    pub fn state_out(&self) -> &Blake2sState<T> {
        &self.rounds[ROUNDS_PER_ROW - 1].state_output
    }

    /// The columns the next row's constraints read: the state going out, the block and the
    /// chaining words, as offsets into the row.
    pub fn next_row_columns() -> alloc::vec::Vec<usize> {
        let cols: Blake2sRoundRowCols<usize> = column_indices();
        let mut out = alloc::vec::Vec::new();
        let state = |s: &Blake2sState<usize>, out: &mut alloc::vec::Vec<usize>| {
            out.extend(s.row0.iter().flatten());
            out.extend(s.row1.iter().flatten());
            out.extend(s.row2.iter().flatten());
            out.extend(s.row3.iter().flatten());
        };
        state(&cols.state_in, &mut out);
        out.extend(cols.block.iter().flatten());
        out.extend(cols.chaining.iter().flatten());
        out.sort_unstable();
        out
    }
}

fn column_indices() -> Blake2sRoundRowCols<usize> {
    let indices: [usize; NUM_ROUND_ROW_COLS] = array::from_fn(|i| i);
    unsafe {
        core::mem::transmute::<[usize; NUM_ROUND_ROW_COLS], Blake2sRoundRowCols<usize>>(indices)
    }
}

fn limbs_of<AB: AirBuilder>(bits: &[AB::Var; 32]) -> [AB::Expr; 2] {
    [
        pack_bits_le(bits[..BITS_PER_LIMB].iter().copied()),
        pack_bits_le(bits[BITS_PER_LIMB..].iter().copied()),
    ]
}

/// The input limbs a compression reads, in the circuit's order (block, chaining value, t0, t1, f0,
/// f1), read off row 0.
pub fn input_limbs<AB: AirBuilder>(
    row: &Blake2sRoundRowCols<AB::Var>,
) -> alloc::vec::Vec<AB::Expr> {
    let mut out = alloc::vec::Vec::with_capacity(2 * INPUT_WORDS);
    for w in &row.block {
        out.push(w[0].into());
        out.push(w[1].into());
    }
    for bits in &row.chaining {
        out.extend(limbs_of::<AB>(bits));
    }
    for w in 0..4 {
        let bits: &[AB::Var; 32] = row.scratch[32 * w..32 * w + 32].try_into().unwrap();
        out.extend(limbs_of::<AB>(bits));
    }
    out
}

/// The constraints of one row. `sel[p]` is one on row `p` of a compression and zero elsewhere,
/// all zero on padding rows.
pub fn eval_round_row<AB: AirBuilder>(
    builder: &mut AB,
    local: &Blake2sRoundRowCols<AB::Var>,
    next: &Blake2sRoundRowCols<AB::Var>,
    sel: &[AB::Expr; ROWS_PER_COMPRESSION],
) {
    let last_sel = sel[ROWS_PER_COMPRESSION - 1].clone();

    for bits in &local.chaining {
        builder.assert_bools(*bits);
    }
    builder.assert_bools(local.scratch);

    // The block words each round reads.
    for (rr, permuted) in local.block_permuted.iter().enumerate() {
        for (i, word) in permuted.iter().enumerate() {
            for (half, &limb) in word.iter().enumerate() {
                let chosen = (0..ROWS_PER_COMPRESSION).fold(AB::Expr::ZERO, |acc, p| {
                    acc + sel[p].clone() * local.block[SIGMA[p * ROUNDS_PER_ROW + rr][i]][half]
                });
                builder.assert_eq(limb, chosen);
            }
        }
    }

    // The rounds.
    for rr in 0..ROUNDS_PER_ROW {
        let m: [[AB::Expr; 2]; 16] = local.block_permuted[rr].map(|w| [w[0].into(), w[1].into()]);
        let input = if rr == 0 {
            &local.state_in
        } else {
            &local.rounds[rr - 1].state_output
        };
        Blake2sAir {}.verify_round(builder, input, &local.rounds[rr], &m);
    }

    // The next row of the same compression goes on from here.
    let link: AB::Expr = sel[..ROWS_PER_COMPRESSION - 1].iter().cloned().sum();
    {
        let mut t = builder.when_transition();
        let mut t = t.when(link);
        let out = local.state_out();
        for i in 0..4 {
            t.assert_eq_arrays(next.state_in.row0[i], out.row0[i]);
            t.assert_eq_arrays(next.state_in.row1[i], out.row1[i]);
            t.assert_eq_arrays(next.state_in.row2[i], out.row2[i]);
            t.assert_eq_arrays(next.state_in.row3[i], out.row3[i]);
        }
        for w in 0..16 {
            t.assert_eq_arrays(next.block[w], local.block[w]);
        }
        for w in 0..8 {
            t.assert_eq_arrays(next.chaining[w], local.chaining[w]);
        }
    }

    // Row 0: the initial state from the chaining value, IV and (t0, t1, f0, f1).
    {
        let mut b = builder.when(sel[0].clone());
        for i in 0..4 {
            let [lo, hi] = limbs_of::<AB>(&local.chaining[i]);
            b.assert_eq(local.state_in.row0[i][0], lo);
            b.assert_eq(local.state_in.row0[i][1], hi);
            b.assert_eq_arrays(local.state_in.row1[i], local.chaining[4 + i]);
            b.assert_eq(
                local.state_in.row2[i][0],
                AB::Expr::from_u32(IV[i] & 0xffff),
            );
            b.assert_eq(local.state_in.row2[i][1], AB::Expr::from_u32(IV[i] >> 16));
            for bit in 0..32 {
                let w: AB::Expr = local.scratch[32 * i + bit].into();
                let expected = if IV[4 + i] >> bit & 1 == 1 {
                    AB::Expr::ONE - w
                } else {
                    w
                };
                b.assert_eq(local.state_in.row3[i][bit], expected);
            }
        }
    }

    // Block limbs are range-checked by scratch bits on rows 0, 1 and 2.
    for limb in 0..BLOCK_LIMBS {
        let (row, slot) = block_limb_slot(limb);
        let packed: AB::Expr =
            pack_bits_le(local.scratch[16 * slot..16 * slot + 16].iter().copied());
        builder
            .when(sel[row].clone())
            .assert_eq(local.block[limb / 2][limb % 2], packed);
    }

    // The last row: v[8..12] as bits, and v[0..4] xor v[8..12].
    let out = local.state_out();
    {
        let mut b = builder.when(last_sel);
        for i in 0..4 {
            let row2_bits: &[AB::Var; 32] = local.scratch[32 * i..32 * i + 32].try_into().unwrap();
            let [lo, hi] = limbs_of::<AB>(row2_bits);
            b.assert_eq(out.row2[i][0], lo);
            b.assert_eq(out.row2[i][1], hi);
            let low_xor: &[AB::Var; 32] = local.scratch[128 + 32 * i..160 + 32 * i]
                .try_into()
                .unwrap();
            xor_32_shift(&mut b, &out.row0[i], low_xor, row2_bits, 0);
        }
    }

    // Outputs: h[0..4] xor (v[0..4] xor v[8..12]) and h[4..8] xor v[4..8] xor v[12..16]. On every
    // row, so no selector raises the degree; only the last row's are read.
    for w in 0..OUTPUT_WORDS {
        let bit = |b: usize| -> AB::Expr {
            let h: AB::Expr = local.chaining[w][b].into();
            if w < 4 {
                let x: AB::Expr = local.scratch[128 + 32 * w + b].into();
                h.xor(&x)
            } else {
                let r1: AB::Expr = out.row1[w - 4][b].into();
                let r3: AB::Expr = out.row3[w - 4][b].into();
                h.xor(&r1).xor(&r3)
            }
        };
        let lo: AB::Expr = pack_bits_le((0..16).map(bit));
        let hi: AB::Expr = pack_bits_le((16..32).map(bit));
        builder.assert_eq(local.outputs[w][0], lo);
        builder.assert_eq(local.outputs[w][1], hi);
    }
}

/// Fills the `ROWS_PER_COMPRESSION` rows of one compression of `input`.
pub fn generate_round_rows<F: PrimeField64>(
    rows: &mut [Blake2sRoundRowCols<F>],
    input: &[u32; INPUT_WORDS],
) {
    assert_eq!(rows.len(), ROWS_PER_COMPRESSION);
    let m: [u32; 16] = array::from_fn(|i| input[i]);
    let h: [u32; 8] = array::from_fn(|i| input[16 + i]);
    let limbs = |w: u32| [F::from_u16(w as u16), F::from_u16((w >> 16) as u16)];
    let mut state = initial_state(input);
    for (p, row) in rows.iter_mut().enumerate() {
        row.state_in = Blake2sState {
            row0: array::from_fn(|i| limbs(state[0][i])),
            row1: array::from_fn(|i| u32_to_bits_le(state[1][i])),
            row2: array::from_fn(|i| limbs(state[2][i])),
            row3: array::from_fn(|i| u32_to_bits_le(state[3][i])),
        };
        for rr in 0..ROUNDS_PER_ROW {
            let r = p * ROUNDS_PER_ROW + rr;
            let mv: [u32; 16] = array::from_fn(|i| m[SIGMA[r][i]]);
            row.block_permuted[rr] = array::from_fn(|i| limbs(mv[i]));
            generate_trace_row_for_round(&mut row.rounds[rr], &mut state, &mv);
        }
        row.block = array::from_fn(|i| limbs(m[i]));
        row.chaining = array::from_fn(|i| u32_to_bits_le(h[i]));

        let mut scratch = [0u32; SCRATCH_BITS / 32];
        let mut put16 = |slot: usize, v: u16| {
            scratch[slot / 2] |= u32::from(v) << (16 * (slot % 2));
        };
        if p == 0 {
            for w in 0..4 {
                put16(2 * w, input[24 + w] as u16);
                put16(2 * w + 1, (input[24 + w] >> 16) as u16);
            }
        }
        for limb in 0..BLOCK_LIMBS {
            let (row_p, slot) = block_limb_slot(limb);
            if row_p == p {
                put16(slot, (m[limb / 2] >> (16 * (limb % 2))) as u16);
            }
        }
        if p == ROWS_PER_COMPRESSION - 1 {
            for i in 0..4 {
                scratch[i] = state[2][i];
                scratch[4 + i] = state[0][i] ^ state[2][i];
            }
        }
        for (k, word) in scratch.iter().enumerate() {
            row.scratch[32 * k..32 * k + 32].copy_from_slice(&u32_to_bits_le::<F>(*word));
        }

        row.outputs = array::from_fn(|w| {
            let x = if w < 4 {
                scratch[4 + w]
            } else {
                state[1][w - 4] ^ state[3][w - 4]
            };
            limbs(h[w] ^ x)
        });
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use p3_air::{Air, BaseAir, WindowAccess, check_constraints};
    use p3_koala_bear::KoalaBear;
    use p3_matrix::dense::RowMajorMatrix;

    use super::*;
    use crate::generation::blake2s_compress;

    /// The row constraints with the selectors as extra main columns.
    struct WithSelectors;

    const W: usize = NUM_ROUND_ROW_COLS + ROWS_PER_COMPRESSION;

    impl<F> BaseAir<F> for WithSelectors {
        fn width(&self) -> usize {
            W
        }
        fn max_constraint_degree(&self) -> Option<usize> {
            Some(3)
        }
    }

    impl<AB: AirBuilder> Air<AB> for WithSelectors {
        fn eval(&self, builder: &mut AB) {
            let main = builder.main();
            let local = main.current_slice();
            let next = main.next_slice();
            let sel: [AB::Expr; ROWS_PER_COMPRESSION] =
                array::from_fn(|p| local[NUM_ROUND_ROW_COLS + p].into());
            let l: &Blake2sRoundRowCols<AB::Var> = local[..NUM_ROUND_ROW_COLS].borrow();
            let n: &Blake2sRoundRowCols<AB::Var> = next[..NUM_ROUND_ROW_COLS].borrow();
            eval_round_row(builder, l, n, &sel);
        }
    }

    fn trace(inputs: &[[u32; INPUT_WORDS]], height: usize) -> RowMajorMatrix<KoalaBear> {
        let mut values = KoalaBear::zero_vec(height * W);
        for (c, input) in inputs.iter().enumerate() {
            let mut rows: Vec<Blake2sRoundRowCols<KoalaBear>> = Vec::new();
            for _ in 0..ROWS_PER_COMPRESSION {
                let zero = [KoalaBear::ZERO; NUM_ROUND_ROW_COLS];
                rows.push(unsafe {
                    core::mem::transmute::<
                        [KoalaBear; NUM_ROUND_ROW_COLS],
                        Blake2sRoundRowCols<KoalaBear>,
                    >(zero)
                });
            }
            generate_round_rows(&mut rows, input);
            for (p, row) in rows.iter().enumerate() {
                let at = (c * ROWS_PER_COMPRESSION + p) * W;
                let flat: &[KoalaBear; NUM_ROUND_ROW_COLS] = unsafe { core::mem::transmute(row) };
                values[at..at + NUM_ROUND_ROW_COLS].copy_from_slice(flat);
                values[at + NUM_ROUND_ROW_COLS + p] = KoalaBear::ONE;
            }
        }
        RowMajorMatrix::new(values, W)
    }

    fn inputs() -> Vec<[u32; INPUT_WORDS]> {
        (1..4u32)
            .map(|seed| {
                array::from_fn(|i| {
                    seed.wrapping_mul(0x9e37_79b9).rotate_left(i as u32) ^ (i as u32 * 0x0101_0101)
                })
            })
            .collect()
    }

    #[test]
    fn rows_satisfy_the_constraints_and_output_the_compression() {
        let inputs = inputs();
        let t = trace(&inputs, 32);
        check_constraints(&WithSelectors, &t, &[]);
        for (c, input) in inputs.iter().enumerate() {
            let at = (c * ROWS_PER_COMPRESSION + ROWS_PER_COMPRESSION - 1) * W;
            let row: &Blake2sRoundRowCols<KoalaBear> =
                t.values[at..at + NUM_ROUND_ROW_COLS].borrow();
            let out = blake2s_compress(input);
            for (w, (limbs, want)) in row.outputs.iter().zip(out).enumerate() {
                let lo = limbs[0].as_canonical_u64() as u32;
                let hi = limbs[1].as_canonical_u64() as u32;
                assert_eq!(lo | hi << 16, want, "compression {c} word {w}");
            }
            let first = c * ROWS_PER_COMPRESSION * W;
            let row0: &Blake2sRoundRowCols<KoalaBear> =
                t.values[first..first + NUM_ROUND_ROW_COLS].borrow();
            let limbs: Vec<u64> = input_limbs_values(row0);
            let want: Vec<u64> = input
                .iter()
                .flat_map(|&w| [u64::from(w as u16), u64::from(w >> 16)])
                .collect();
            assert_eq!(limbs, want);
        }
    }

    fn input_limbs_values(row: &Blake2sRoundRowCols<KoalaBear>) -> Vec<u64> {
        let pack = |bits: &[KoalaBear]| {
            bits.iter()
                .rev()
                .fold(0u64, |a, b| 2 * a + b.as_canonical_u64())
        };
        let mut out: Vec<u64> = row
            .block
            .iter()
            .flatten()
            .map(|v| v.as_canonical_u64())
            .collect();
        for bits in &row.chaining {
            out.push(pack(&bits[..16]));
            out.push(pack(&bits[16..]));
        }
        for w in 0..4 {
            out.push(pack(&row.scratch[32 * w..32 * w + 16]));
            out.push(pack(&row.scratch[32 * w + 16..32 * w + 32]));
        }
        out
    }

    fn tampered(at_row: usize, col: usize) {
        let mut t = trace(&inputs(), 32);
        let i = at_row * W + col;
        t.values[i] += KoalaBear::ONE;
        check_constraints(&WithSelectors, &t, &[]);
    }

    fn offset_of(f: impl Fn(&Blake2sRoundRowCols<usize>) -> usize) -> usize {
        f(&column_indices())
    }

    #[test]
    #[should_panic]
    fn a_changed_output_limb_is_rejected() {
        tampered(ROWS_PER_COMPRESSION - 1, offset_of(|c| c.outputs[3][1]));
    }

    #[test]
    #[should_panic]
    fn a_changed_block_limb_on_a_later_row_is_rejected() {
        tampered(5, offset_of(|c| c.block[7][0]));
    }

    #[test]
    #[should_panic]
    fn a_broken_link_between_rows_is_rejected() {
        tampered(4, offset_of(|c| c.state_in.row0[2][0]));
    }

    #[test]
    #[should_panic]
    fn a_changed_counter_bit_is_rejected() {
        tampered(0, offset_of(|c| c.scratch[3]));
    }

    #[test]
    fn next_row_columns_cover_the_linked_ones() {
        let cols = Blake2sRoundRowCols::<usize>::next_row_columns();
        assert_eq!(cols.len(), 272 + BLOCK_LIMBS + 256);
        assert!(cols.windows(2).all(|w| w[0] < w[1]));
    }
}
