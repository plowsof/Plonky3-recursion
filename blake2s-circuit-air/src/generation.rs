use alloc::vec::Vec;
use core::array;

use p3_air::utils::u32_to_bits_le;
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;

use crate::columns::{Blake2sCols, NUM_BLAKE2S_COLS};
use crate::constants::{IV, ROUNDS, SIGMA};
use crate::{Blake2sState, FullRound};

/// Words of one compression's input: the 16 block words, the 8 chaining-value words, t0, t1, f0, f1.
pub const INPUT_WORDS: usize = 28;
/// Words of one compression's output: the next chaining value.
pub const OUTPUT_WORDS: usize = 8;

/// The BLAKE2s compression function.
pub fn blake2s_compress(input: &[u32; INPUT_WORDS]) -> [u32; OUTPUT_WORDS] {
    let m: [u32; 16] = array::from_fn(|i| input[i]);
    let h: [u32; 8] = array::from_fn(|i| input[16 + i]);
    let mut state = initial_state(input);
    for r in 0..ROUNDS {
        let mv: [u32; 16] = array::from_fn(|i| m[SIGMA[r][i]]);
        round(&mut state, &mv);
    }
    array::from_fn(|i| h[i] ^ state[i / 4][i % 4] ^ state[2 + i / 4][i % 4])
}

pub(crate) fn initial_state(input: &[u32; INPUT_WORDS]) -> [[u32; 4]; 4] {
    [
        array::from_fn(|i| input[16 + i]),
        array::from_fn(|i| input[20 + i]),
        array::from_fn(|i| IV[i]),
        array::from_fn(|i| IV[4 + i] ^ input[24 + i]),
    ]
}

fn round(state: &mut [[u32; 4]; 4], m: &[u32; 16]) {
    for i in 0..4 {
        (state[0][i], state[1][i], state[2][i], state[3][i]) = verifiable_half_round(state[0][i], state[1][i], state[2][i], state[3][i], m[2 * i], false);
        (state[0][i], state[1][i], state[2][i], state[3][i]) = verifiable_half_round(state[0][i], state[1][i], state[2][i], state[3][i], m[2 * i + 1], true);
    }
    for i in 0..4 {
        let (a, b, c, d) = (i, (i + 1) % 4, (i + 2) % 4, (i + 3) % 4);
        (state[0][a], state[1][b], state[2][c], state[3][d]) = verifiable_half_round(state[0][a], state[1][b], state[2][c], state[3][d], m[8 + 2 * i], false);
        (state[0][a], state[1][b], state[2][c], state[3][d]) = verifiable_half_round(state[0][a], state[1][b], state[2][c], state[3][d], m[9 + 2 * i], true);
    }
}

/// The trace for `inputs`, one row each; their number must be a power of two.
pub fn generate_trace_rows<F: PrimeField64>(inputs: Vec<[u32; INPUT_WORDS]>, extra_capacity_bits: usize) -> RowMajorMatrix<F> {
    let num_rows = inputs.len();
    assert!(num_rows.is_power_of_two(), "pad the inputs to a power of two");
    let trace_length = num_rows * NUM_BLAKE2S_COLS;
    let mut long_trace = F::zero_vec(trace_length << extra_capacity_bits);
    long_trace.truncate(trace_length);
    let mut trace = RowMajorMatrix::new(long_trace, NUM_BLAKE2S_COLS);
    let (prefix, rows, suffix) = unsafe { trace.values.align_to_mut::<Blake2sCols<F>>() };
    assert!(prefix.is_empty() && suffix.is_empty(), "Alignment should match");
    rows.par_iter_mut().zip(inputs).for_each(|(row, input)| generate_trace_row(row, &input));
    trace
}

/// Fills one row for a compression of `input`.
pub fn generate_trace_row<F: PrimeField64>(row: &mut Blake2sCols<F>, input: &[u32; INPUT_WORDS]) {
    row.inputs = array::from_fn(|i| u32_to_bits_le(input[i]));
    row.chaining_values = array::from_fn(|i| array::from_fn(|j| u32_to_bits_le(input[16 + 4 * i + j])));
    row.counter_low = u32_to_bits_le(input[24]);
    row.counter_hi = u32_to_bits_le(input[25]);
    row.final_low = u32_to_bits_le(input[26]);
    row.final_hi = u32_to_bits_le(input[27]);
    let limbs = |w: u32| [F::from_u16(w as u16), F::from_u16((w >> 16) as u16)];
    row.initial_row0 = array::from_fn(|i| limbs(input[16 + i]));
    row.initial_row2 = array::from_fn(|i| limbs(IV[i]));
    row.initial_row3 = array::from_fn(|i| u32_to_bits_le(IV[4 + i] ^ input[24 + i]));

    let m: [u32; 16] = array::from_fn(|i| input[i]);
    let mut state = initial_state(input);
    for r in 0..ROUNDS {
        let mv: [u32; 16] = array::from_fn(|i| m[SIGMA[r][i]]);
        generate_trace_row_for_round(&mut row.full_rounds[r], &mut state, &mv);
    }
    row.final_row2_bits = array::from_fn(|i| u32_to_bits_le(state[2][i]));
    row.final_low_xor = array::from_fn(|i| u32_to_bits_le(state[0][i] ^ state[2][i]));
    row.outputs[0] = array::from_fn(|i| u32_to_bits_le(input[16 + i] ^ state[0][i] ^ state[2][i]));
    row.outputs[1] = array::from_fn(|i| u32_to_bits_le(input[20 + i] ^ state[1][i] ^ state[3][i]));
}

pub(crate) fn generate_trace_row_for_round<F: PrimeField64>(
    round_data: &mut FullRound<F>,
    state: &mut [[u32; 4]; 4],
    m_vec: &[u32; 16],
) {
    // We populate the round_data as we iterate through and compute the permutation following the reference implementation.

    // We start by performing the first half of the four column quarter round functions.
    (0..4).for_each(|i| {
        (state[0][i], state[1][i], state[2][i], state[3][i]) = verifiable_half_round(
            state[0][i],
            state[1][i],
            state[2][i],
            state[3][i],
            m_vec[2 * i],
            false,
        );
    });

    // After the first four operations we need to save a copy of the state into the trace.
    save_state_to_trace(&mut round_data.state_prime, state);

    // Next we do the second half of the four column quarter round functions.
    (0..4).for_each(|i| {
        (state[0][i], state[1][i], state[2][i], state[3][i]) = verifiable_half_round(
            state[0][i],
            state[1][i],
            state[2][i],
            state[3][i],
            m_vec[2 * i + 1],
            true,
        );
    });

    // Again we save another copy of the state.
    save_state_to_trace(&mut round_data.state_middle, state);

    // We repeat with the diagonals quarter round function.

    // Do the first half of the four diagonal quarter round functions.
    (0..4).for_each(|i| {
        (
            state[0][i],
            state[1][(i + 1) % 4],
            state[2][(i + 2) % 4],
            state[3][(i + 3) % 4],
        ) = verifiable_half_round(
            state[0][i],
            state[1][(i + 1) % 4],
            state[2][(i + 2) % 4],
            state[3][(i + 3) % 4],
            m_vec[8 + 2 * i],
            false,
        );
    });

    // Save a copy of the state to the trace.
    save_state_to_trace(&mut round_data.state_middle_prime, state);

    // Do the second half of the four diagonal quarter round functions.
    (0..4).for_each(|i| {
        (
            state[0][i],
            state[1][(i + 1) % 4],
            state[2][(i + 2) % 4],
            state[3][(i + 3) % 4],
        ) = verifiable_half_round(
            state[0][i],
            state[1][(i + 1) % 4],
            state[2][(i + 2) % 4],
            state[3][(i + 3) % 4],
            m_vec[9 + 2 * i],
            true,
        );
    });

    // Save a copy of the state to the trace.
    save_state_to_trace(&mut round_data.state_output, state);
}

/// Perform half of a quarter round on the given elements.
///
/// The boolean flag, indicates whether this is the first (false) or second (true) half round.
const fn verifiable_half_round(
    mut a: u32,
    mut b: u32,
    mut c: u32,
    mut d: u32,
    m: u32,
    flag: bool,
) -> (u32, u32, u32, u32) {
    let (rot_1, rot_2) = if flag { (8, 7) } else { (16, 12) };

    // The first summation:
    a = a.wrapping_add(b);
    a = a.wrapping_add(m);

    // The first xor:
    d = (d ^ a).rotate_right(rot_1);

    // The second summation:
    c = c.wrapping_add(d);

    // The second xor:
    b = (b ^ c).rotate_right(rot_2);

    (a, b, c, d)
}

fn save_state_to_trace<R: PrimeCharacteristicRing>(
    trace: &mut Blake2sState<R>,
    state: &[[u32; 4]; 4],
) {
    trace.row0 = array::from_fn(|i| {
        [
            R::from_u16(state[0][i] as u16), // Store the bottom 16 bits packed.
            R::from_u16((state[0][i] >> 16) as u16), // Store the top 16 bits packed.
        ]
    });
    trace.row1 = array::from_fn(|i| u32_to_bits_le(state[1][i])); // Store all 32 bits unpacked.
    trace.row2 = array::from_fn(|i| {
        [
            R::from_u16(state[2][i] as u16), // Store the bottom 16 bits packed.
            R::from_u16((state[2][i] >> 16) as u16), // Store the top 16 bits packed.
        ]
    });
    trace.row3 = array::from_fn(|i| u32_to_bits_le(state[3][i])); // Store all 32 bits unpacked.
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::borrow::Borrow;

    use blake2::{Blake2s256, Digest};
    use p3_air::check_constraints;
    use p3_air::utils::u32_to_bits_le;
    use p3_koala_bear::KoalaBear;
    use p3_matrix::Matrix;

    use super::*;
    use crate::Blake2sAir;

    /// BLAKE2s-256 of `msg` through `blake2s_compress`, returning the hash and each compression's input.
    fn hash(msg: &[u8]) -> ([u8; 32], Vec<[u32; INPUT_WORDS]>) {
        let mut h = IV;
        h[0] ^= 0x0101_0020;
        let blocks = msg.len().div_ceil(64).max(1);
        let mut inputs = vec![];
        for b in 0..blocks {
            let mut block = [0u8; 64];
            let chunk = &msg[64 * b..msg.len().min(64 * (b + 1))];
            block[..chunk.len()].copy_from_slice(chunk);
            let last = b + 1 == blocks;
            let t = if last { msg.len() } else { 64 * (b + 1) } as u64;
            let mut input = [0u32; INPUT_WORDS];
            for i in 0..16 {
                input[i] = u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
            }
            input[16..24].copy_from_slice(&h);
            input[24] = t as u32;
            input[25] = (t >> 32) as u32;
            input[26] = if last { u32::MAX } else { 0 };
            inputs.push(input);
            h = blake2s_compress(&input);
        }
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_le_bytes());
        }
        (out, inputs)
    }

    #[test]
    fn compression_matches_the_blake2_crate() {
        for len in [0usize, 1, 31, 63, 64, 65, 128, 200] {
            let msg: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
            let (ours, _) = hash(&msg);
            let theirs: [u8; 32] = Blake2s256::digest(&msg).into();
            assert_eq!(ours, theirs, "length {len}");
        }
    }

    #[test]
    fn trace_rows_satisfy_the_air_and_output_the_compression() {
        let msg: Vec<u8> = (0..200).map(|i| (i * 13 + 5) as u8).collect();
        let (_, mut inputs) = hash(&msg);
        while !inputs.len().is_power_of_two() {
            inputs.push([0; INPUT_WORDS]);
        }
        let trace = generate_trace_rows::<KoalaBear>(inputs.clone(), 0);
        check_constraints(&Blake2sAir {}, &trace, &[]);
        for (r, input) in inputs.iter().enumerate() {
            let row = trace.row_slice(r).unwrap();
            let row: &Blake2sCols<KoalaBear> = (*row).borrow();
            let out = blake2s_compress(input);
            for i in 0..8 {
                assert_eq!(row.outputs[i / 4][i % 4], u32_to_bits_le(out[i]));
            }
        }
    }

    #[test]
    #[should_panic]
    fn a_wrong_output_bit_is_rejected() {
        let mut trace = generate_trace_rows::<KoalaBear>(vec![[7; INPUT_WORDS]; 2], 0);
        let at = NUM_BLAKE2S_COLS - 5;
        let v = trace.values[at];
        trace.values[at] = KoalaBear::ONE - v;
        check_constraints(&Blake2sAir {}, &trace, &[]);
    }
}
