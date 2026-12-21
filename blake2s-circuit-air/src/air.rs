use alloc::vec;
use alloc::vec::Vec;
use core::borrow::Borrow;

use itertools::izip;
use p3_air::utils::{add2, add3, pack_bits_le, xor_32_shift};
use p3_air::{Air, AirBuilder, BaseAir, WindowAccess};
use p3_field::PrimeCharacteristicRing;

use crate::columns::{Blake2sCols, NUM_BLAKE2S_COLS};
use crate::constants::{BITS_PER_LIMB, IV, ROUNDS, SIGMA};
use crate::{Blake2sState, FullRound, QuarterRound};

/// Assumes the field size is at least 2^20 (16-bit limbs plus carries).
#[derive(Debug, Default, Clone, Copy)]
pub struct Blake2sAir {}

impl Blake2sAir {
    /// Verify that the quarter round function has been correctly computed.
    ///
    /// We assume that the values in a, b, c, d have all been range checked to be
    /// either boolean (for b, d) or < 2^16 (for a, c). This both range checks all x', x''
    /// and auxiliary variables as well as checking the relevant constraints between
    /// them to conclude that the outputs are correct given the inputs.
    fn quarter_round_function<AB: AirBuilder>(
        &self,
        builder: &mut AB,
        trace: &QuarterRound<'_, <AB as AirBuilder>::Var, <AB as AirBuilder>::Expr>,
    ) {
        // We need to pack some bits together to verify the additions.
        // First we verify a' = a + b + m_{2i} mod 2^32
        let b_0_16 = pack_bits_le(trace.b[..BITS_PER_LIMB].iter().copied());
        let b_16_32 = pack_bits_le(trace.b[BITS_PER_LIMB..].iter().copied());

        add3(
            builder,
            trace.a_prime,
            trace.a,
            &[b_0_16, b_16_32],
            trace.m_two_i,
        );

        // Next we verify that d' = (a' ^ d) >> 16 which is equivalently:  a' = d ^ (d' << 16)
        // This also range checks d' and a'.
        xor_32_shift(builder, trace.a_prime, trace.d, trace.d_prime, 16);

        // Next we verify c' = c + d' mod 2^32
        let d_prime_0_16 = pack_bits_le(trace.d_prime[..BITS_PER_LIMB].iter().copied());
        let d_prime_16_32 = pack_bits_le(trace.d_prime[BITS_PER_LIMB..].iter().copied());
        add2(
            builder,
            trace.c_prime,
            trace.c,
            &[d_prime_0_16, d_prime_16_32],
        );

        // Next we verify that b' = (c' ^ b) >> 12 which is equivalently: c' = b ^ (b' << 12)
        // This also range checks b' and c'.
        xor_32_shift(builder, trace.c_prime, trace.b, trace.b_prime, 12);

        // Next we verify a'' = a' + b' + m_{2i + 1} mod 2^32
        let b_prime_0_16 = pack_bits_le(trace.b_prime[..BITS_PER_LIMB].iter().copied());
        let b_prime_16_32 = pack_bits_le(trace.b_prime[BITS_PER_LIMB..].iter().copied());

        add3(
            builder,
            trace.a_output,
            trace.a_prime,
            &[b_prime_0_16, b_prime_16_32],
            trace.m_two_i_plus_one,
        );

        // Next we verify that d'' = (a'' ^ d') << 8 which is equivalently: a'' = d' ^ (d'' << 8)
        // This also range checks d'' and a''.

        xor_32_shift(builder, trace.a_output, trace.d_prime, trace.d_output, 8);

        // Next we verify c'' = c' + d'' mod 2^32
        let d_output_0_16 = pack_bits_le(trace.d_output[..BITS_PER_LIMB].iter().copied());
        let d_output_16_32 = pack_bits_le(trace.d_output[BITS_PER_LIMB..].iter().copied());
        add2(
            builder,
            trace.c_output,
            trace.c_prime,
            &[d_output_0_16, d_output_16_32],
        );

        // Finally we verify that b'' = (c'' ^ b') << 7 which is equivalently: c'' = b' ^ (b'' << 7)
        // This also range checks b'' and c''.
        xor_32_shift(builder, trace.c_output, trace.b_prime, trace.b_output, 7);

        // Assuming all checks pass, a'', b'', c'', d'' are the correct values and have all been range checked.
    }

    /// Given data for a full round, produce the data corresponding to a
    /// single application of the quarter round function on a column.
    const fn full_round_to_column_quarter_round<'a, T: Copy, U>(
        &self,
        input: &'a Blake2sState<T>,
        round_data: &'a FullRound<T>,
        m_vector: &'a [[U; 2]; 16],
        index: usize,
    ) -> QuarterRound<'a, T, U> {
        QuarterRound {
            a: &input.row0[index],
            b: &input.row1[index],
            c: &input.row2[index],
            d: &input.row3[index],

            m_two_i: &m_vector[2 * index],

            a_prime: &round_data.state_prime.row0[index],
            b_prime: &round_data.state_prime.row1[index],
            c_prime: &round_data.state_prime.row2[index],
            d_prime: &round_data.state_prime.row3[index],

            m_two_i_plus_one: &m_vector[2 * index + 1],

            a_output: &round_data.state_middle.row0[index],
            b_output: &round_data.state_middle.row1[index],
            c_output: &round_data.state_middle.row2[index],
            d_output: &round_data.state_middle.row3[index],
        }
    }

    /// Given data for a full round, produce the data corresponding to a
    /// single application of the quarter round function on a diagonal.
    const fn full_round_to_diagonal_quarter_round<'a, T: Copy, U>(
        &self,
        round_data: &'a FullRound<T>,
        m_vector: &'a [[U; 2]; 16],
        index: usize,
    ) -> QuarterRound<'a, T, U> {
        QuarterRound {
            a: &round_data.state_middle.row0[index],
            b: &round_data.state_middle.row1[(index + 1) % 4],
            c: &round_data.state_middle.row2[(index + 2) % 4],
            d: &round_data.state_middle.row3[(index + 3) % 4],

            m_two_i: &m_vector[2 * index + 8],

            a_prime: &round_data.state_middle_prime.row0[index],
            b_prime: &round_data.state_middle_prime.row1[(index + 1) % 4],
            c_prime: &round_data.state_middle_prime.row2[(index + 2) % 4],
            d_prime: &round_data.state_middle_prime.row3[(index + 3) % 4],

            m_two_i_plus_one: &m_vector[2 * index + 9],

            a_output: &round_data.state_output.row0[index],
            b_output: &round_data.state_output.row1[(index + 1) % 4],
            c_output: &round_data.state_output.row2[(index + 2) % 4],
            d_output: &round_data.state_output.row3[(index + 3) % 4],
        }
    }

    /// Verify a full round of the BLAKE2s compression.
    pub fn verify_round<AB: AirBuilder>(
        &self,
        builder: &mut AB,
        input: &Blake2sState<AB::Var>,
        round_data: &FullRound<AB::Var>,
        m_vector: &[[AB::Expr; 2]; 16],
    ) {
        // First we mix the columns.

        // The first column quarter round function involves the states in position: 0, 4, 8, 12
        // Along with the two m_vector elements in the 0 and 1 positions.
        let trace_column_0 =
            self.full_round_to_column_quarter_round(input, round_data, m_vector, 0);
        self.quarter_round_function(builder, &trace_column_0);

        // The next column quarter round function involves the states in position: 1, 5, 9, 13
        // Along with the two m_vector elements in the 2 and 3 positions.
        let trace_column_1 =
            self.full_round_to_column_quarter_round(input, round_data, m_vector, 1);
        self.quarter_round_function(builder, &trace_column_1);

        // The next column quarter round function involves the states in position: 2, 6, 10, 14
        // Along with the two m_vector elements in the 4 and 5 positions.
        let trace_column_2 =
            self.full_round_to_column_quarter_round(input, round_data, m_vector, 2);
        self.quarter_round_function(builder, &trace_column_2);

        // The final column quarter round function involves the states in position: 3, 7, 11, 15
        // Along with the two m_vector elements in the 6 and 7 positions.
        let trace_column_3 =
            self.full_round_to_column_quarter_round(input, round_data, m_vector, 3);
        self.quarter_round_function(builder, &trace_column_3);

        // Second we mix the diagonals.

        // The first diagonal quarter round function involves the states in position: 0, 5, 10, 15
        // Along with the two m_vector elements in the 8 and 9 positions.
        let trace_diagonal_0 = self.full_round_to_diagonal_quarter_round(round_data, m_vector, 0);
        self.quarter_round_function(builder, &trace_diagonal_0);

        // The next diagonal quarter round function involves the states in position: 1, 6, 11, 12
        // Along with the two m_vector elements in the 10 and 11 positions.
        let trace_diagonal_1 = self.full_round_to_diagonal_quarter_round(round_data, m_vector, 1);
        self.quarter_round_function(builder, &trace_diagonal_1);

        // The next diagonal quarter round function involves the states in position: 2, 7, 8, 13
        // Along with the two m_vector elements in the 12 and 13 positions.
        let trace_diagonal_2 = self.full_round_to_diagonal_quarter_round(round_data, m_vector, 2);
        self.quarter_round_function(builder, &trace_diagonal_2);

        // The final diagonal quarter round function involves the states in position: 3, 4, 9, 14
        // Along with the two m_vector elements in the 14 and 15 positions.
        let trace_diagonal_3 = self.full_round_to_diagonal_quarter_round(round_data, m_vector, 3);
        self.quarter_round_function(builder, &trace_diagonal_3);
    }
}


impl<F> BaseAir<F> for Blake2sAir {
    fn width(&self) -> usize {
        NUM_BLAKE2S_COLS
    }

    fn main_next_row_columns(&self) -> Vec<usize> {
        vec![]
    }

    fn max_constraint_degree(&self) -> Option<usize> {
        Some(3)
    }
}

impl<AB: AirBuilder> Air<AB> for Blake2sAir {
    #[inline]
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local: &Blake2sCols<AB::Var> = main.current_slice().borrow();

        let words = [local.counter_low, local.counter_hi, local.final_low, local.final_hi];
        local
            .inputs
            .iter()
            .chain(local.chaining_values[0].iter())
            .chain(local.chaining_values[1].iter())
            .chain(words.iter())
            .for_each(|elem| elem.iter().for_each(|&bit| builder.assert_bool(bit)));

        // row 0: h[0..4] as limbs
        for (bits, word) in local.chaining_values[0].iter().zip(local.initial_row0) {
            builder.assert_eq(pack_bits_le(bits[..BITS_PER_LIMB].iter().copied()), word[0]);
            builder.assert_eq(pack_bits_le(bits[BITS_PER_LIMB..].iter().copied()), word[1]);
        }
        // row 2: IV[0..4]
        for (limbs, iv) in local.initial_row2.iter().zip(IV) {
            builder.assert_eq(limbs[0], AB::Expr::from_u32(iv & 0xffff));
            builder.assert_eq(limbs[1], AB::Expr::from_u32(iv >> 16));
        }
        // row 3: IV[4..8] xor (t0, t1, f0, f1), bit by bit (so these are bits too)
        for (i, (row_bits, word_bits)) in local.initial_row3.iter().zip(words.iter()).enumerate() {
            for (b, (&r, &w)) in row_bits.iter().zip(word_bits.iter()).enumerate() {
                let w: AB::Expr = w.into();
                let expected = if IV[4 + i] >> b & 1 == 1 { AB::Expr::ONE - w } else { w };
                builder.assert_eq(r, expected);
            }
        }

        let m_bits: [[AB::Expr; 2]; 16] = local.inputs.map(|bits| {
            [pack_bits_le(bits[..BITS_PER_LIMB].iter().copied()), pack_bits_le(bits[BITS_PER_LIMB..].iter().copied())]
        });

        let initial_state = Blake2sState {
            row0: local.initial_row0,
            row1: local.chaining_values[1],
            row2: local.initial_row2,
            row3: local.initial_row3,
        };

        for r in 0..ROUNDS {
            let m: [[AB::Expr; 2]; 16] = core::array::from_fn(|i| m_bits[SIGMA[r][i]].clone());
            let input = if r == 0 { &initial_state } else { &local.full_rounds[r - 1].state_output };
            self.verify_round(builder, input, &local.full_rounds[r], &m);
        }
        let last = &local.full_rounds[ROUNDS - 1].state_output;

        // v[8..12] as bits
        for (bits, word) in local.final_row2_bits.iter().zip(last.row2) {
            builder.assert_eq(pack_bits_le(bits[..BITS_PER_LIMB].iter().copied()), word[0]);
            builder.assert_eq(pack_bits_le(bits[BITS_PER_LIMB..].iter().copied()), word[1]);
        }
        // v[0..4] xor v[8..12]: v[0..4] = low_xor xor row2 bits (this also checks row2 bits are bits)
        local.final_low_xor.iter().for_each(|bits| bits.iter().for_each(|&bit| builder.assert_bool(bit)));
        for (low_xor, row0, row2_bits) in izip!(local.final_low_xor, last.row0, local.final_row2_bits) {
            xor_32_shift(builder, &row0, &low_xor, &row2_bits, 0);
        }
        // h'[0..4] = h[0..4] xor (v[0..4] xor v[8..12])
        for (out, h, x) in izip!(local.outputs[0], local.chaining_values[0], local.final_low_xor) {
            for (o, hb, xb) in izip!(out, h, x) {
                builder.assert_eq(o, hb.into().xor(&xb.into()));
            }
        }
        // h'[4..8] = h[4..8] xor v[4..8] xor v[12..16], all bits
        for (out, h, r1, r3) in izip!(local.outputs[1], local.chaining_values[1], last.row1, last.row3) {
            for (o, hb, b1, b3) in izip!(out, h, r1, r3) {
                builder.assert_eq(o, hb.into().xor(&b1.into().xor(&b3.into())));
            }
        }
    }
}
