//! The BLAKE2s compression function as an AIR, one compression a row: 10 rounds over a chaining value, a 16-word
//! block, the 64-bit byte counter and the two finalization words. Adapted from `p3-blake3-air`: the quarter round is
//! the same; BLAKE2s has 10 rounds, the sigma message schedule, IV xor (counter, finalization) in the last state row,
//! and an 8-word output h xor v_low xor v_high.
#![no_std]

extern crate alloc;

mod air;
mod columns;
mod constants;
mod generation;
mod rounds;

pub use air::*;
pub use columns::*;
pub use constants::{BITS_PER_LIMB, IV, ROUNDS, SIGMA, U32_LIMBS};
pub use generation::*;
pub use rounds::*;
