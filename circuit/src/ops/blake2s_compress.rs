//! BLAKE2s compression non-primitive operation over a prime field.
//!
//! One call is one BLAKE2s compression. Its 32-bit words travel through the witness table as
//! little-endian 16-bit limb pairs (`lo`, `hi`):
//!
//! ```text
//!     inputs  (56 limbs): block[0..16] ‖ chaining_value[0..8] ‖ t0 ‖ t1 ‖ f0 ‖ f1
//!     outputs (16 limbs): the next chaining value
//! ```
//!
//! Every limb is a base-field element; a value that is not a base-field integer below `2^16` is
//! an execution error, and the AIR rejects it through its bit decompositions.

use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec::Vec;
use alloc::{format, vec};
use core::any::Any;
use core::fmt::Debug;

use p3_field::{ExtensionField, Field, PrimeField64};

use crate::CircuitError;
use crate::builder::{CircuitBuilderError, NpoCircuitPlugin, NpoLoweringContext};
use crate::ops::blake3_compress::{limbs_to_words, words_to_limbs};
use crate::ops::keccak_perm::{LimbFn, limb_fn};
use crate::ops::{ExecutionContext, NonPrimitiveExecutor, NpoTypeId, Op, PreprocessedWriter};
use crate::tables::{NonPrimitiveTrace, TraceGeneratorFn};
use crate::types::{ExprId, WitnessId};

/// 32-bit words read by one compression: 16 block words, 8 chaining-value words, then the
/// counter's low and high words and the two finalization words.
pub const BLAKE2S_INPUT_WORDS: usize = 28;
/// 32-bit words one compression outputs.
pub const BLAKE2S_OUTPUT_WORDS: usize = 8;
/// Input limbs of one compression.
pub const BLAKE2S_INPUT_LIMBS: usize = 2 * BLAKE2S_INPUT_WORDS;
/// Output limbs of one compression.
pub const BLAKE2S_OUTPUT_LIMBS: usize = 2 * BLAKE2S_OUTPUT_WORDS;

/// BLAKE2s's initialization vector.
pub const BLAKE2S_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

/// The message word each round reads in each position.
const SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

const fn g(v: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, x: u32, y: u32) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(12);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(8);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(7);
}

/// The BLAKE2s compression function: 10 rounds over the chaining value, the block, the counter
/// and the finalization words, returning the next chaining value.
pub fn blake2s_compress(input: &[u32; BLAKE2S_INPUT_WORDS]) -> [u32; BLAKE2S_OUTPUT_WORDS] {
    let m: [u32; 16] = core::array::from_fn(|i| input[i]);
    let h: [u32; 8] = core::array::from_fn(|i| input[16 + i]);
    let mut v: [u32; 16] = core::array::from_fn(|i| {
        if i < 8 {
            h[i]
        } else if i < 12 {
            BLAKE2S_IV[i - 8]
        } else {
            BLAKE2S_IV[i - 8] ^ input[24 + i - 12]
        }
    });
    for s in &SIGMA {
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    core::array::from_fn(|i| h[i] ^ v[i] ^ v[i + 8])
}

// ============================================================================
// Execution State
// ============================================================================

#[derive(Debug, Clone)]
pub(crate) struct Blake2sCompressConfig;

/// One compression captured during execution.
#[derive(Debug, Clone)]
pub struct Blake2sCompressCircuitRow {
    /// Witness IDs of the [`BLAKE2S_INPUT_LIMBS`] input limbs.
    pub input_wids: Vec<WitnessId>,
    /// Witness IDs of the [`BLAKE2S_OUTPUT_LIMBS`] output limbs.
    pub output_wids: Vec<WitnessId>,
    /// The input words.
    pub input: [u32; BLAKE2S_INPUT_WORDS],
}

/// Execution state collecting every BLAKE2s compression.
#[derive(Debug, Default)]
pub struct Blake2sCompressExecutionState {
    pub rows: Vec<Blake2sCompressCircuitRow>,
}

// ============================================================================
// Executor
// ============================================================================

/// Executor for BLAKE2s compressions.
pub struct Blake2sCompressExecutor<F> {
    op_type: NpoTypeId,
    limb_fn: LimbFn<F>,
}

impl<F> Clone for Blake2sCompressExecutor<F> {
    fn clone(&self) -> Self {
        Self {
            op_type: self.op_type.clone(),
            limb_fn: Arc::clone(&self.limb_fn),
        }
    }
}

impl<F> Debug for Blake2sCompressExecutor<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Blake2sCompressExecutor")
            .field("op_type", &self.op_type)
            .finish()
    }
}

fn check_layout(
    op_type: &NpoTypeId,
    inputs: &[Vec<WitnessId>],
    outputs: &[Vec<WitnessId>],
) -> Result<(), CircuitError> {
    if inputs.len() != 1 || inputs[0].len() != BLAKE2S_INPUT_LIMBS {
        return Err(CircuitError::NonPrimitiveOpLayoutMismatch {
            op: op_type.clone(),
            expected: format!("1 input group with {BLAKE2S_INPUT_LIMBS} limbs"),
            got: inputs.first().map_or(0, Vec::len),
        });
    }
    if outputs.len() != 1 || outputs[0].len() != BLAKE2S_OUTPUT_LIMBS {
        return Err(CircuitError::NonPrimitiveOpLayoutMismatch {
            op: op_type.clone(),
            expected: format!("1 output group with {BLAKE2S_OUTPUT_LIMBS} limbs"),
            got: outputs.first().map_or(0, Vec::len),
        });
    }
    Ok(())
}

impl<F: Field + Send + Sync + 'static> NonPrimitiveExecutor<F> for Blake2sCompressExecutor<F> {
    fn execute(
        &self,
        inputs: &[Vec<WitnessId>],
        outputs: &[Vec<WitnessId>],
        ctx: &mut ExecutionContext<'_, F>,
    ) -> Result<(), CircuitError> {
        check_layout(&self.op_type, inputs, outputs)?;

        let mut limbs = [0u16; BLAKE2S_INPUT_LIMBS];
        for (limb, &wid) in limbs.iter_mut().zip(&inputs[0]) {
            let value = ctx.get_witness(wid)?;
            *limb =
                (self.limb_fn)(&value).ok_or_else(|| CircuitError::InvalidNonPrimitiveOpInput {
                    op: self.op_type.clone(),
                    witness_id: wid,
                    expected: "a base-field integer below 2^16",
                    got: value.to_string(),
                })?;
        }
        let input: [u32; BLAKE2S_INPUT_WORDS] = limbs_to_words(&limbs)
            .try_into()
            .expect("56 limbs are 28 words");
        let output = blake2s_compress(&input);
        for (&limb, &wid) in words_to_limbs(&output).iter().zip(&outputs[0]) {
            ctx.set_witness(wid, F::from_u16(limb))?;
        }

        let state = ctx.get_op_state_mut::<Blake2sCompressExecutionState>(&self.op_type);
        state.rows.push(Blake2sCompressCircuitRow {
            input_wids: inputs[0].clone(),
            output_wids: outputs[0].clone(),
            input,
        });
        Ok(())
    }

    fn op_type(&self) -> &NpoTypeId {
        &self.op_type
    }

    /// Per call: `[active, in_idx × 56, (out_idx, out_mult) × 16]`.
    fn preprocess(
        &self,
        inputs: &[Vec<WitnessId>],
        outputs: &[Vec<WitnessId>],
        preprocessed: &mut dyn PreprocessedWriter<F>,
    ) -> Result<(), CircuitError> {
        check_layout(&self.op_type, inputs, outputs)?;
        preprocessed.register_non_primitive_preprocessed_no_read(&self.op_type, &[F::ONE]);
        preprocessed.register_non_primitive_witness_reads(&self.op_type, &inputs[0])?;
        for &wid in &outputs[0] {
            preprocessed.register_non_primitive_output_index(&self.op_type, &[wid]);
            preprocessed.register_non_primitive_preprocessed_no_read(&self.op_type, &[F::ONE]);
        }
        Ok(())
    }

    fn num_exposed_outputs(&self) -> Option<usize> {
        Some(1)
    }

    fn boxed(&self) -> Box<dyn NonPrimitiveExecutor<F>> {
        Box::new(self.clone())
    }
}

// ============================================================================
// Circuit Plugin
// ============================================================================

pub(crate) struct Blake2sCompressCircuitPlugin<F: Field> {
    trace_gen: TraceGeneratorFn<F>,
    limb_fn: LimbFn<F>,
}

impl<F: Field> Debug for Blake2sCompressCircuitPlugin<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Blake2sCompressCircuitPlugin").finish()
    }
}

impl<F: Field> NpoCircuitPlugin<F> for Blake2sCompressCircuitPlugin<F> {
    fn type_id(&self) -> NpoTypeId {
        NpoTypeId::blake2s_compress()
    }

    fn lower(
        &self,
        data: &crate::builder::NonPrimitiveOperationData<F>,
        output_exprs: &[(u32, ExprId)],
        ctx: &mut NpoLoweringContext<'_, F>,
    ) -> Result<Op<F>, CircuitBuilderError> {
        if data.params.is_some() {
            return Err(CircuitBuilderError::InvalidNonPrimitiveOpConfiguration {
                op: data.op_type.clone(),
            });
        }
        if data.input_exprs.len() != BLAKE2S_INPUT_LIMBS
            || data.input_exprs.iter().any(|slot| slot.len() != 1)
        {
            return Err(CircuitBuilderError::NonPrimitiveOpArity {
                op: "Blake2sCompress",
                expected: format!("{BLAKE2S_INPUT_LIMBS} single-limb input slots"),
                got: data.input_exprs.len(),
            });
        }
        if output_exprs.len() != BLAKE2S_OUTPUT_LIMBS {
            return Err(CircuitBuilderError::NonPrimitiveOpArity {
                op: "Blake2sCompress",
                expected: format!("{BLAKE2S_OUTPUT_LIMBS} output limbs"),
                got: output_exprs.len(),
            });
        }

        for (_, expr) in output_exprs {
            ctx.ensure_witness_id(*expr);
        }
        let input_wids = data
            .input_exprs
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                ctx.resolve_witness_id(slot[0], || format!("Blake2sCompress input limb {i}"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut ordered: Vec<(u32, ExprId)> = output_exprs.to_vec();
        ordered.sort_unstable_by_key(|&(index, _)| index);
        if ordered
            .iter()
            .enumerate()
            .any(|(position, &(index, _))| index as usize != position)
        {
            return Err(CircuitBuilderError::MalformedNonPrimitiveOutputs {
                op_id: data.op_id,
                details: "BLAKE2s output limbs must be indexed 0..16 without gaps".into(),
            });
        }
        let output_wids = ordered
            .iter()
            .map(|&(index, expr)| {
                ctx.resolve_witness_id(expr, || format!("Blake2sCompress output limb {index}"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Op::NonPrimitiveOpWithExecutor {
            inputs: vec![input_wids],
            outputs: vec![output_wids],
            executor: Box::new(Blake2sCompressExecutor {
                op_type: NpoTypeId::blake2s_compress(),
                limb_fn: Arc::clone(&self.limb_fn),
            }),
            op_id: data.op_id,
        })
    }

    fn trace_generator(&self) -> TraceGeneratorFn<F> {
        self.trace_gen
    }

    fn config(&self) -> crate::ops::NpoConfig {
        crate::ops::NpoConfig::new(Blake2sCompressConfig)
    }
}

// SAFETY: as for the Keccak-f plugin: a bare `fn` pointer and an `Arc<dyn Fn + Send + Sync>`,
// with no `F` value stored.
unsafe impl<F: Field> Send for Blake2sCompressCircuitPlugin<F> {}
unsafe impl<F: Field> Sync for Blake2sCompressCircuitPlugin<F> {}

// ============================================================================
// Builder API
// ============================================================================

impl<F> crate::CircuitBuilder<F>
where
    F: Field + Eq + core::hash::Hash,
{
    /// Enables BLAKE2s compressions in a circuit over `F ⊇ BF`.
    ///
    /// # Panics
    ///
    /// If `BF` has at most `2^16` elements: a limb must be a distinct base-field integer.
    pub fn enable_blake2s_compress<BF>(&mut self)
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        assert!(
            BF::ORDER_U64 > 1 << 16,
            "BLAKE2s limbs need a base field with more than 2^16 elements"
        );
        self.register_npo(Blake2sCompressCircuitPlugin {
            trace_gen: generate_blake2s_compress_trace::<F>,
            limb_fn: limb_fn::<BF, F>(),
        });
    }

    /// One BLAKE2s compression of [`BLAKE2S_INPUT_LIMBS`] input limbs (block, chaining value,
    /// counter words, block length and flags, each word as a little-endian limb pair);
    /// returns the [`BLAKE2S_OUTPUT_LIMBS`] output limbs.
    ///
    /// # Errors
    ///
    /// - [`CircuitBuilderError::OpNotAllowed`] unless [`Self::enable_blake2s_compress`] ran
    ///   first.
    /// - [`CircuitBuilderError::NonPrimitiveOpArity`] for an input of the wrong width.
    pub fn add_blake2s_compress(
        &mut self,
        input: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError> {
        let op_type = NpoTypeId::blake2s_compress();
        self.ensure_op_enabled(&op_type)?;
        if input.len() != BLAKE2S_INPUT_LIMBS {
            return Err(CircuitBuilderError::NonPrimitiveOpArity {
                op: "Blake2sCompress",
                expected: format!("{BLAKE2S_INPUT_LIMBS} input limbs"),
                got: input.len(),
            });
        }
        let (_, _, outputs) = self.push_non_primitive_op_with_outputs(
            op_type,
            input.iter().map(|&limb| vec![limb]).collect(),
            vec![Some("blake2s_compress_out"); BLAKE2S_OUTPUT_LIMBS],
            None,
            "blake2s_compress",
        );
        Ok(outputs
            .into_iter()
            .map(|out| out.expect("every BLAKE2s output limb is requested"))
            .collect())
    }
}

/// Bytes BLAKE2s compresses per call.
pub const BLAKE2S_BLOCK_BYTES: usize = 64;

impl<F> crate::CircuitBuilder<F>
where
    F: Field + Eq + core::hash::Hash,
{
    fn blake2s_constant_words(&mut self, words: &[u32]) -> Vec<ExprId> {
        words_to_limbs(words)
            .into_iter()
            .map(|limb| self.define_const(F::from_u16(limb)))
            .collect()
    }

    /// BLAKE2s-256 (no key) of a message given as `message_bytes.div_ceil(2)` little-endian
    /// 16-bit limbs, with a zero high byte in the last limb when the byte length is odd; returns
    /// the digest as 16 limbs.
    ///
    /// The chaining value starts as the IV with the parameter block (digest length 32, fanout and
    /// depth 1) in its first word. Each 64-byte block, the last zero-padded, is compressed with
    /// the byte count so far, the last with the message length and `f0 = 0xffffffff`. The empty
    /// message is one empty block.
    pub(crate) fn blake2s_packed_bytes(
        &mut self,
        message: &[ExprId],
        message_bytes: usize,
    ) -> Result<Vec<ExprId>, CircuitBuilderError> {
        const BLOCK_LIMBS: usize = BLAKE2S_BLOCK_BYTES / 2;
        let blocks: Vec<&[ExprId]> = if message.is_empty() {
            vec![&[]]
        } else {
            message.chunks(BLOCK_LIMBS).collect()
        };
        let mut h_words = BLAKE2S_IV;
        h_words[0] ^= 0x0101_0020;
        let mut h = self.blake2s_constant_words(&h_words);
        let zero = self.define_const(F::ZERO);
        for (i, block) in blocks.iter().enumerate() {
            let last = i + 1 == blocks.len();
            let t = if last {
                message_bytes
            } else {
                (i + 1) * BLAKE2S_BLOCK_BYTES
            } as u64;
            let mut input = block.to_vec();
            input.resize(BLOCK_LIMBS, zero);
            input.extend_from_slice(&h);
            let tail = [
                t as u32,
                (t >> 32) as u32,
                if last { u32::MAX } else { 0 },
                0,
            ];
            input.extend(self.blake2s_constant_words(&tail));
            h = self.add_blake2s_compress(&input)?;
        }
        Ok(h)
    }

    /// BLAKE2s-256 of a message given as little-endian 16-bit limbs (an even number of bytes);
    /// returns the digest as 16 limbs.
    ///
    /// # Errors
    ///
    /// As [`Self::add_blake2s_compress`].
    pub fn blake2s_limbs<BF>(
        &mut self,
        message: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        self.blake2s_packed_bytes(message, 2 * message.len())
    }

    /// `CompressionFunctionFromHasher<Blake2s256, 2, 32>`: BLAKE2s of the 64-byte concatenation
    /// of two 16-limb digests, one compression.
    ///
    /// # Errors
    ///
    /// [`CircuitBuilderError::NonPrimitiveOpArity`] for a digest of the wrong width, or as
    /// [`Self::blake2s_limbs`].
    pub fn blake2s_compress_digests<BF>(
        &mut self,
        left: &[ExprId],
        right: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        for digest in [left, right] {
            if digest.len() != 16 {
                return Err(CircuitBuilderError::NonPrimitiveOpArity {
                    op: "Blake2sCompress",
                    expected: "16 limbs per digest".into(),
                    got: digest.len(),
                });
            }
        }
        let mut message = left.to_vec();
        message.extend_from_slice(right);
        self.blake2s_limbs::<BF>(&message)
    }

    /// `SerializingHasher<Blake2s256>` of base-field elements, the leaf hash of a BLAKE2s Merkle
    /// tree.
    ///
    /// # Errors
    ///
    /// As [`Self::serialize_field_elements_to_limbs`] and [`Self::blake2s_limbs`].
    pub fn blake2s_field_elements<BF>(
        &mut self,
        elements: &[ExprId],
    ) -> Result<Vec<ExprId>, CircuitBuilderError>
    where
        BF: PrimeField64,
        F: ExtensionField<BF>,
    {
        let limbs = self.serialize_field_elements_to_limbs::<BF>(elements)?;
        self.blake2s_limbs::<BF>(&limbs)
    }
}

// ============================================================================
// Trace
// ============================================================================

/// Every BLAKE2s compression a circuit run made, in execution order.
#[derive(Debug, Clone)]
pub struct Blake2sCompressTrace {
    pub operations: Vec<Blake2sCompressCircuitRow>,
}

impl<CF> NonPrimitiveTrace<CF> for Blake2sCompressTrace {
    fn op_type(&self) -> NpoTypeId {
        NpoTypeId::blake2s_compress()
    }

    fn rows(&self) -> usize {
        self.operations.len()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn boxed_clone(&self) -> Box<dyn NonPrimitiveTrace<CF>> {
        Box::new(self.clone())
    }
}

/// Collects the BLAKE2s compressions of a run into a [`Blake2sCompressTrace`].
pub fn generate_blake2s_compress_trace<F>(
    op_states: &crate::ops::OpStateMap,
) -> Result<Option<Box<dyn NonPrimitiveTrace<F>>>, CircuitError> {
    let Some(state) = op_states
        .get(&NpoTypeId::blake2s_compress())
        .and_then(|s| s.downcast_ref::<Blake2sCompressExecutionState>())
    else {
        return Ok(None);
    };
    if state.rows.is_empty() {
        return Ok(None);
    }
    Ok(Some(Box::new(Blake2sCompressTrace {
        operations: state.rows.clone(),
    })))
}
