//! BLAKE2s compression table prover: builds [`Blake2sCompressAir`] instances for the batch STARK prover.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicUsize, Ordering};

use hashbrown::HashMap;
use p3_baby_bear::BabyBear;
use p3_batch_stark::{StarkGenericConfig, Val};
use p3_circuit::ops::{Blake2sCompressTrace, NonPrimitivePreprocessedMap, NpoTypeId};
use p3_circuit::tables::Traces;
use p3_circuit::{CircuitError, PreprocessedColumns};
use p3_field::extension::{BinomialExtensionField, QuinticTrinomialExtensionField};
use p3_field::{Algebra, ExtensionField, Field, PrimeCharacteristicRing, PrimeField64};
use p3_goldilocks::Goldilocks;
use p3_koala_bear::KoalaBear;
use p3_uni_stark::{SymbolicExpression, SymbolicExpressionExt};
use p3_util::log2_strict_usize;

use super::dynamic_air::{
    BatchAir, BatchTableInstance, DynamicAirEntry, TableProver, transmute_traces,
};
use super::{AirVariant, NonPrimitiveTableEntry, TablePacking};
use crate::air::blake2s_air::{BLAKE2S_PREP_OP_WIDTH, Blake2sCompressAir};
use crate::common::{BuiltNpoTable, CircuitTableAir, NpoAirBuilder, NpoPreprocessor, NpoRelation};
use crate::config::StarkField;
use crate::{ConstraintProfile, impl_table_prover_batch_instances_from_base};

impl<SC, const D: usize> BatchAir<SC> for Blake2sCompressAir<Val<SC>, D>
where
    SC: StarkGenericConfig + Send + Sync,
    Val<SC>: StarkField,
    SymbolicExpressionExt<Val<SC>, SC::Challenge>:
        Algebra<SymbolicExpression<Val<SC>>> + Algebra<SC::Challenge>,
{
}

/// The least height at which the table is handed over as its bus columns alone.
static BUS_TRACE_FROM: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Hand tables of at least `min_height` rows to the batch prover as their bus columns alone, the
/// table's last columns, instead of the whole trace (`usize::MAX`, the default: never).
///
/// The bus columns are under a hundredth of the table and determine the rest of it. Only for a
/// `p3-batch-stark` that makes the rest again: the published one needs the whole trace.
pub fn set_blake2s_bus_trace(min_height: usize) {
    BUS_TRACE_FROM.store(min_height, Ordering::SeqCst);
}

/// Table prover for BLAKE2s compressions, one call per row.
#[derive(Clone, Copy, Debug, Default)]
pub struct Blake2sCompressProver<const D: usize>;

impl<const D: usize> Blake2sCompressProver<D> {
    /// The instance for these calls, with an AIR over the given per-call preprocessed values.
    fn instance<SC>(
        packing: &TablePacking,
        t: &Blake2sCompressTrace,
        preprocessed: Vec<Val<SC>>,
    ) -> BatchTableInstance<SC>
    where
        SC: StarkGenericConfig + 'static + Send + Sync,
        Val<SC>: StarkField,
        SymbolicExpressionExt<Val<SC>, SC::Challenge>:
            Algebra<SymbolicExpression<Val<SC>>> + Algebra<SC::Challenge>,
    {
        let op_type = NpoTypeId::blake2s_compress();
        let num_ops = t.operations.len();
        let min_height = packing
            .npo_min_height(&op_type)
            .unwrap_or_else(|| packing.min_trace_height());
        let height = Blake2sCompressAir::<Val<SC>, D>::height_for(num_ops, min_height);
        let air = Blake2sCompressAir::<Val<SC>, D>::new_with_preprocessed(preprocessed, min_height);
        let trace = if height >= BUS_TRACE_FROM.load(Ordering::SeqCst) {
            Blake2sCompressAir::<Val<SC>, D>::bus_trace_to_matrix(&t.operations, height)
        } else {
            Blake2sCompressAir::<Val<SC>, D>::trace_to_matrix(&t.operations, height)
        };
        BatchTableInstance {
            op_type,
            air: DynamicAirEntry::new(Box::new(air)),
            trace,
            public_values: Vec::new(),
            rows: num_ops,
            lanes: 1,
        }
    }

    fn batch_instance_base<SC>(
        &self,
        _config: &SC,
        packing: &TablePacking,
        traces: &Traces<Val<SC>>,
    ) -> Option<BatchTableInstance<SC>>
    where
        SC: StarkGenericConfig + 'static + Send + Sync,
        Val<SC>: StarkField,
        SymbolicExpressionExt<Val<SC>, SC::Challenge>:
            Algebra<SymbolicExpression<Val<SC>>> + Algebra<SC::Challenge>,
    {
        let op_type = NpoTypeId::blake2s_compress();
        let trace = traces.non_primitive_traces.get(&op_type)?;
        if trace.rows() == 0 {
            return None;
        }
        let t = trace.as_any().downcast_ref::<Blake2sCompressTrace>()?;
        let num_ops = t.operations.len();

        // The instance carries the call indices; the committed preprocessed trace, which also
        // carries the output multiplicities, comes from the prepared prover data.
        let mut preprocessed = Val::<SC>::zero_vec(num_ops * BLAKE2S_PREP_OP_WIDTH);
        for (op, row) in t.operations.iter().enumerate() {
            let base = op * BLAKE2S_PREP_OP_WIDTH;
            preprocessed[base] = Val::<SC>::ONE;
            for (j, wid) in row.input_wids.iter().enumerate() {
                preprocessed[base + 1 + j] = wid.base_field_index::<Val<SC>, D>();
            }
            let outputs = base + 1 + row.input_wids.len();
            for (j, wid) in row.output_wids.iter().enumerate() {
                preprocessed[outputs + 2 * j] = wid.base_field_index::<Val<SC>, D>();
            }
        }

        Some(Self::instance::<SC>(packing, t, preprocessed))
    }
}

impl<SC, const D: usize> TableProver<SC> for Blake2sCompressProver<D>
where
    SC: StarkGenericConfig + 'static + Send + Sync,
    Val<SC>: StarkField,
    SymbolicExpressionExt<Val<SC>, SC::Challenge>:
        Algebra<SymbolicExpression<Val<SC>>> + Algebra<SC::Challenge>,
{
    fn op_type(&self) -> NpoTypeId {
        NpoTypeId::blake2s_compress()
    }

    fn lanes(&self) -> usize {
        1
    }

    /// The committed preprocessed values as they are: the call indices need no second pass.
    fn batch_instance_with_committed_preprocessed(
        &self,
        _config: &SC,
        packing: &TablePacking,
        traces: &[(&NpoTypeId, &dyn Any)],
        committed: &[Val<SC>],
        circuit_extension_degree: u32,
    ) -> Option<BatchTableInstance<SC>> {
        if circuit_extension_degree as usize != D {
            return None;
        }
        let op_type = NpoTypeId::blake2s_compress();
        let (_, trace) = traces.iter().find(|(t, _)| **t == op_type)?;
        let t = trace.downcast_ref::<Blake2sCompressTrace>()?;
        if t.operations.is_empty()
            || committed.len() != t.operations.len() * BLAKE2S_PREP_OP_WIDTH
        {
            return None;
        }
        Some(Self::instance::<SC>(packing, t, committed.to_vec()))
    }

    impl_table_prover_batch_instances_from_base!(batch_instance_base);

    fn batch_air_from_table_entry(
        &self,
        _config: &SC,
        _degree: usize,
        _circuit_extension_degree: u32,
        _table_entry: &NonPrimitiveTableEntry<SC>,
    ) -> Result<DynamicAirEntry<SC>, String> {
        Ok(DynamicAirEntry::new(Box::new(Blake2sCompressAir::<
            Val<SC>,
            D,
        >::new_with_preprocessed(
            Vec::new(), 1
        ))))
    }

    fn air_with_committed_preprocessed(
        &self,
        committed_prep: Vec<Val<SC>>,
        min_height: usize,
        _lanes: usize,
        _circuit_extension_degree: u32,
    ) -> Option<DynamicAirEntry<SC>> {
        Some(DynamicAirEntry::new(Box::new(Blake2sCompressAir::<
            Val<SC>,
            D,
        >::new_with_preprocessed(
            committed_prep, min_height
        ))))
    }
}

// ============================================================================
// Preprocessor
// ============================================================================

/// NpoPreprocessor for the BLAKE2s compression table.
///
/// Converts the circuit's extension-field preprocessed values to the base field and sets each
/// output limb's multiplicity: its read count for the limb's creator, `-1` for a duplicate.
#[derive(Clone, Copy, Debug, Default)]
pub struct Blake2sCompressPreprocessor;

macro_rules! blake2s_preprocessor_for {
    ($field:ty, $(($ext:ty, $d:literal)),+ $(,)?) => {
        impl NpoPreprocessor<$field> for Blake2sCompressPreprocessor {
            fn preprocess(
                &self,
                _circuit: &dyn core::any::Any,
                preprocessed: &mut dyn core::any::Any,
            ) -> Result<NonPrimitivePreprocessedMap<$field>, CircuitError> {
                $(
                    if let Some(prep) = preprocessed.downcast_mut::<PreprocessedColumns<$ext, $d>>() {
                        return blake2s_preprocess_impl::<$field, _, $d>(prep);
                    }
                )+
                Ok(HashMap::new())
            }
        }
    };
}

blake2s_preprocessor_for!(
    KoalaBear,
    (BinomialExtensionField<KoalaBear, 8>, 8),
    (BinomialExtensionField<KoalaBear, 4>, 4),
    (QuinticTrinomialExtensionField<KoalaBear>, 5),
    (KoalaBear, 1),
);
blake2s_preprocessor_for!(
    BabyBear,
    (BinomialExtensionField<BabyBear, 4>, 4),
    (BabyBear, 1),
);
blake2s_preprocessor_for!(
    Goldilocks,
    (BinomialExtensionField<Goldilocks, 2>, 2),
    (Goldilocks, 1),
);

fn blake2s_preprocess_impl<F, EF, const D: usize>(
    prep: &PreprocessedColumns<EF, D>,
) -> Result<NonPrimitivePreprocessedMap<F>, CircuitError>
where
    F: StarkField + PrimeField64,
    EF: Field + ExtensionField<F> + 'static,
{
    let op_type = NpoTypeId::blake2s_compress();
    let ef_data = match prep.non_primitive.get(&op_type) {
        Some(data) if !data.is_empty() => data,
        _ => return Ok(HashMap::new()),
    };
    let mut prep_base: Vec<F> = ef_data
        .iter()
        .map(|v| v.as_base().ok_or(CircuitError::InvalidPreprocessedValues))
        .collect::<Result<_, _>>()?;
    if !prep_base.len().is_multiple_of(BLAKE2S_PREP_OP_WIDTH) {
        return Err(CircuitError::InvalidPreprocessedValues);
    }

    let roles = prep
        .npo_output_is_creator
        .get(&op_type)
        .ok_or(CircuitError::InvalidPreprocessedValues)?;
    let output_count = (prep_base.len() / BLAKE2S_PREP_OP_WIDTH)
        .checked_mul(p3_circuit::ops::BLAKE2S_OUTPUT_LIMBS)
        .ok_or(CircuitError::InvalidPreprocessedValues)?;
    if roles.len() != output_count {
        return Err(CircuitError::InvalidPreprocessedValues);
    }
    let mut roles = roles.iter();
    for call in prep_base.as_chunks_mut::<BLAKE2S_PREP_OP_WIDTH>().0 {
        let outputs = &mut call[1 + p3_circuit::ops::BLAKE2S_INPUT_LIMBS..];
        for pair in outputs.as_chunks_mut::<2>().0 {
            let wid = pair[0].as_canonical_u64() as usize / D;
            pair[1] = if *roles
                .next()
                .ok_or(CircuitError::InvalidPreprocessedValues)?
            {
                F::from_u32(prep.ext_reads.get(wid).copied().unwrap_or(0))
            } else {
                F::NEG_ONE
            };
        }
    }

    let mut result = HashMap::new();
    result.insert(op_type, prep_base);
    Ok(result)
}

// ============================================================================
// AIR Builder
// ============================================================================

/// NpoAirBuilder for the BLAKE2s compression table.
#[derive(Clone, Copy, Debug, Default)]
pub struct Blake2sCompressAirBuilder<const D: usize>;

impl<SC, const D: usize> NpoAirBuilder<SC, D> for Blake2sCompressAirBuilder<D>
where
    SC: StarkGenericConfig + 'static + Send + Sync,
    Val<SC>: StarkField,
    SymbolicExpressionExt<Val<SC>, SC::Challenge>:
        Algebra<SymbolicExpression<Val<SC>>> + Algebra<SC::Challenge>,
{
    fn try_build(
        &self,
        op_type: &NpoTypeId,
        prep_base: &[Val<SC>],
        min_height: usize,
        _lanes: usize,
        _constraint_profile: ConstraintProfile,
    ) -> Option<(CircuitTableAir<SC, D>, usize)> {
        if *op_type != NpoTypeId::blake2s_compress() {
            return None;
        }
        let num_ops = prep_base.len() / BLAKE2S_PREP_OP_WIDTH;
        let height = Blake2sCompressAir::<Val<SC>, D>::height_for(num_ops, min_height);
        let air =
            Blake2sCompressAir::<Val<SC>, D>::new_with_preprocessed(prep_base.to_vec(), min_height);
        Some((
            CircuitTableAir::Dynamic(DynamicAirEntry::new(Box::new(air))),
            log2_strict_usize(height),
        ))
    }

    fn try_build_trusted(
        &self,
        op_type: &NpoTypeId,
        prep_base: &[Val<SC>],
        min_height: usize,
        lanes: usize,
        constraint_profile: ConstraintProfile,
    ) -> Option<BuiltNpoTable<SC, D>> {
        let (air, degree) =
            self.try_build(op_type, prep_base, min_height, lanes, constraint_profile)?;
        Some(BuiltNpoTable::new(
            air,
            degree,
            NpoRelation::new(
                op_type.clone(),
                prep_base.len() / BLAKE2S_PREP_OP_WIDTH,
                1,
                AirVariant::Baseline,
                Vec::new(),
            ),
        ))
    }
}
