//! A circuit verifier saved as data: its relation and its preprocessed commitment, enough to rebuild the
//! verifier without building or preparing the circuit again. Only built-in tables can be saved, and the
//! rebuilt verifier goes through the same checks as an imported artifact
//! ([`CircuitVerifier::from_independently_trusted_builtin_artifact`]). A pin is a trust anchor: load only one
//! that you made yourself or got from a source you trust.

use alloc::format;
use alloc::string::ToString;
use alloc::vec::Vec;

use p3_batch_stark::{CommonData, StarkGenericConfig, Val};
use p3_circuit::StatementField;
use p3_circuit::StatementSchema;
use p3_field::{Algebra, PrimeField64};
use p3_uni_stark::{SymbolicExpression, SymbolicExpressionExt};
use serde::{Deserialize, Serialize};

use super::{
    AirVariant, BatchStarkProverError, CircuitVerifier, RowCounts, TablePacking, clone_common_data,
    serde_stark_common,
};
use crate::air::AluExtMulKind;
use crate::common::{BuiltinArtifactAir, BuiltinArtifactNpo, TrustedBuiltinArtifactRelation};
use crate::config::StarkField;
use crate::constraint_profile::ConstraintProfile;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum PinAir {
    Recompose,
    RecomposeWithCoefficientLookups,
    KeccakF1600,
    Blake3Compress,
    Blake2sCompress,
}

impl PinAir {
    fn from_op_type(name: &str) -> Option<Self> {
        Some(match name {
            "recompose" => Self::Recompose,
            "recompose/coeff" => Self::RecomposeWithCoefficientLookups,
            "keccak_f1600" => Self::KeccakF1600,
            "blake3_compress" => Self::Blake3Compress,
            "blake2s_compress" => Self::Blake2sCompress,
            _ => return None,
        })
    }

    const fn builtin(self) -> BuiltinArtifactAir {
        match self {
            Self::Recompose => BuiltinArtifactAir::Recompose,
            Self::RecomposeWithCoefficientLookups => BuiltinArtifactAir::RecomposeWithCoefficientLookups,
            Self::KeccakF1600 => BuiltinArtifactAir::KeccakF1600,
            Self::Blake3Compress => BuiltinArtifactAir::Blake3Compress,
            Self::Blake2sCompress => BuiltinArtifactAir::Blake2sCompress,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(bound = "F: Serialize + serde::de::DeserializeOwned")]
enum PinNpo<F> {
    Static {
        air: PinAir,
        rows: usize,
        lanes: usize,
        air_variant: AirVariant,
        public_values: Vec<F>,
    },
    Statement {
        public_width: usize,
    },
}

/// A circuit verifier as data (see the module documentation).
#[derive(Serialize, Deserialize)]
#[serde(bound = "")]
pub struct VerifierPin<SC: StarkGenericConfig> {
    table_packing: TablePacking,
    rows: RowCounts,
    ext_degree: usize,
    w: Option<Val<SC>>,
    quintic_trinomial: bool,
    alu_variant: AirVariant,
    constraint_profile: ConstraintProfile,
    non_primitives: Vec<PinNpo<Val<SC>>>,
    statement_fields: Vec<StatementField>,
    statement_table_instance: Option<usize>,
    trace_degree_bits: Vec<usize>,
    #[serde(with = "serde_stark_common")]
    common: CommonData<SC>,
}

fn mismatch(why: impl ToString) -> BatchStarkProverError {
    BatchStarkProverError::RelationMismatch(why.to_string())
}

impl<SC> CircuitVerifier<SC>
where
    SC: StarkGenericConfig + Send + Sync + 'static,
    Val<SC>: StarkField + PrimeField64,
    SymbolicExpressionExt<Val<SC>, SC::Challenge>:
        Algebra<SymbolicExpression<Val<SC>>> + Algebra<SC::Challenge>,
{
    /// This verifier as data. Fails for a circuit with a table that is not built in, or with an
    /// aggregation statement layout.
    pub fn pin(&self) -> Result<VerifierPin<SC>, BatchStarkProverError> {
        let relation = self.relation();
        if relation.aggregation_statement_layout().is_some() {
            return Err(mismatch("a pin does not hold an aggregation statement layout"));
        }
        let (w, quintic_trinomial) = match relation.reduction() {
            AluExtMulKind::Base => (None, false),
            AluExtMulKind::Binomial { w } => (Some(w), false),
            AluExtMulKind::QuinticTrinomial => (None, true),
        };
        let layout = relation.statement_layout();
        let statement_index = layout
            .table_instance()
            .and_then(|instance| instance.checked_sub(super::NUM_PRIMITIVE_TABLES));
        let non_primitives = relation
            .non_primitives()
            .iter()
            .enumerate()
            .map(|(index, npo)| {
                if statement_index == Some(index) {
                    return Ok(PinNpo::Statement {
                        public_width: layout.schema().base_len(),
                    });
                }
                let air = PinAir::from_op_type(npo.op_type().as_str()).ok_or_else(|| {
                    mismatch(format!("table {} is not built in", npo.op_type().as_str()))
                })?;
                Ok(PinNpo::Static {
                    air,
                    rows: npo.rows(),
                    lanes: npo.lanes(),
                    air_variant: npo.air_variant(),
                    public_values: npo.public_values().to_vec(),
                })
            })
            .collect::<Result<Vec<_>, BatchStarkProverError>>()?;
        Ok(VerifierPin {
            table_packing: relation.table_packing().clone(),
            rows: *relation.rows(),
            ext_degree: relation.ext_degree(),
            w,
            quintic_trinomial,
            alu_variant: relation.alu_variant(),
            constraint_profile: relation.constraint_profile(),
            non_primitives,
            statement_fields: layout.schema().fields().to_vec(),
            statement_table_instance: layout.table_instance(),
            trace_degree_bits: relation.trace_degree_bits().to_vec(),
            common: clone_common_data(self.common_data()),
        })
    }

    /// The verifier a pin holds, under `config` (which must be the configuration it was prepared with).
    pub fn from_pin(config: SC, pin: VerifierPin<SC>) -> Result<Self, BatchStarkProverError> {
        let reduction = AluExtMulKind::resolve(pin.ext_degree, pin.w, pin.quintic_trinomial)
            .ok_or_else(|| mismatch("the pin's extension reduction is incomplete"))?;
        let schema = StatementSchema::try_new(pin.statement_fields).map_err(|e| mismatch(format!("{e:?}")))?;
        let non_primitives = pin
            .non_primitives
            .into_iter()
            .map(|npo| match npo {
                PinNpo::Statement { public_width } => BuiltinArtifactNpo::statement(public_width),
                PinNpo::Static {
                    air,
                    rows,
                    lanes,
                    air_variant,
                    public_values,
                } => BuiltinArtifactNpo::static_values(air.builtin(), rows, lanes, air_variant, public_values),
            })
            .collect();
        let relation = TrustedBuiltinArtifactRelation::try_new(
            pin.table_packing,
            pin.rows,
            pin.ext_degree,
            reduction,
            pin.alu_variant,
            pin.constraint_profile,
            non_primitives,
            schema,
            pin.statement_table_instance,
            None,
            pin.trace_degree_bits,
        )
        .map_err(|e| mismatch(format!("{e:?}")))?;
        Self::from_independently_trusted_builtin_artifact(config, relation, pin.common)
    }
}
