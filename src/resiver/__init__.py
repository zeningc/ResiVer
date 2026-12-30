"""State consistency verification for tool-using agents."""

__version__ = "0.1.0"

from .audit import ArgumentUsage, audit_arguments
from .backends import DictBackend, SQLiteBackend, StateBackend
from .calibration import AlarmEstimate, VisibilityDeadline, conformal_quantile, estimate_alarms
from .consensus import (
    ConsensusVerdict,
    ConsensusVerifier,
    ReliabilityEstimator,
    delta_signature,
    episode_delta,
    outcome_classes,
    self_witness_score,
)
from .contract import Contract, ContractSet, Rule
from .faults import Fault, FaultInjector
from .observation import Observation
from .residual import Discrepancy, Kind, Residual, compare
from .runtime import Report, SilentFailure, StateGuard
from .schema import StateSchema
from .state import Change, diff_records, diff_states
from .synthesis import SynthesisConfig, learn_contracts, synthesise
from .trace import Trace, TraceLog, TraceRecorder

__all__ = [
    "AlarmEstimate",
    "ArgumentUsage",
    "Change",
    "ConsensusVerdict",
    "ConsensusVerifier",
    "Contract",
    "ContractSet",
    "DictBackend",
    "Discrepancy",
    "Fault",
    "FaultInjector",
    "Kind",
    "Observation",
    "ReliabilityEstimator",
    "Report",
    "Residual",
    "Rule",
    "SQLiteBackend",
    "SilentFailure",
    "StateBackend",
    "StateGuard",
    "StateSchema",
    "SynthesisConfig",
    "Trace",
    "TraceLog",
    "TraceRecorder",
    "VisibilityDeadline",
    "audit_arguments",
    "compare",
    "conformal_quantile",
    "delta_signature",
    "diff_records",
    "diff_states",
    "episode_delta",
    "estimate_alarms",
    "learn_contracts",
    "outcome_classes",
    "self_witness_score",
    "synthesise",
]
