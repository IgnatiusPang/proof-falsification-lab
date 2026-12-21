"""Public API for `proof_lab` (proof-falsification-lab)."""

from __future__ import annotations

from .core import (
    BaseDomainAnalyzer,
    BaseProbe,
    BaseSymbolicEngine,
    ExperimentRecord,
    ExperimentRegistry,
    ProbeResult,
    Verdict,
    mean_float,
    sample_seeded,
)
from .dead_end_ledger import (
    DEFAULT_FAMILY_RULES,
    DeadEndEntry,
    DeadEndLedger,
    init_empty_catalogue,
)
from .exact_algebra import (
    ExactRatDualCertificate,
    HAS_SCIPY,
    HAS_SYMPY,
    LeanIdentityEmitter,
    TransferMatrixResolvent,
    TransferMatrixResult,
    exact_det,
    log2_rational_bounds,
    rref_rank,
    solve_and_certify_lp,
    verify_exact_rat_lp_dual,
)
from .foil_gate import (
    FoilCase,
    FoilCaseResult,
    FoilGate,
    FoilReport,
    Hypothesis,
)
from .lean_auditor import (
    DEFAULT_ALLOWED_AXIOMS,
    LeanAuditConfig,
    LeanAuditReport,
    LeanKernelAuditor,
    parse_axiom_log,
)
from .manuscript_auditor import (
    DEFAULT_US_SPELLING_PATTERNS,
    ManuscriptAuditConfig,
    ManuscriptAuditReport,
    ManuscriptAuditor,
    audit_python_ast,
    png_dpi,
)
from .paper_gate import (
    DEFAULT_PAPER_GATES,
    GateAnswer,
    PaperGateAuditor,
    PaperGateQuestion,
    PaperGateReport,
    PaperGateSubmission,
)
from .rapid_triage import (
    RapidTriageConfig,
    RapidTriageReport,
    RapidTriageRunner,
    TriageHypothesisSpec,
    TriageMetric,
    TriageScoreRow,
    TriageVerdict,
)
from .zenodo_release import (
    GitArchivePackager,
    VersionBumper,
    ZenodoConfig,
    ZenodoPublisher,
)

__version__ = "0.1.0"

__all__ = [
    "BaseDomainAnalyzer",
    "BaseProbe",
    "BaseSymbolicEngine",
    "DEFAULT_ALLOWED_AXIOMS",
    "DEFAULT_FAMILY_RULES",
    "DEFAULT_PAPER_GATES",
    "DEFAULT_US_SPELLING_PATTERNS",
    "DeadEndEntry",
    "DeadEndLedger",
    "ExactRatDualCertificate",
    "ExperimentRecord",
    "ExperimentRegistry",
    "FoilCase",
    "FoilCaseResult",
    "FoilGate",
    "FoilReport",
    "GateAnswer",
    "GitArchivePackager",
    "HAS_SCIPY",
    "HAS_SYMPY",
    "Hypothesis",
    "LeanAuditConfig",
    "LeanAuditReport",
    "LeanIdentityEmitter",
    "LeanKernelAuditor",
    "ManuscriptAuditConfig",
    "ManuscriptAuditReport",
    "ManuscriptAuditor",
    "PaperGateAuditor",
    "PaperGateQuestion",
    "PaperGateReport",
    "PaperGateSubmission",
    "ProbeResult",
    "RapidTriageConfig",
    "RapidTriageReport",
    "RapidTriageRunner",
    "TransferMatrixResolvent",
    "TransferMatrixResult",
    "TriageHypothesisSpec",
    "TriageMetric",
    "TriageScoreRow",
    "TriageVerdict",
    "Verdict",
    "VersionBumper",
    "ZenodoConfig",
    "ZenodoPublisher",
    "__version__",
    "audit_python_ast",
    "exact_det",
    "init_empty_catalogue",
    "log2_rational_bounds",
    "mean_float",
    "parse_axiom_log",
    "png_dpi",
    "rref_rank",
    "sample_seeded",
    "solve_and_certify_lp",
    "verify_exact_rat_lp_dual",
]

# APAF Bioinformatics | __init__.py | Approved | 2026-12-21
