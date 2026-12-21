"""Worked example 1: screening a recurrence/subshift hypothesis with `proof_lab`.

Demonstrates:
1. Exact transfer-matrix counting and (if SymPy is installed) rational resolvent verification.
2. Exact rational Farkas LP dual certification (zero floating-point trust).
3. `FoilGate` separating a sound parity-invariant hypothesis from a naive sign-blind one.
4. `RapidTriageRunner` catching both a symmetric foil tie and a `foil > target` reversal.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json

from proof_lab import (
    FoilCase,
    FoilGate,
    Hypothesis,
    LeanIdentityEmitter,
    RapidTriageConfig,
    RapidTriageRunner,
    TransferMatrixResolvent,
    TriageHypothesisSpec,
    TriageMetric,
    verify_exact_rat_lp_dual,
)


@dataclass(frozen=True)
class LinearSystemSample:
    """Toy arithmetic recurrence state `x_{n+1} = a * x_n + c`."""

    a: int
    c: int
    x0: int


class SignSensitiveObstruction(Hypothesis[LinearSystemSample]):
    """Forbids states where `a * x0 + c` is strictly negative (fails sign-symmetric foils)."""

    @property
    def name(self) -> str:
        return "strict_positivity_check"

    def forbids(self, item: LinearSystemSample) -> bool:
        return (item.a * item.x0 + item.c) < 0


class UnsignedAbsCheck(Hypothesis[LinearSystemSample]):
    """Naive unsigned hypothesis that collapses `c` to `|c|` and gets killed by `FoilGate`."""

    @property
    def name(self) -> str:
        return "unsigned_abs_check"

    def forbids(self, item: LinearSystemSample) -> bool:
        return (abs(item.a) * item.x0 + abs(item.c)) > 100


def main() -> int:
    # 1. Transfer matrix for binary words with no consecutive zeros ('00'-free)
    tm_res = TransferMatrixResolvent.analyse(((1, 1), (1, 0)), label="no00_subshift", n_terms=8)
    lean_stub = LeanIdentityEmitter.emit_transfer_stub(tm_res)

    # 2. Exact rational Farkas dual check for: max 3x1 + 2x2 s.t. x1 + x2 <= 4, x1 <= 2, x >= 0
    # Optimal dual y = (2, 1) gives certified upper bound 4*2 + 2*1 = 10
    dual_cert = verify_exact_rat_lp_dual(
        c_obj=(3, 2),
        a_ub=((1, 1), (1, 0)),
        b_ub=(4, 2),
        y_ub=(Fraction(2, 1), Fraction(1, 1)),
    )

    # 3. FoilGate screening
    cases = (
        FoilCase("target_positive", "target", LinearSystemSample(3, 1, 5), expected_forbid=False, is_primitive=True),
        FoilCase("foil_negative_shift", "sign_foil", LinearSystemSample(3, -1, -2), expected_forbid=True, is_primitive=True),
        FoilCase("foil_scaled_neg", "scaled_foil", LinearSystemSample(3, -9, -18), expected_forbid=True, is_primitive=False),
    )
    gate = FoilGate(cases)
    foil_reports = tuple(map(lambda r: r.to_dict(), gate.screen_many((SignSensitiveObstruction(), UnsignedAbsCheck()))))

    # 4. 3-stage rapid triage catching a foil reversal at larger scales
    specs = (
        TriageHypothesisSpec(
            hypothesis_id="NT-REV-1",
            category="spectral",
            description="Apparent small-scale gap that reverses once scale >= 10",
            preserves_structure=True,
            target_direction="greater",
            eval_fn=lambda s: TriageMetric(
                scale=s,
                target_val=0.50,
                foil_val=0.30 if s < 10 else 0.65,
                null_val=0.20,
                collapsed_val=0.50,
                detail={"exact_viols": 0},
            ),
        ),
        TriageHypothesisSpec(
            hypothesis_id="NT-SURV-1",
            category="algebraic",
            description="Exact monotone invariant widening across scales",
            preserves_structure=True,
            target_direction="greater",
            eval_fn=lambda s: TriageMetric(
                scale=s,
                target_val=1.0 + 0.1 * s,
                foil_val=0.25,
                null_val=0.50,
                collapsed_val=0.50,
                detail={"exact_viols": 0},
            ),
        ),
    )
    triage = RapidTriageRunner(RapidTriageConfig(scales=(6, 8, 10, 12))).run(specs)

    summary = {
        "transfer_matrix": tm_res.to_dict(),
        "farkas_dual": dual_cert.to_dict(),
        "foil_reports": foil_reports,
        "triage_verdicts": dict(map(lambda r: (r.hypothesis_id, r.verdict.value), triage.scoreboard)),
        "lean_stub_preview": lean_stub.splitlines()[0],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# APAF Bioinformatics | number_theory_demo.py | Approved | 2026-12-21
