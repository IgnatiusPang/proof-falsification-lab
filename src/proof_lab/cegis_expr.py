"""Immutable typed AST expression nodes and Stage 0 audit for `cegis_evolve`.

Blocks leaked gauge/cheat features (`c`, `x0_den`, `is_integer`, raw cutoffs),
cyclic telescoping coboundaries (`COBOUNDARY_DIFF` per `DE-0028` / `DE-0049`), and
oversized trees prior to exact `Fraction` inner-loop fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import functools
import math
import random
from typing import FrozenSet, Mapping, Tuple

DEFAULT_FORBIDDEN_FEATURES: FrozenSet[str] = frozenset(
    ("c", "x0_den", "x0_num", "is_integer", "C_num", "D", "x0_float")
)
UNARY_OPS: Tuple[str, ...] = ("NEG", "LOG1P", "RECIP1P", "SQRT_POS")
BINARY_OPS: Tuple[str, ...] = ("ADD", "SUB", "MUL", "SAFE_DIV")
SMALL_CONSTS: Tuple[Fraction, ...] = (
    Fraction(1, 2),
    Fraction(1, 1),
    Fraction(3, 2),
    Fraction(2, 1),
)


def _clamp_finite(val: float, cap: float = 1e6) -> float:
    if math.isnan(val) or math.isinf(val):
        return 0.0
    if val > cap:
        return cap
    if val < -cap:
        return -cap
    return val


@dataclass(frozen=True)
class ExprNode:
    """Immutable typed arithmetic expression node for symbolic invariant evolution."""

    op: str
    feat_name: str = ""
    const_val: Fraction = Fraction(0, 1)
    children: Tuple[ExprNode, ...] = ()

    def node_count(self) -> int:
        """Return total number of nodes in the AST."""
        return 1 + sum(map(lambda ch: ch.node_count(), self.children))

    def depth(self) -> int:
        """Return AST depth (leaves have depth 1)."""
        if not self.children:
            return 1
        return 1 + max(map(lambda ch: ch.depth(), self.children))

    def used_features(self) -> FrozenSet[str]:
        """Return set of payload feature names referenced in this AST."""
        own = frozenset((self.feat_name,)) if self.op == "FEAT" else frozenset()
        return functools.reduce(lambda acc, ch: acc | ch.used_features(), self.children, own)

    def has_op(self, target_op: str) -> bool:
        """Return True if any subtree uses `target_op`."""
        return (self.op == target_op) or any(map(lambda ch: ch.has_op(target_op), self.children))

    def to_formula(self) -> str:
        """Render AST into a concise human-readable algebraic formula."""
        if self.op == "FEAT":
            return self.feat_name
        if self.op == "CONST":
            return str(self.const_val)
        if self.op == "NEG":
            return f"(-{self.children[0].to_formula()})"
        if self.op == "LOG1P":
            return f"log1p({self.children[0].to_formula()})"
        if self.op == "RECIP1P":
            return f"1/(1+|{self.children[0].to_formula()}|)"
        if self.op == "SQRT_POS":
            return f"sqrt(max(0,{self.children[0].to_formula()}))"
        if self.op == "ADD":
            return f"({self.children[0].to_formula()} + {self.children[1].to_formula()})"
        if self.op == "SUB":
            return f"({self.children[0].to_formula()} - {self.children[1].to_formula()})"
        if self.op == "MUL":
            return f"({self.children[0].to_formula()} * {self.children[1].to_formula()})"
        if self.op == "SAFE_DIV":
            return f"({self.children[0].to_formula()} / ({self.children[1].to_formula()}))"
        if self.op == "COBOUNDARY_DIFF":
            return f"Delta({self.children[0].to_formula()})"
        return self.op

    def eval_payload(self, payload: Mapping[str, object]) -> float:
        """Evaluate AST safely against one `TwinInstance.payload` mapping."""
        if self.op == "FEAT":
            raw = payload.get(self.feat_name, 0.0)
            return _clamp_finite(float(raw))  # type: ignore[arg-type]
        if self.op == "CONST":
            return _clamp_finite(float(self.const_val))
        if self.op == "NEG":
            return _clamp_finite(-self.children[0].eval_payload(payload))
        if self.op == "LOG1P":
            return _clamp_finite(math.log1p(max(0.0, self.children[0].eval_payload(payload))))
        if self.op == "RECIP1P":
            return _clamp_finite(1.0 / (1.0 + abs(self.children[0].eval_payload(payload))))
        if self.op == "SQRT_POS":
            return _clamp_finite(math.sqrt(max(0.0, self.children[0].eval_payload(payload))))
        if self.op == "ADD":
            return _clamp_finite(self.children[0].eval_payload(payload) + self.children[1].eval_payload(payload))
        if self.op == "SUB":
            return _clamp_finite(self.children[0].eval_payload(payload) - self.children[1].eval_payload(payload))
        if self.op == "MUL":
            return _clamp_finite(self.children[0].eval_payload(payload) * self.children[1].eval_payload(payload))
        if self.op == "SAFE_DIV":
            den = self.children[1].eval_payload(payload)
            return 0.0 if abs(den) < 1e-9 else _clamp_finite(self.children[0].eval_payload(payload) / den)
        return 0.0


@dataclass(frozen=True)
class Stage0AstAudit:
    """Result of Stage 0 syntactic cheat and coboundary quotient audit."""

    admissible: bool
    reason: str


def audit_ast_stage0(
    node: ExprNode,
    forbidden_features: FrozenSet[str] = DEFAULT_FORBIDDEN_FEATURES,
    max_depth: int = 4,
    max_nodes: int = 15,
) -> Stage0AstAudit:
    """Block leaked gauge/cheat features, cyclic coboundaries, and oversized ASTs."""
    bad_feats = tuple(sorted(node.used_features() & forbidden_features))
    if bad_feats:
        return Stage0AstAudit(False, f"forbidden_feature:{','.join(bad_feats)}")
    if node.has_op("COBOUNDARY_DIFF"):
        return Stage0AstAudit(False, "forbidden_coboundary_diff_DE0028_DE0049")
    if node.depth() > max_depth:
        return Stage0AstAudit(False, f"depth_exceeded:{node.depth()}>{max_depth}")
    if node.node_count() > max_nodes:
        return Stage0AstAudit(False, f"nodes_exceeded:{node.node_count()}>{max_nodes}")
    if len(node.used_features()) == 0:
        return Stage0AstAudit(False, "constant_only_ast")
    return Stage0AstAudit(True, "ok")


def random_expr(
    rng: random.Random,
    allowed_features: Tuple[str, ...],
    max_depth: int,
) -> ExprNode:
    """Sample a bounded-depth random typed AST expression."""
    if max_depth <= 1 or rng.random() < 0.45:
        if rng.random() < 0.85:
            return ExprNode(op="FEAT", feat_name=rng.choice(allowed_features))
        return ExprNode(op="CONST", const_val=rng.choice(SMALL_CONSTS))
    if rng.random() < 0.35:
        return ExprNode(op=rng.choice(UNARY_OPS), children=(random_expr(rng, allowed_features, max_depth - 1),))
    left = random_expr(rng, allowed_features, max_depth - 1)
    right = random_expr(rng, allowed_features, max_depth - 1)
    return ExprNode(op=rng.choice(BINARY_OPS), children=(left, right))


def mutate_expr(
    node: ExprNode,
    rng: random.Random,
    allowed_features: Tuple[str, ...],
    max_depth: int,
) -> ExprNode:
    """Apply a single typed subtree, operator, or leaf mutation."""
    r_val = rng.random()
    if r_val < 0.25:
        return random_expr(rng, allowed_features, max(1, min(2, max_depth)))
    if node.op == "FEAT":
        return ExprNode(op="FEAT", feat_name=rng.choice(allowed_features))
    if node.op == "CONST":
        return ExprNode(op="CONST", const_val=rng.choice(SMALL_CONSTS))
    if node.op in UNARY_OPS and len(node.children) == 1:
        new_op = rng.choice(UNARY_OPS) if r_val < 0.55 else node.op
        return ExprNode(op=new_op, children=(mutate_expr(node.children[0], rng, allowed_features, max_depth - 1),))
    if node.op in BINARY_OPS and len(node.children) == 2:
        new_op = rng.choice(BINARY_OPS) if r_val < 0.50 else node.op
        if r_val < 0.75:
            return ExprNode(
                op=new_op,
                children=(mutate_expr(node.children[0], rng, allowed_features, max_depth - 1), node.children[1]),
            )
        return ExprNode(
            op=new_op,
            children=(node.children[0], mutate_expr(node.children[1], rng, allowed_features, max_depth - 1)),
        )
    return random_expr(rng, allowed_features, max_depth)


__all__ = [
    "BINARY_OPS",
    "DEFAULT_FORBIDDEN_FEATURES",
    "ExprNode",
    "SMALL_CONSTS",
    "Stage0AstAudit",
    "UNARY_OPS",
    "audit_ast_stage0",
    "mutate_expr",
    "random_expr",
]

# APAF Bioinformatics | cegis_expr.py | Approved | 2027-01-02
