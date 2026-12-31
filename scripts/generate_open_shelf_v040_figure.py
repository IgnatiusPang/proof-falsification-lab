"""Zero-loop 300 DPI Okabe-Ito diagnostic figure generator for `proof_lab` `v0.4.0`."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Dict, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np


def _draw_panel_a(ax: plt.Axes, micro: Mapping[str, Mapping[str, object]]) -> None:
    rows: Tuple[Tuple[str, str, str], ...] = (
        ("wall1c_micro", "DIVISIBILITY_COUPLED_CORE", "W1C: Positivity+Div\n-> No Cycles"),
        ("wall1c_micro", "HALO_RESIDUAL_3P63PCT", "W1C: L4 Mellin 96.4%\n-> No Cycles"),
        ("wall1c_micro", "APERIODIC_HMIN2_CORE", "W1C: Block-Wu Peel\n-> No Cycles"),
        ("wall2_micro_eff", "DECOUPLED_SCALE_CHUNKS", "W2 Eff: Gevrey Chunks\n-> c' > 0.050"),
        ("wall2_micro_full", "BEYOND_CRAMER_00701", "W2 Full: 0.070 + Pincer\n-> c' > 1.000"),
    )

    def _find_bridge(row: Tuple[str, str, str]) -> Tuple[str, int, int]:
        reg_id, from_st, label = row
        bridges = tuple(micro[reg_id]["near_sat_bridges"])  # type: ignore[arg-type]
        hit = next(filter(lambda b: str(b["from_state"]) == from_st, bridges))
        return (label, int(hit["total_proved_steps"]), len(tuple(hit["handles_discharged_by_bridge"])))

    parsed = tuple(map(_find_bridge, rows))
    labels = tuple(map(lambda r: r[0], parsed))
    steps = np.array(tuple(map(lambda r: r[1], parsed)), dtype=float)
    rem_h = np.array(tuple(map(lambda r: r[2], parsed)), dtype=float)
    ys = np.arange(len(parsed), dtype=float)
    bar_h = 0.36

    ax.barh(ys - bar_h / 2.0, steps, height=bar_h, color="#0072B2", edgecolor="#222222", linewidth=0.6, label="Proved prefix+suffix steps")
    ax.barh(ys + bar_h / 2.0, rem_h, height=bar_h, color="#D55E00", edgecolor="#222222", linewidth=0.6, label="Handles left for bridge")

    def _annot(idx: int) -> None:
        ax.text(steps[idx] + 0.12, ys[idx] - bar_h / 2.0, f"{int(steps[idx])} proved", va="center", ha="left", fontsize=7.6, color="#004C78")
        ax.text(rem_h[idx] + 0.12, ys[idx] + bar_h / 2.0, f"{int(rem_h[idx])} handle(s)", va="center", ha="left", fontsize=7.6, color="#8C3B00")

    tuple(map(_annot, range(len(parsed))))
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.set_ylim(len(parsed) - 0.2 + 0.95, -0.65)
    ax.set_xlim(0.0, 9.4)
    ax.set_xlabel("Step / Constraint Count", fontsize=9.2)
    ax.set_title("(A) 1-Bridge-Away Hybrid Seams (Wall 1C & Wall 2)", fontsize=10.2, fontweight="bold", pad=8)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax.legend(loc="lower center", ncol=2, fontsize=7.4, frameon=True, facecolor="white", framealpha=0.96)


def _draw_panel_b(ax: plt.Axes, cards: Sequence[Mapping[str, object]]) -> None:
    short_map = {
        "eberhard_varju_2021__p5_twin": ("Eberhard-Varju (2021)\non p5_twin", "BLOCKED: almost-all moduli"),
        "breuillard_varju_2019__p5_twin": ("Breuillard-Varju (2019)\non p5_twin", "BLOCKED: prime fields only"),
        "bgk_dibenedetto_2020__p5_twin": ("BGK / Di Benedetto (2020)\non p5_twin", "BLOCKED: prime field + q^delta"),
        "maynard_2019_riesz__wall2_micro_eff": ("Maynard Riesz (2019)\non Wall 2 Eff.", "BLOCKED: carry coupling"),
        "rstation_102_subspace_card__wall2_micro_eff": ("rStation 102 Subspace\non Wall 2 Eff.", "BLOCKED: ineffective axiom"),
        "rstation_102_subspace_card__wall2_micro_prose_0070": ("rStation 102 Subspace\non Wall 2 Prose", "SAT: c' = 0.05289 -> 0.070"),
        "eljaouhari_2026_packing_card__p3_a1": ("El Jaouhari (2026)\non stripped p3_a1", "UNSAT -> SAT (flipped)"),
    }
    ys = np.arange(len(cards), dtype=float)
    labels = tuple(map(lambda c: short_map[str(c["audit_key"])][0], cards))
    notes = tuple(map(lambda c: short_map[str(c["audit_key"])][1], cards))
    passed = tuple(map(lambda c: bool(c["precond_passed"]) and str(c["augmented_status"]) == "SAT", cards))
    widths = np.array(tuple(map(lambda ok: 1.0 if ok else 0.45, passed)), dtype=float)
    colors = tuple(map(lambda ok: "#009E73" if ok else "#CC79A7", passed))

    ax.barh(ys, widths, height=0.58, color=colors, edgecolor="#222222", linewidth=0.6)

    def _annot(idx: int) -> None:
        c_txt = "#006B4E" if passed[idx] else "#7A2E5C"
        ax.text(widths[idx] + 0.06, ys[idx], notes[idx], va="center", ha="left", fontsize=7.6, fontweight="bold", color=c_txt)

    tuple(map(_annot, range(len(cards))))
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_ylim(len(cards) - 0.1 + 1.15, -0.65)
    ax.set_xlim(0.0, 2.85)
    ax.set_xticks([0.0, 0.45, 1.0])
    ax.set_xticklabels(["0", "Blocked", "SAT"], fontsize=8.2)
    ax.set_xlabel("Caveat-Aware Compiler Outcome", fontsize=9.2)
    ax.set_title("(B) External Theorem Card Audit (Wall XII Controls)", fontsize=10.2, fontweight="bold", pad=8)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)
    handles = [
        Patch(facecolor="#009E73", edgecolor="#222222", label="Passes caveats -> SAT"),
        Patch(facecolor="#CC79A7", edgecolor="#222222", label="Auto-blocked (Wall XII)"),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.4, frameon=True, facecolor="white", framealpha=0.96)


def _draw_panel_c(ax: plt.Axes, twin_verdicts: Sequence[Mapping[str, object]]) -> None:
    short_names = {
        "bad_sign_symmetric_residue": "W1C: Sign-Symm. |D|/3^m",
        "bad_unsigned_fourier_proxy": "W1C: Unsigned Fourier",
        "bad_pure_mod2k_hmin2_density": "W1C: Pure mod 2^k hmin2",
        "bad_convex_box_positive_ratio": "W1C: Convex x0 > 1 Box",
        "bad_raw_c_eq_1_cheat": "W1C: Raw c == 1 Cheat",
        "bad_xmin_cutoff_cheat": "W1C: x_0 Cutoff Cheat",
        "bad_abundancy_only": "E470: Abundancy > 2 Only",
        "good_abundant_non_pseudoperfect_cert": "E470: Abund. + Not-PP",
    }
    status_color = {
        "SURVIVED_PROMOTE_CANDIDATE": "#009E73",
        "KILLED_BY_TWIN": "#D55E00",
        "KILLED_GAUGE_CHEAT": "#E69F00",
        "KILLED_CHAMPION_FALSE_POSITIVE": "#56B4E9",
    }
    status_tag = {
        "SURVIVED_PROMOTE_CANDIDATE": "PROMOTED (margin +1.00)",
        "KILLED_BY_TWIN": "KILLED BY TWIN",
        "KILLED_GAUGE_CHEAT": "KILLED: G2 CHEAT",
        "KILLED_CHAMPION_FALSE_POSITIVE": "KILLED: CHAMP FP",
    }
    ys = np.arange(len(twin_verdicts), dtype=float)
    labels = tuple(map(lambda v: short_names[str(v["invariant_id"])], twin_verdicts))
    statuses = tuple(map(lambda v: str(v["status"]), twin_verdicts))
    margins = np.array(tuple(map(lambda v: float(v["min_separation_margin"]), twin_verdicts)), dtype=float)
    bars = np.array(tuple(map(lambda st: 1.0 if st == "SURVIVED_PROMOTE_CANDIDATE" else 0.35, statuses)), dtype=float)
    colors = tuple(map(lambda st: status_color[st], statuses))

    ax.barh(ys, bars, height=0.58, color=colors, edgecolor="#222222", linewidth=0.6)

    def _annot(idx: int) -> None:
        st = statuses[idx]
        lbl = status_tag[st] if st != "KILLED_BY_TWIN" else f"KILLED BY TWIN (m={margins[idx]:+.2f})"
        c_txt = "#006B4E" if st == "SURVIVED_PROMOTE_CANDIDATE" else "#7F2F00"
        ax.text(bars[idx] + 0.05, ys[idx], lbl, va="center", ha="left", fontsize=7.5, fontweight="bold", color=c_txt)

    tuple(map(_annot, range(len(twin_verdicts))))
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set_ylim(len(twin_verdicts) - 0.05 + 1.55, -0.65)
    ax.set_xlim(0.0, 2.85)
    ax.set_xticks([0.0, 0.35, 1.0])
    ax.set_xticklabels(["0", "Killed", "Promoted"], fontsize=8.2)
    ax.set_xlabel("Twin-World CEGIS Screening Outcome", fontsize=9.2)
    ax.set_title("(C) Exact Twin-World Sandbox (W1C 0/6 vs. E470 1/2)", fontsize=10.2, fontweight="bold", pad=8)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)
    handles = [
        Patch(facecolor="#009E73", edgecolor="#222222", label="Promoted"),
        Patch(facecolor="#D55E00", edgecolor="#222222", label="Killed: twin"),
        Patch(facecolor="#56B4E9", edgecolor="#222222", label="Killed: champ FP"),
        Patch(facecolor="#E69F00", edgecolor="#222222", label="Killed: G2 cheat"),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.96)


def generate_figure(json_path: pathlib.Path, out_png: pathlib.Path) -> pathlib.Path:
    """Render the 3-panel 300 DPI `v0.4.0` diagnostic figure."""
    data: Dict[str, object] = json.loads(json_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6), dpi=300, constrained_layout=True)
    _draw_panel_a(axes[0], data["micro_synthesis"])  # type: ignore[arg-type]
    _draw_panel_b(axes[1], data["card_audits"])  # type: ignore[arg-type]
    _draw_panel_c(axes[2], data["twin_verdicts"])  # type: ignore[arg-type]
    fig.suptitle(
        "proof-falsification-lab v0.4.0: Open-Shelf Micro-Morphism Seams, Caveat-Aware Literature Audit, and Twin-World CEGIS",
        fontsize=11.8,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def main(argv: Sequence[str]) -> int:
    """CLI entrypoint taking `<v040_results.json>` and `<output.png>`."""
    if len(argv) != 3:
        print("Usage: generate_open_shelf_v040_figure.py <results.json> <output.png>", file=sys.stderr)
        return 2
    out = generate_figure(pathlib.Path(argv[1]), pathlib.Path(argv[2]))
    print(f"Wrote 300 DPI figure to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

# APAF Bioinformatics | generate_open_shelf_v040_figure.py | Approved | 2027-01-01
