"""Zero-loop 300 DPI Okabe-Ito diagnostic figure generator for `handle_synth`."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Dict, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _draw_panel_a(ax: plt.Axes, curve: Mapping[str, object]) -> None:
    steps = tuple(curve["steps"])  # type: ignore[arg-type]
    xs = np.array(tuple(map(lambda s: int(s["step_index"]), steps)), dtype=float)
    surv = np.array(tuple(map(lambda s: int(s["surviving_after"]), steps)), dtype=float)
    bits_raw = np.array(tuple(map(lambda s: float(s["bits_gained"]), steps)), dtype=float)
    cum_bits = np.cumsum(bits_raw)

    ax.axvspan(8.5, float(len(steps)) + 2.0, color="#ECECEC", alpha=0.85, zorder=0)
    ax.step(xs, surv, where="post", color="#0072B2", linewidth=2.2, label="Surviving architectures |S_t|", zorder=3)
    ax.axhline(2.0, color="#009E73", linestyle="--", linewidth=1.3, label="Final SAT corridor (2 / 25)", zorder=2)

    milestones = tuple(curve["informative_milestones"])  # type: ignore[arg-type]
    m_x = np.array(tuple(map(lambda m: int(m["step_index"]), milestones)), dtype=float)
    m_y = np.array(tuple(map(lambda m: int(m["surviving_after"]), milestones)), dtype=float)
    ax.scatter(m_x, m_y, color="#0072B2", edgecolor="white", s=46, zorder=5)

    ax2 = ax.twinx()
    ax2.step(xs, cum_bits, where="post", color="#D55E00", linewidth=2.0, linestyle="-.", label="Cumulative bits gained", zorder=4)
    ax2.set_ylabel("Cumulative Constraint Gain (bits)", color="#D55E00", fontsize=9.5, fontweight="bold")
    ax2.tick_params(axis="y", colors="#D55E00", labelsize=8.5)
    ax2.set_ylim(-0.15, 4.35)

    ax.set_title("(A) Pre-Wave-50 Wall 3 Information Curve (165 Families)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Chronological Wall 3 Family Index (DE-0386 to DE-0623)", fontsize=9.5)
    ax.set_ylabel("Surviving Generic Pipelines |S_t|", color="#0072B2", fontsize=9.5, fontweight="bold")
    ax.tick_params(axis="y", colors="#0072B2", labelsize=8.5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlim(0.0, 168.0)
    ax.set_ylim(0.0, 27.5)
    ax.grid(True, linestyle=":", alpha=0.45)

    ax.annotate(
        "All 5 handles active by\nFamily #8 (DE-0412)\n3.64 bits total",
        xy=(8.0, 2.0),
        xytext=(34.0, 11.2),
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#0072B2", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.2},
    )
    ax.text(
        98.0,
        17.8,
        "Zero-Bit Redundancy Zone\n160 / 165 families (97.0%)\n0.000 bits new pruning",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#444444",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FAFAFA", "edgecolor": "#BBBBBB"},
    )

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)


def _draw_panel_b(
    ax: plt.Axes,
    ablation: Sequence[Mapping[str, object]],
    primary_counts: Mapping[str, int],
) -> None:
    short_labels = {
        "H1_ABSTRACT_MARTINGALE_L2_BMO": "H1: SB #677\nL2 / BMO",
        "H2_POLE_GLOBAL_LINF_HIJACK": "H2: Kakutani\nHot Poles",
        "H3_SINGLE_WORD_TRUNC_K_COVERING": "H3: Single-Word\n& Trunc-K",
        "H4_FOURIER_L1_RAYLEIGH_AMENABLE": "H4: Fourier l1\n& Amenable",
        "H5_FIXED_HORIZON_BELLMAN_MARKOV": "H5: Fixed-Depth\nBellman",
    }
    ids = tuple(map(lambda r: str(r["handle_id"]), ablation))
    labels = tuple(map(lambda hid: short_labels.get(hid, hid), ids))
    bits_type = np.array(tuple(map(lambda r: float(r["marginal_bits_type"]), ablation)), dtype=float)
    bits_full = np.array(tuple(map(lambda r: float(r["marginal_bits_full"]), ablation)), dtype=float)
    ys = np.arange(len(ids), dtype=float)
    bar_h = 0.36

    ax.barh(ys - bar_h / 2.0, bits_type, height=bar_h, color="#56B4E9", edgecolor="#222222", linewidth=0.6, label="Handle-only pruning (bits)")
    ax.barh(ys + bar_h / 2.0, bits_full, height=bar_h, color="#E69F00", edgecolor="#222222", linewidth=0.6, label="Beyond scaling algebra (bits)")

    def _annotate_row(idx: int) -> None:
        hid = ids[idx]
        n_fam = int(primary_counts.get(hid, 0))
        bt = bits_type[idx]
        bf = bits_full[idx]
        ax.text(bt + 0.05, ys[idx] - bar_h / 2.0, f"{bt:.3f} b (n={n_fam})", va="center", ha="left", fontsize=7.6, color="#111111")
        if bf > 0.0:
            ax.text(bf + 0.05, ys[idx] + bar_h / 2.0, f"{bf:.3f} b (foil-only)", va="center", ha="left", fontsize=7.5, color="#8C510A", fontweight="bold")
        else:
            ax.text(0.05, ys[idx] + bar_h / 2.0, "0.000 b (caught by rate)", va="center", ha="left", fontsize=7.2, color="#666666")

    tuple(map(_annotate_row, range(len(ids))))
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 2.85)
    ax.set_xlabel("Drop-One-Handle Marginal Information Gain (bits)", fontsize=9.5)
    ax.set_title("(B) Drop-One-Handle Ablation on Wall 3 (p = 3, alpha = 1)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)


def _draw_panel_c(ax: plt.Axes, benchmarks: Mapping[str, Mapping[str, object]]) -> None:
    order: Tuple[Tuple[str, str, str], ...] = (
        ("p3_a1", "Wall 3: p=3, a=1", "SAT (2): EJ + c10"),
        ("p3_subcrit", "Wall 3 F2-A: p=3, a=0.8", "UNSAT -> L2 or Shell"),
        ("p5_twin", "Wall 3 F2-B: p=5, s*(5)", "UNSAT -> Off-central Shell"),
        ("wall2_beyond_cramer_ineff", "Wall 2: >0.050 (prose)", "SAT (1): Subspace/U3"),
        ("wall2_beyond_cramer_eff", "Wall 2: >0.050 (0-ax)", "UNSAT -> Eff. Pow-3 Excis."),
        ("wall2_beyond_lundberg_one", "Wall 2: c' > 1 (full)", "UNSAT -> +1 Beyond theta*=1"),
        ("wall1c_positive_cycles", "Wall 1C: Pos. Cycles", "UNSAT -> +1 Carry-Positivity"),
        ("erdos470_odd_weird", "Erdos #470: Odd Weird", "SAT (1): Liddy-Riedl w>=6"),
        ("erdos470_prim_weird", "Erdos #470: Prim. Weird", "SAT (1): Melfi 2^k p q"),
    )
    ys = np.arange(len(order), dtype=float)
    totals = np.array(tuple(map(lambda row: int(benchmarks[row[0]]["total_type_valid_proved"]), order)), dtype=float)
    sats = np.array(tuple(map(lambda row: int(benchmarks[row[0]]["sat_count"]), order)), dtype=float)
    statuses = tuple(map(lambda row: str(benchmarks[row[0]]["status"]), order))
    colors = tuple(map(lambda st: "#009E73" if st == "SAT" else "#CC79A7", statuses))

    ax.barh(ys, totals, height=0.62, color="#E0E0E0", edgecolor="#888888", linewidth=0.5, label="Total proved paths tested")
    ax.barh(ys, np.maximum(sats, 0.35), height=0.62, color=colors, edgecolor="#222222", linewidth=0.6)

    def _label_row(idx: int) -> None:
        _, _, summary = order[idx]
        t_val = int(totals[idx])
        c_txt = "#006B4E" if statuses[idx] == "SAT" else "#8E3B6B"
        ax.text(t_val + 0.6, ys[idx], summary, va="center", ha="left", fontsize=7.8, fontweight="bold", color=c_txt)

    tuple(map(_label_row, range(len(order))))
    ax.set_yticks(ys)
    ax.set_yticklabels(tuple(map(lambda r: r[1], order)), fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 48.0)
    ax.set_xlabel("Proved Type-Valid Candidate Pipelines Tested", fontsize=9.5)
    ax.set_title("(C) Generalisation Matrix (9 Regimes, 4 Domains)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#009E73", edgecolor="#222222", label="SAT (recovered known proof)"),
        Patch(facecolor="#CC79A7", edgecolor="#222222", label="UNSAT (open -> MUS + gap spec)"),
        Patch(facecolor="#E0E0E0", edgecolor="#888888", label="Rejected proved pipelines"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)


def generate_figure(json_path: pathlib.Path, out_png: pathlib.Path) -> pathlib.Path:
    """Render the 3-panel 300 DPI diagnostic PNG from benchmark JSON receipt."""
    data: Dict[str, object] = json.loads(json_path.read_text(encoding="utf-8"))
    benchmarks: Mapping[str, Mapping[str, object]] = data["benchmarks"]  # type: ignore[assignment]
    curve: Mapping[str, object] = data["chronological_primary"]  # type: ignore[assignment]
    split: Mapping[str, object] = data["corpus_split"]  # type: ignore[assignment]
    p3_ablation: Sequence[Mapping[str, object]] = benchmarks["p3_a1"]["ablation"]  # type: ignore[assignment]
    primary_counts: Mapping[str, int] = split["primary_handle_counts_pre"]  # type: ignore[assignment]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300, constrained_layout=True)
    _draw_panel_a(axes[0], curve)
    _draw_panel_b(axes[1], p3_ablation, primary_counts)
    _draw_panel_c(axes[2], benchmarks)
    fig.suptitle(
        "Inverse-Obstruction Proof-Architecture Synthesis: Wall 3 Back-Test, Ablation, and Cross-Domain Generalisation",
        fontsize=12.0,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return out_png


def main(argv: Sequence[str]) -> int:
    """CLI entrypoint taking `<benchmark_json>` and `<output_png>`."""
    if len(argv) != 3:
        print("Usage: generate_handle_model_figure.py <benchmark.json> <output.png>", file=sys.stderr)
        return 2
    out = generate_figure(pathlib.Path(argv[1]), pathlib.Path(argv[2]))
    print(f"Wrote 300 DPI figure to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

# APAF Bioinformatics | generate_handle_model_figure.py | Approved | 2027-01-01
