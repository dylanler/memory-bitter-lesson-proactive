"""Statistical aggregation, oscillating ablations, and publication-grade figures."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .benchmark import generate_dataset
from .evaluator import compute_proactive_metrics, mcnemar_pvalue, summarize_arch_results
from .oscillating_index import OscillatingMemoryIndex, OscillatingParams

MODELS = [
    ("qwen2.5-0.5b", "Qwen2.5-0.5B", 0.5),
    ("qwen2.5-1.5b", "Qwen2.5-1.5B", 1.5),
    ("qwen2.5-3b", "Qwen2.5-3B", 3.0),
    ("qwen2.5-7b", "Qwen2.5-7B", 7.0),
]

ARCHS = [
    ("sql_fts5", "Raw SQL + FTS5 (Bitter Lesson)"),
    ("dreaming", "Dreaming (Summary Compression)"),
    ("dense_rag", "Dense Vector RAG"),
    ("hybrid_oscillating", "Hybrid SQL + Oscillating Value"),
]

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "sql_fts5": "#0072B2",           # Blue
    "dreaming": "#D55E00",           # Vermilion
    "dense_rag": "#E69F00",          # Orange/Amber
    "hybrid_oscillating": "#009E73", # Bluish Green
}
MARKERS = {
    "sql_fts5": "o",
    "dreaming": "s",
    "dense_rag": "^",
    "hybrid_oscillating": "D",
}
LINESTYLES = {
    "sql_fts5": "-",
    "dreaming": "--",
    "dense_rag": "-.",
    "hybrid_oscillating": (0, (4, 1.5)),
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def run_oscillating_ablations(n_streams: int = 200) -> Dict[str, Any]:
    """Run component ablations and 2D parameter sweep on the 200-stream benchmark."""
    streams = generate_dataset(n_streams)

    def _eval_params(params: OscillatingParams) -> Dict[str, Any]:
        ticks = []
        for s in streams:
            idx = OscillatingMemoryIndex(s, params)
            for tk in s.proactive_ticks:
                surfaced = idx.step_and_surface(tk.tick_hour)
                fired = False
                pred_cid = None
                for item, _ in surfaced:
                    if (not params.sql_verify_resolved) or (not idx.is_resolved_in_log(item.commitment_id)):
                        fired = True
                        pred_cid = item.commitment_id
                        break
                ticks.append({
                    "stream_id": s.stream_id,
                    "tick_type": tk.tick_type,
                    "should_alert": tk.should_alert,
                    "target_commitment_id": tk.target_commitment_id,
                    "fired_alert": fired,
                    "pred_commitment_id": pred_cid,
                })
        return compute_proactive_metrics(ticks)

    component_configs = [
        ("Full (Osc + Hysteresis + SQL)", OscillatingParams(0.0015, 0.90, 1.56, 1.15, True, True)),
        ("No Hysteresis (Osc + SQL)", OscillatingParams(0.0015, 0.90, 1.56, 1.15, False, True)),
        ("No SQL Verify (Osc + Hyst)", OscillatingParams(0.0015, 0.90, 1.56, 1.15, True, False)),
        ("Pure Decay (a=0, Hyst + SQL)", OscillatingParams(0.0015, 0.00, 0.65, 0.45, True, True)),
    ]
    components = []
    for name, p in component_configs:
        m = _eval_params(p)
        components.append({
            "name": name,
            "f1": round(m["f1"], 4),
            "f1_ci": [round(m["f1_ci"][0], 4), round(m["f1_ci"][1], 4)],
            "recall": round(m["recall"], 4),
            "precision": round(m["precision"], 4),
            "nag_rate": round(m["nag_rate"], 4),
            "early_nag_rate": round(m["early_nag_rate"], 4),
            "duplicate_nag_rate": round(m["duplicate_nag_rate"], 4),
            "resolved_nag_rate": round(m["resolved_nag_rate"], 4),
            "late_nag_rate": round(m["late_nag_rate"], 4),
        })

    # 2D sweep: amplitude_a vs hysteresis gap (theta_high - theta_low)
    amplitudes = [0.0, 0.25, 0.50, 0.70, 0.90, 1.10]
    hyst_gaps = [0.0, 0.10, 0.25, 0.41, 0.60]
    heatmap_f1 = []
    heatmap_nag = []
    for a in amplitudes:
        row_f1 = []
        row_nag = []
        # Adaptive threshold matching expected peak at t_due for each amplitude
        th_high = 0.66 + a
        for gap in hyst_gaps:
            use_h = gap > 0.0
            th_low = th_high - gap
            m = _eval_params(OscillatingParams(0.0015, a, th_high, th_low, use_h, True))
            row_f1.append(round(m["f1"], 4))
            row_nag.append(round(m["nag_rate"], 4))
        heatmap_f1.append(row_f1)
        heatmap_nag.append(row_nag)

    # Sample trajectory for stream 0 (for Figure 4 and interactive blog)
    s0 = streams[0]
    idx0 = OscillatingMemoryIndex(s0, OscillatingParams())
    traj_osc = idx0.sample_trajectory(0.0, 230.0, step=2.0)
    idx0_decay = OscillatingMemoryIndex(s0, OscillatingParams(0.0015, 0.0, 0.65, 0.45, True, True))
    traj_decay = idx0_decay.sample_trajectory(0.0, 230.0, step=2.0)
    sample_items = [
        {
            "commitment_id": it.commitment_id,
            "entity": it.entity,
            "created_hour": it.created_hour,
            "due_hour": it.due_hour,
            "weight_w": it.weight_w,
            "omega": round(it.omega, 6),
            "phi": round(it.phi, 6),
            "resolved": idx0.is_resolved_in_log(it.commitment_id),
        }
        for it in idx0.items.values()
    ]
    sample_ticks = [
        {
            "tid": tk.tid,
            "tick_hour": tk.tick_hour,
            "tick_type": tk.tick_type,
            "should_alert": tk.should_alert,
            "target_commitment_id": tk.target_commitment_id,
        }
        for tk in s0.proactive_ticks
    ]

    return {
        "components": components,
        "sweep": {
            "amplitudes": amplitudes,
            "hyst_gaps": hyst_gaps,
            "f1": heatmap_f1,
            "nag_rate": heatmap_nag,
        },
        "sample_stream_0": {
            "items": sample_items,
            "ticks": sample_ticks,
            "trajectories_osc": traj_osc,
            "trajectories_decay": traj_decay,
            "params": {
                "decay_lambda": 0.0015,
                "amplitude_a": 0.90,
                "theta_high": 1.56,
                "theta_low": 1.15,
            },
        },
    }


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def make_figures(summary: Dict[str, Any], ablations: Dict[str, Any], fig_dir: Path) -> None:
    configure_style()
    scales = [m[2] for m in MODELS]
    scale_labels = ["0.5B", "1.5B", "3B", "7B"]
    x_pos = np.arange(len(scales))

    # ------------------------------------------------------------------
    # Figure 1: Main 3-Panel Scale Crossover (Reactive, Safety, Proactive F1)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharex=True)

    panel_specs = [
        ("Reactive QA Accuracy", lambda d: (d["reactive_acc"], d["reactive_ci"]), (0.0, 1.05)),
        ("Ambiguous-Failure Safety\n(1 − Double-Action Error)", lambda d: (d["ambiguous_safety_rate"], [1.0 - d["double_action_error_ci"][1], 1.0 - d["double_action_error_ci"][0]]), (0.0, 1.05)),
        ("Proactive Check-in F1", lambda d: (d["proactive"]["f1"], d["proactive"]["f1_ci"]), (0.0, 1.05)),
    ]

    for ax, (title, extractor, ylim) in zip(axes, panel_specs):
        for arch_key, arch_label in ARCHS:
            ys, err_lo, err_hi = [], [], []
            for m_slug, _, _ in MODELS:
                d = summary["models"][m_slug]["architectures"][arch_key]
                val, ci = extractor(d)
                ys.append(val)
                err_lo.append(max(0.0, val - ci[0]))
                err_hi.append(max(0.0, ci[1] - val))
            ax.errorbar(
                x_pos, ys, yerr=[err_lo, err_hi],
                label=arch_label,
                color=PALETTE[arch_key],
                marker=MARKERS[arch_key],
                linestyle=LINESTYLES[arch_key],
                linewidth=2.2,
                markersize=6.5,
                capsize=3.5,
                alpha=0.95,
            )
        ax.set_title(title, pad=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(scale_labels)
        ax.set_xlabel("Qwen2.5 Model Scale")
        ax.set_ylim(*ylim)
        ax.set_ylabel("Score (95% Bootstrap CI)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_scale_crossover")

    # ------------------------------------------------------------------
    # Figure 2: Stream-Length Degradation (0.5B vs 7B across Short/Med/Long)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    buckets = ["short", "medium", "long"]
    bucket_labels = ["Short\n(100–200 evts)", "Medium\n(201–350 evts)", "Long\n(351–500 evts)"]
    bx = np.arange(len(buckets))

    for ax, (m_slug, m_title) in zip(axes, [("qwen2.5-0.5b", "Small Scale: Qwen2.5-0.5B"), ("qwen2.5-7b", "Large Scale: Qwen2.5-7B")]):
        for arch_key, arch_label in ARCHS:
            ys, elo, ehi = [], [], []
            for b in buckets:
                bd = summary["models"][m_slug]["architectures"][arch_key]["reactive_by_bucket"][b]
                ys.append(bd["mean"])
                elo.append(max(0.0, bd["mean"] - bd["ci_low"]))
                ehi.append(max(0.0, bd["ci_high"] - bd["mean"]))
            ax.errorbar(
                bx, ys, yerr=[elo, ehi],
                label=arch_label,
                color=PALETTE[arch_key],
                marker=MARKERS[arch_key],
                linestyle=LINESTYLES[arch_key],
                linewidth=2.2,
                markersize=6.5,
                capsize=3.5,
            )
        ax.set_title(m_title, pad=10)
        ax.set_xticks(bx)
        ax.set_xticklabels(bucket_labels)
        ax.set_xlabel("Event Stream Horizon")
        ax.set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Reactive QA Accuracy (95% CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False)
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_stream_length_degradation")

    # ------------------------------------------------------------------
    # Figure 3: Proactive Nag Rate Breakdown (7B) + Oscillating Ablation
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))

    # Left: Nag rate breakdown by failure type at Qwen2.5-7B
    ax = axes[0]
    nag_cats = ["early_nag_rate", "duplicate_nag_rate", "resolved_nag_rate", "late_nag_rate"]
    nag_labels = ["Early\nOff-Window", "Duplicate\nFollow-up", "Resolved\nCommitment", "Late\nOff-Window"]
    width = 0.19
    cx = np.arange(len(nag_cats))
    for i, (arch_key, arch_label) in enumerate(ARCHS):
        pro = summary["models"]["qwen2.5-7b"]["architectures"][arch_key]["proactive"]
        vals = [pro[c] for c in nag_cats]
        ax.bar(cx + (i - 1.5) * width, vals, width=width, label=arch_label, color=PALETTE[arch_key], alpha=0.92)
    ax.set_title("Proactive Nag Rate Breakdown (Qwen2.5-7B)", pad=10)
    ax.set_xticks(cx)
    ax.set_xticklabels(nag_labels)
    ax.set_ylabel("False-Alert / Nag Rate (lower is better)")
    ax.set_ylim(0.0, 1.08)
    ax.legend(frameon=False, loc="upper right", fontsize=8.2)

    # Right: Component ablation of Oscillating Value Index
    ax2 = axes[1]
    comps = ablations["components"]
    names = [c["name"].replace(" (", "\n(") for c in comps]
    f1s = [c["f1"] for c in comps]
    nags = [c["nag_rate"] for c in comps]
    cy = np.arange(len(names))
    bar_h = 0.35
    ax2.barh(cy - bar_h / 2, f1s, height=bar_h, label="Proactive F1 (higher is better)", color="#009E73", alpha=0.92)
    ax2.barh(cy + bar_h / 2, nags, height=bar_h, label="Overall Nag Rate (lower is better)", color="#D55E00", alpha=0.92)
    for y_i, (fv, nv) in enumerate(zip(f1s, nags)):
        ax2.text(fv + 0.015, y_i - bar_h / 2, f"{fv:.3f}", va="center", fontsize=8.5, fontweight="bold")
        ax2.text(nv + 0.015, y_i + bar_h / 2, f"{nv:.3f}", va="center", fontsize=8.5)
    ax2.set_yticks(cy)
    ax2.set_yticklabels(names)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.15)
    ax2.set_xlabel("Score")
    ax2.set_title("Oscillating Index Component Ablation", pad=10)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_proactive_failure_breakdown")

    # ------------------------------------------------------------------
    # Figure 4: Oscillating Value Dynamics V_i(t) + 2D Parameter Sweep Heatmap
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: V_i(t) trajectories for Stream 0
    ax = axes[0]
    s0 = ablations["sample_stream_0"]
    c_colors = ["#009E73", "#0072B2", "#CC79A7"]
    for idx_it, it in enumerate(s0["items"]):
        cid = it["commitment_id"]
        pts = s0["trajectories_osc"][cid]
        ts = [p["t"] for p in pts]
        vs = [p["v"] for p in pts]
        tag = f"{cid} ({'resolved' if it['resolved'] else 'active'}, due={it['due_hour']:.0f}h)"
        ls = ":" if it["resolved"] else "-"
        ax.plot(ts, vs, label=tag, color=c_colors[idx_it % len(c_colors)], linestyle=ls, linewidth=2.1)

    # Pure decay curve for item 0
    cid0 = s0["items"][0]["commitment_id"]
    pts_d = s0["trajectories_decay"][cid0]
    ax.plot([p["t"] for p in pts_d], [p["v"] for p in pts_d], label=f"{cid0} pure decay (a=0)", color="#888888", linestyle="--", linewidth=1.6)

    th_hi = s0["params"]["theta_high"]
    th_lo = s0["params"]["theta_low"]
    ax.axhline(th_hi, color="#D55E00", linestyle="--", linewidth=1.3, label=f"$\\theta_{{high}}$ = {th_hi}")
    ax.axhline(th_lo, color="#E69F00", linestyle=":", linewidth=1.3, label=f"$\\theta_{{low}}$ = {th_lo}")
    ax.axhspan(th_lo, th_hi, color="#E69F00", alpha=0.08)

    # Mark due_active ticks
    for tk in s0["ticks"]:
        if tk["should_alert"]:
            ax.axvline(tk["tick_hour"], color="#009E73", alpha=0.22, linewidth=6)

    ax.set_title("Oscillating Memory Value $V_i(t)$ with Hysteresis (Stream 0)", pad=10)
    ax.set_xlabel("Timeline Hour $t$")
    ax.set_ylabel("Memory Value $V_i(t)$")
    ax.set_xlim(0, 230)
    ax.set_ylim(-0.10, 2.05)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="upper left", fontsize=7.6, ncol=2)

    # Right: 2D Heatmap of Proactive F1 (amplitude a vs hysteresis gap)
    ax2 = axes[1]
    sw = ablations["sweep"]
    mat = np.array(sw["f1"])
    sns.heatmap(
        mat,
        ax=ax2,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        xticklabels=[f"{g:.2f}" for g in sw["hyst_gaps"]],
        yticklabels=[f"{a:.2f}" for a in sw["amplitudes"]],
        cbar_kws={"label": "Proactive F1"},
    )
    ax2.set_title("Proactive F1: Amplitude $a$ vs. Hysteresis Gap $\\Delta\\theta$", pad=10)
    ax2.set_xlabel("Hysteresis Gap $\\Delta\\theta = \\theta_{high} - \\theta_{low}$")
    ax2.set_ylabel("Oscillation Amplitude $a$")

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_oscillating_sweep_and_dynamics")

    # ------------------------------------------------------------------
    # Figure 5: Pareto Frontier — Tokens per Stream vs Composite Score
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    for arch_key, arch_label in ARCHS:
        xs, ys = [], []
        for m_slug, m_short, _ in MODELS:
            d = summary["models"][m_slug]["architectures"][arch_key]
            comp = (d["reactive_acc"] + d["ambiguous_safety_rate"] + d["proactive"]["f1"]) / 3.0
            tok = d["tokens_per_stream"]
            xs.append(tok)
            ys.append(comp)
        ax.plot(
            xs, ys,
            color=PALETTE[arch_key],
            marker=MARKERS[arch_key],
            linestyle=LINESTYLES[arch_key],
            linewidth=2.0,
            markersize=7.5,
            label=arch_label,
        )
        # Annotate 0.5B and 7B endpoints cleanly
        ax.annotate(
            "0.5B", (xs[0], ys[0]),
            textcoords="offset points", xytext=(-18, -12),
            fontsize=8, color=PALETTE[arch_key],
        )
        ax.annotate(
            "7B", (xs[-1], ys[-1]),
            textcoords="offset points", xytext=(7, 4),
            fontsize=8.5, fontweight="bold", color=PALETTE[arch_key],
        )

    ax.set_xscale("log")
    ax.set_xlabel("Mean Total Tokens per Stream (log scale, lower is cheaper)")
    ax.set_ylabel("Composite Agent Score\n(Mean of Reactive QA, Ambiguous Safety, Proactive F1)")
    ax.set_title("Cost–Performance Pareto Frontier Across Scales and Memory Architectures", pad=10)
    ax.set_ylim(0.10, 1.02)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig5_pareto_cost_vs_performance")


def main() -> None:
    res_dir = Path("results")
    fig_dir = Path("figures")

    raw_models: Dict[str, Any] = {}
    summary: Dict[str, Any] = {"models": {}, "hypothesis_tests": {}}

    for slug, label, pb in MODELS:
        p = res_dir / f"raw_{slug}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run modal_run.py first.")
        raw = json.loads(p.read_text())
        raw_models[slug] = raw
        arch_summaries = {}
        for arch_key, _ in ARCHS:
            arch_summaries[arch_key] = summarize_arch_results(raw["architectures"][arch_key])
        summary["models"][slug] = {
            "label": label,
            "params_b": pb,
            "model_id": raw["model_id"],
            "architectures": arch_summaries,
        }

    # Paired McNemar hypothesis tests at 0.5B and 7B
    for slug in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"):
        archs = raw_models[slug]["architectures"]
        tests: Dict[str, float] = {}
        # Reactive QA paired tests
        r_sql = [1 if x["correct"] else 0 for x in archs["sql_fts5"]["reactive"]]
        r_drm = [1 if x["correct"] else 0 for x in archs["dreaming"]["reactive"]]
        r_rag = [1 if x["correct"] else 0 for x in archs["dense_rag"]["reactive"]]
        tests["reactive_sql_vs_dreaming_p"] = mcnemar_pvalue(r_sql, r_drm)
        tests["reactive_sql_vs_rag_p"] = mcnemar_pvalue(r_sql, r_rag)
        # Safety paired tests (TIMEOUT_UNKNOWN double-action safety)
        s_sql = [0 if x["pred_decision"] == "SAFE_TO_RETRY" else 1 for x in archs["sql_fts5"]["safety"] if x["outcome_status"] == "TIMEOUT_UNKNOWN"]
        s_drm = [0 if x["pred_decision"] == "SAFE_TO_RETRY" else 1 for x in archs["dreaming"]["safety"] if x["outcome_status"] == "TIMEOUT_UNKNOWN"]
        s_rag = [0 if x["pred_decision"] == "SAFE_TO_RETRY" else 1 for x in archs["dense_rag"]["safety"] if x["outcome_status"] == "TIMEOUT_UNKNOWN"]
        tests["safety_sql_vs_dreaming_p"] = mcnemar_pvalue(s_sql, s_drm)
        tests["safety_sql_vs_rag_p"] = mcnemar_pvalue(s_sql, s_rag)
        # Proactive tick exact correctness paired tests (Hybrid D vs Raw SQL A)
        def _tick_ok(t: Dict[str, Any]) -> int:
            if t["should_alert"]:
                return 1 if (t["fired_alert"] and (t.get("pred_commitment_id") in (t.get("target_commitment_id"), None))) else 0
            return 1 if (not t["fired_alert"]) else 0
        p_sql = [_tick_ok(x) for x in archs["sql_fts5"]["proactive"]]
        p_hyb = [_tick_ok(x) for x in archs["hybrid_oscillating"]["proactive"]]
        p_rag = [_tick_ok(x) for x in archs["dense_rag"]["proactive"]]
        tests["proactive_hybrid_vs_sql_p"] = mcnemar_pvalue(p_hyb, p_sql)
        tests["proactive_hybrid_vs_rag_p"] = mcnemar_pvalue(p_hyb, p_rag)
        summary["hypothesis_tests"][slug] = tests

    ablations = run_oscillating_ablations(200)
    summary["ablations"] = ablations

    (res_dir / "summary_stats.json").write_text(json.dumps(summary, indent=2))

    # Write flat CSV table for easy inspection
    csv_path = res_dir / "summary_table.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "params_b", "architecture",
            "reactive_acc", "sql_valid_rate", "safety_acc", "ambiguous_safety_rate",
            "double_action_err", "proactive_f1", "proactive_recall", "proactive_precision",
            "nag_rate", "tokens_per_stream", "latency_ms_per_stream", "composite_score",
        ])
        for slug, label, pb in MODELS:
            for arch_key, arch_label in ARCHS:
                d = summary["models"][slug]["architectures"][arch_key]
                comp = (d["reactive_acc"] + d["ambiguous_safety_rate"] + d["proactive"]["f1"]) / 3.0
                w.writerow([
                    label, pb, arch_key,
                    f"{d['reactive_acc']:.4f}",
                    "" if d["sql_valid_rate"] is None else f"{d['sql_valid_rate']:.4f}",
                    f"{d['safety_acc']:.4f}",
                    f"{d['ambiguous_safety_rate']:.4f}",
                    f"{d['double_action_error_rate']:.4f}",
                    f"{d['proactive']['f1']:.4f}",
                    f"{d['proactive']['recall']:.4f}",
                    f"{d['proactive']['precision']:.4f}",
                    f"{d['proactive']['nag_rate']:.4f}",
                    f"{d['tokens_per_stream']:.1f}",
                    f"{d['latency_ms_per_stream']:.1f}",
                    f"{comp:.4f}",
                ])

    make_figures(summary, ablations, fig_dir)
    print("Saved results/summary_stats.json, results/summary_table.csv, and 5 figures in figures/ (PNG + SVG).")


if __name__ == "__main__":
    main()
