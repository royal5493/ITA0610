"""
ITA0610 - Machine Learning | Session 7 (Lab Session 2)
Candidate Elimination Algorithm on EnjoySport CSV, Version Space Classification,
Debugging G-Set Pruning, and After-Class Extension (3 Additional Unseen Instances).
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "enjoysport.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Hypothesis helper functions
# ---------------------------------------------------------------------------
def is_consistent(hypothesis: Tuple[str, ...], instance: Tuple[str, ...]) -> bool:
    """Return True iff hypothesis covers (matches) instance."""
    for h_val, x_val in zip(hypothesis, instance):
        if h_val == "Ø":
            return False
        if h_val != "?" and h_val != x_val:
            return False
    return True


def more_general(h1: Tuple[str, ...], h2: Tuple[str, ...]) -> bool:
    """Return True iff h1 is more general than or equal to h2 (h1 >=_g h2)."""
    for a, b in zip(h1, h2):
        if a == b:
            continue
        if a == "?":
            continue
        if b == "Ø":
            continue
        return False
    return True


def strictly_more_general(h1: Tuple[str, ...], h2: Tuple[str, ...]) -> bool:
    return h1 != h2 and more_general(h1, h2)


def minimal_generalizations(
    s: Tuple[str, ...], instance: Tuple[str, ...]
) -> List[Tuple[str, ...]]:
    """Minimal generalization of specific hypothesis s to cover positive instance."""
    new_s = list(s)
    for i, (s_val, x_val) in enumerate(zip(s, instance)):
        if s_val == "Ø":
            new_s[i] = x_val
        elif s_val != x_val:
            new_s[i] = "?"
    return [tuple(new_s)]


def minimal_specializations(
    g: Tuple[str, ...],
    instance: Tuple[str, ...],
    domains: List[List[str]],
) -> List[Tuple[str, ...]]:
    """Minimal specializations of general hypothesis g so it no longer covers negative instance."""
    specs: List[Tuple[str, ...]] = []
    for i, (g_val, x_val) in enumerate(zip(g, instance)):
        if g_val == "?":
            for val in domains[i]:
                if val != x_val:
                    new_g = list(g)
                    new_g[i] = val
                    specs.append(tuple(new_g))
        elif g_val != "Ø" and g_val == x_val:
            new_g = list(g)
            new_g[i] = "Ø"
            specs.append(tuple(new_g))
    return specs


# ---------------------------------------------------------------------------
# 2. Candidate Elimination Algorithm (Correct vs. Buggy G-Pruning)
# ---------------------------------------------------------------------------
def candidate_elimination(
    df: pd.DataFrame,
    target_col: str = "EnjoySport",
    positive_label: str = "Yes",
    domains: Dict[str, List[str]] | None = None,
    buggy_skip_g_more_general_check: bool = False,
) -> Dict:
    """Run Candidate Elimination and record S and G after every training example."""
    feature_cols = [c for c in df.columns if c != target_col]
    n_attr = len(feature_cols)

    if domains is None:
        domain_lists = [sorted(df[c].unique().tolist()) for c in feature_cols]
    else:
        domain_lists = [domains[c] for c in feature_cols]

    S: List[Tuple[str, ...]] = [tuple(["Ø"] * n_attr)]
    G: List[Tuple[str, ...]] = [tuple(["?"] * n_attr)]

    trace = [
        {
            "step": 0,
            "example": None,
            "label": "Init",
            "S": [list(h) for h in S],
            "G": [list(h) for h in G],
        }
    ]

    for idx, row in df.iterrows():
        x = tuple(str(row[c]) for c in feature_cols)
        label = str(row[target_col])

        if label == positive_label:
            # Remove from G any hypothesis inconsistent with positive example x
            G = [g for g in G if is_consistent(g, x)]

            # Generalize each s in S that is inconsistent with x
            new_S: List[Tuple[str, ...]] = []
            for s in S:
                if is_consistent(s, x):
                    new_S.append(s)
                else:
                    for h in minimal_generalizations(s, x):
                        if any(more_general(g, h) for g in G):
                            new_S.append(h)

            # Remove from S any hypothesis more general than another in S
            S = [
                h
                for h in dict.fromkeys(new_S)
                if not any(strictly_more_general(h, other) for other in new_S)
            ]

            # Ensure G only keeps hypotheses more general than some s in S
            if not buggy_skip_g_more_general_check:
                G = [g for g in G if any(more_general(g, s) for s in S)]

        else:
            # Remove from S any hypothesis consistent with negative example x
            S = [s for s in S if not is_consistent(s, x)]

            # Specialize each g in G that is consistent with x
            new_G: List[Tuple[str, ...]] = []
            for g in G:
                if not is_consistent(g, x):
                    new_G.append(g)
                else:
                    for h in minimal_specializations(g, x, domain_lists):
                        if buggy_skip_g_more_general_check:
                            # BUG: retains hypotheses even if NOT more general than any s in S
                            new_G.append(h)
                        else:
                            if any(more_general(h, s) for s in S):
                                new_G.append(h)

            # Remove from G any hypothesis less general than another in G
            G = [
                h
                for h in dict.fromkeys(new_G)
                if not any(strictly_more_general(other, h) for other in new_G)
            ]

        trace.append(
            {
                "step": int(idx) + 1,
                "example": dict(zip(feature_cols, x)),
                "label": label,
                "S": [list(h) for h in S],
                "G": [list(h) for h in G],
            }
        )

    return {
        "feature_cols": feature_cols,
        "S_final": [list(h) for h in S],
        "G_final": [list(h) for h in G],
        "trace": trace,
    }


def enumerate_version_space(
    S: List[List[str]],
    G: List[List[str]],
    domains: List[List[str]],
) -> List[Tuple[str, ...]]:
    """Enumerate all hypotheses h such that s <=_g h <=_g g for some s in S, g in G."""
    S_t = [tuple(h) for h in S]
    G_t = [tuple(h) for h in G]
    # Collect candidate values per attribute from S, G, and domains
    choices = [sorted(set(d + ["?"])) for d in domains]
    vs: List[Tuple[str, ...]] = []
    for cand in product(*choices):
        if any(more_general(cand, s) for s in S_t) and any(
            more_general(g, cand) for g in G_t
        ):
            vs.append(cand)
    return vs


def classify_with_version_space(
    instance: Tuple[str, ...],
    version_space: List[Tuple[str, ...]],
) -> Dict:
    """Classify an unseen instance as positive, negative, or uncertain using the Version Space."""
    pos_hyps = [list(h) for h in version_space if is_consistent(h, instance)]
    neg_hyps = [list(h) for h in version_space if not is_consistent(h, instance)]

    if len(pos_hyps) == len(version_space):
        verdict = "positive"
    elif len(neg_hyps) == len(version_space):
        verdict = "negative"
    else:
        verdict = "uncertain"

    return {
        "verdict": verdict,
        "positive_votes": len(pos_hyps),
        "negative_votes": len(neg_hyps),
        "total_hypotheses": len(version_space),
        "positive_hypotheses": pos_hyps,
        "negative_hypotheses": neg_hyps,
    }


# ---------------------------------------------------------------------------
# 3. Rendering helpers (Diagrams & Terminal Screenshots)
# ---------------------------------------------------------------------------
def fmt_h(h: List[str] | Tuple[str, ...]) -> str:
    return "<" + ", ".join(h) + ">"


def render_terminal_image(title: str, lines: List[str], out_path: Path) -> None:
    """Render terminal output as a clean dark-themed screenshot PNG."""
    n_lines = len(lines)
    fig_h = max(4.2, 0.25 * n_lines + 1.1)
    fig, ax = plt.subplots(figsize=(12.5, fig_h), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")

    # Header bar
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.01, 0.93),
            0.98,
            0.055,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            facecolor="#1e293b",
            edgecolor="#334155",
            linewidth=1.0,
            transform=ax.transAxes,
        )
    )
    ax.text(
        0.03,
        0.957,
        f"PS C:\\ITA0610\\Assignment-5>  {title}",
        color="#38bdf8",
        fontsize=10.5,
        fontfamily="monospace",
        fontweight="bold",
        va="center",
        transform=ax.transAxes,
    )

    body = "\n".join(lines)
    ax.text(
        0.025,
        0.90,
        body,
        color="#e2e8f0",
        fontsize=9.2,
        fontfamily="monospace",
        va="top",
        ha="left",
        linespacing=1.35,
        transform=ax.transAxes,
    )
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_trace_and_vs_diagram(
    trace: List[Dict], version_space: List[Tuple[str, ...]], out_path: Path
) -> None:
    """Create a 2-panel figure: (Top) S and G evolution trace, (Bottom) Version Space lattice."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.5, 9.2), dpi=180, gridspec_kw={"height_ratios": [1.15, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Step-by-step S and G Evolution
    ax1.axis("off")
    ax1.set_title(
        "Candidate Elimination Trace on EnjoySport CSV (S and G Boundaries per Step)",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    y_positions = np.linspace(0.86, 0.10, len(trace))
    for step_info, y in zip(trace, y_positions):
        step = step_info["step"]
        lbl = step_info["label"]
        if step == 0:
            ex_txt = "Step 0 (Init)"
            badge_col = "#64748b"
        else:
            vals = list(step_info["example"].values())
            ex_txt = f"Ex {step} [{lbl}]: <{', '.join(vals)}>"
            badge_col = "#16a34a" if lbl == "Yes" else "#dc2626"

        ax1.add_patch(
            mpatches.FancyBboxPatch(
                (0.01, y - 0.065),
                0.98,
                0.135,
                boxstyle="round,pad=0.004,rounding_size=0.012",
                facecolor="#f8fafc",
                edgecolor="#cbd5e1",
                linewidth=1.0,
                transform=ax1.transAxes,
            )
        )
        ax1.text(
            0.025,
            y + 0.032,
            ex_txt,
            fontsize=9.5,
            fontweight="bold",
            color=badge_col,
            transform=ax1.transAxes,
            va="center",
        )
        s_str = "S = { " + ",  ".join(fmt_h(h) for h in step_info["S"]) + " }"
        g_str = "G = { " + ",  ".join(fmt_h(h) for h in step_info["G"]) + " }"
        ax1.text(
            0.025,
            y - 0.008,
            s_str,
            fontsize=8.8,
            fontfamily="monospace",
            color="#1d4ed8",
            transform=ax1.transAxes,
            va="center",
        )
        ax1.text(
            0.025,
            y - 0.043,
            g_str,
            fontsize=8.8,
            fontfamily="monospace",
            color="#9333ea",
            transform=ax1.transAxes,
            va="center",
        )

    # Panel 2: Version Space Lattice (6 hypotheses)
    ax2.axis("off")
    ax2.set_title(
        f"Learned Version Space VS(H, D) — All {len(version_space)} Consistent Hypotheses",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )

    # Group hypotheses by generality level (# of '?')
    levels: Dict[int, List[Tuple[str, ...]]] = {}
    for h in version_space:
        q = h.count("?")
        levels.setdefault(q, []).append(h)

    sorted_levels = sorted(levels.keys(), reverse=True)
    pos: Dict[Tuple[str, ...], Tuple[float, float]] = {}
    y_lvls = np.linspace(0.82, 0.18, len(sorted_levels))
    for q, y in zip(sorted_levels, y_lvls):
        hyps = sorted(levels[q])
        xs = np.linspace(0.18, 0.82, len(hyps)) if len(hyps) > 1 else [0.50]
        for h, x in zip(hyps, xs):
            pos[h] = (float(x), float(y))

    # Draw edges between adjacent generality levels
    for i in range(len(sorted_levels) - 1):
        upper = levels[sorted_levels[i]]
        lower = levels[sorted_levels[i + 1]]
        for hu in upper:
            for hl in lower:
                if more_general(hu, hl):
                    x1, y1 = pos[hu]
                    x2, y2 = pos[hl]
                    ax2.plot(
                        [x1, x2],
                        [y1 - 0.055, y2 + 0.055],
                        color="#94a3b8",
                        linewidth=1.4,
                        zorder=1,
                        transform=ax2.transAxes,
                    )

    # Draw nodes
    s_set = {tuple(h) for h in trace[-1]["S"]}
    g_set = {tuple(h) for h in trace[-1]["G"]}
    for h, (x, y) in pos.items():
        if h in g_set:
            fc, ec, tc, tag = "#f3e8ff", "#9333ea", "#581c87", " (G)"
        elif h in s_set:
            fc, ec, tc, tag = "#dbeafe", "#1d4ed8", "#1e3a8a", " (S)"
        else:
            fc, ec, tc, tag = "#f1f5f9", "#475569", "#0f172a", ""
        ax2.text(
            x,
            y,
            fmt_h(h) + tag,
            ha="center",
            va="center",
            fontsize=8.7,
            fontfamily="monospace",
            fontweight="bold" if tag else "normal",
            color=tc,
            bbox=dict(
                boxstyle="round,pad=0.42",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.5 if tag else 1.0,
            ),
            zorder=2,
            transform=ax2.transAxes,
        )

    plt.tight_layout(pad=1.0)
    plt.savefig(out_path, dpi=180, facecolor="#ffffff")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Main execution
# ---------------------------------------------------------------------------
def main() -> None:
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "EnjoySport"]

    # Standard EnjoySport attribute domains (Tom Mitchell, Ch. 2)
    enjoysport_domains = {
        "Sky": ["Sunny", "Cloudy", "Rainy"],
        "AirTemp": ["Warm", "Cold"],
        "Humidity": ["Normal", "High"],
        "Wind": ["Strong", "Weak"],
        "Water": ["Warm", "Cool"],
        "Forecast": ["Same", "Change"],
    }
    domain_lists = [enjoysport_domains[c] for c in feature_cols]

    # A. Correct Candidate Elimination
    ce_result = candidate_elimination(
        df,
        target_col="EnjoySport",
        positive_label="Yes",
        domains=enjoysport_domains,
        buggy_skip_g_more_general_check=False,
    )
    version_space = enumerate_version_space(
        ce_result["S_final"], ce_result["G_final"], domain_lists
    )

    # B. In-class unseen instances (3 instances: positive, negative, uncertain)
    in_class_unseen = [
        ("U1 (In-Class)", ("Sunny", "Warm", "Normal", "Strong", "Cool", "Change")),
        ("U2 (In-Class)", ("Rainy", "Cold", "Normal", "Weak", "Warm", "Same")),
        ("U3 (In-Class)", ("Sunny", "Warm", "Normal", "Weak", "Warm", "Same")),
    ]
    in_class_eval = []
    for name, inst in in_class_unseen:
        res = classify_with_version_space(inst, version_space)
        in_class_eval.append({"name": name, "instance": list(inst), **res})

    # C. Debugging Exercise: Buggy vs Fixed G-set pruning
    buggy_result = candidate_elimination(
        df,
        target_col="EnjoySport",
        positive_label="Yes",
        domains=enjoysport_domains,
        buggy_skip_g_more_general_check=True,
    )

    # D. After-Class Extension: 3 MORE unseen instances + justify each 'uncertain' case
    extension_unseen = [
        ("E1 (Extension)", ("Sunny", "Warm", "High", "Weak", "Cool", "Change")),
        ("E2 (Extension)", ("Sunny", "Cold", "Normal", "Strong", "Warm", "Same")),
        ("E3 (Extension)", ("Sunny", "Warm", "Normal", "Strong", "Warm", "Change")),
    ]
    extension_eval = []
    for name, inst in extension_unseen:
        res = classify_with_version_space(inst, version_space)
        extension_eval.append({"name": name, "instance": list(inst), **res})

    # Build terminal output logs
    lines_main: List[str] = [
        "=== ITA0610 Lab Session 2: Candidate Elimination Algorithm ===",
        f"Dataset: {DATA_PATH.name} ({len(df)} instances, {len(feature_cols)} attributes)",
        "",
        "--- Step-by-Step Trace of S and G ---",
    ]
    for step_info in ce_result["trace"]:
        step = step_info["step"]
        if step == 0:
            lines_main.append("Init:")
        else:
            vals = ", ".join(step_info["example"].values())
            lines_main.append(f"Example {step} [{step_info['label']}]: <{vals}>")
        lines_main.append("  S = { " + ", ".join(fmt_h(h) for h in step_info["S"]) + " }")
        lines_main.append("  G = { " + ", ".join(fmt_h(h) for h in step_info["G"]) + " }")

    lines_main.append("")
    lines_main.append(f"--- Learned Version Space ({len(version_space)} Hypotheses) ---")
    for i, h in enumerate(version_space, 1):
        lines_main.append(f"  H{i}: {fmt_h(h)}")

    lines_main.append("")
    lines_main.append("--- In-Class Unseen Instance Classification ---")
    for item in in_class_eval:
        lines_main.append(
            f"  {item['name']}: {fmt_h(item['instance'])} -> {item['verdict'].upper()} "
            f"(Pos={item['positive_votes']}/{item['total_hypotheses']}, "
            f"Neg={item['negative_votes']}/{item['total_hypotheses']})"
        )

    lines_debug: List[str] = [
        "=== Debugging Exercise: G Retains Hypotheses Not More General Than S ===",
        "",
        "[BUGGY] Missing 'any(more_general(g, s) for s in S)' check:",
        f"  Final S (Buggy) = {{ {', '.join(fmt_h(h) for h in buggy_result['S_final'])} }}",
        f"  Final G (Buggy) ({len(buggy_result['G_final'])} hypotheses):",
    ]
    for g in buggy_result["G_final"]:
        valid = any(more_general(tuple(g), tuple(s)) for s in buggy_result["S_final"])
        tag = "VALID (>= S)" if valid else "SPURIOUS (NOT >= S!)"
        lines_debug.append(f"    {fmt_h(g)}  <-- {tag}")

    lines_debug.append("")
    lines_debug.append("[FIXED] With 'any(more_general(g, s) for s in S)' pruning:")
    lines_debug.append(
        f"  Final S (Fixed) = {{ {', '.join(fmt_h(h) for h in ce_result['S_final'])} }}"
    )
    lines_debug.append(
        f"  Final G (Fixed) ({len(ce_result['G_final'])} hypotheses):"
    )
    for g in ce_result["G_final"]:
        lines_debug.append(f"    {fmt_h(g)}  <-- VALID (>= S)")

    lines_ext: List[str] = [
        "=== After-Class Extension: 3 Additional Unseen Instances ===",
        "",
    ]
    for item in extension_eval:
        lines_ext.append(
            f"{item['name']}: {fmt_h(item['instance'])}"
        )
        lines_ext.append(
            f"  Verdict: {item['verdict'].upper()} "
            f"(Positive votes: {item['positive_votes']}/6, Negative votes: {item['negative_votes']}/6)"
        )
        if item["verdict"] == "uncertain":
            lines_ext.append(
                "  Covered by (+) : "
                + ", ".join(fmt_h(h) for h in item["positive_hypotheses"])
            )
            lines_ext.append(
                "  Rejected by (-): "
                + ", ".join(fmt_h(h) for h in item["negative_hypotheses"])
            )
        lines_ext.append("")

    full_log = "\n".join(lines_main + [""] + lines_debug + [""] + lines_ext)
    print(full_log)

    # Save outputs
    (OUT_DIR / "session7_terminal_output.txt").write_text(full_log, encoding="utf-8")
    results_payload = {
        "dataset": df.to_dict(orient="records"),
        "candidate_elimination": ce_result,
        "version_space": [list(h) for h in version_space],
        "in_class_unseen": in_class_eval,
        "debugging_buggy_G_final": buggy_result["G_final"],
        "debugging_fixed_G_final": ce_result["G_final"],
        "extension_unseen": extension_eval,
    }
    (OUT_DIR / "session7_results.json").write_text(
        json.dumps(results_payload, indent=2), encoding="utf-8"
    )

    render_trace_and_vs_diagram(
        ce_result["trace"], version_space, OUT_DIR / "candidate_elimination_trace.png"
    )
    render_terminal_image(
        "python lab2_candidate_elimination.py  # Candidate Elimination & Version Space",
        lines_main,
        OUT_DIR / "program_output_candidate_elim.png",
    )
    render_terminal_image(
        "python lab2_candidate_elimination.py  # Debugging G-Set Pruning",
        lines_debug,
        OUT_DIR / "program_output_debugging.png",
    )
    render_terminal_image(
        "python lab2_candidate_elimination.py  # After-Class Extension (3 Unseen Instances)",
        lines_ext,
        OUT_DIR / "program_output_extension.png",
    )
    print(f"\nSaved all outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
