"""
ITA0610 - Machine Learning | Session 8: Inductive Bias
1. Proof & Simulation: Futility of Bias-Free Learning (Unbiased Learner on a small instance space).
2. Learner Comparison: Rote Learner vs. Candidate Elimination vs. Find-S (Weakest to Strongest Bias).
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

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def simulate_unbiased_learner() -> Dict:
    """
    Small instance space X with 2 binary attributes (Sky in {Sunny, Rainy}, Temp in {Warm, Cold}):
    |X| = 4 instances -> Unbiased power-set hypothesis space H' = P(X) has |H'| = 2^4 = 16 hypotheses.
    Training set D_c:
      x1 = (Sunny, Warm) -> Positive (1)
      x2 = (Rainy, Cold) -> Negative (0)
    Unseen instances:
      x3 = (Sunny, Cold)
      x4 = (Rainy, Warm)
    """
    X = [
        ("Sunny", "Warm"),
        ("Rainy", "Cold"),
        ("Sunny", "Cold"),
        ("Rainy", "Warm"),
    ]
    train_labels = {0: 1, 1: 0}  # x1: Pos, x2: Neg
    unseen_indices = [2, 3]

    # Every subset of X is a hypothesis in H' (represented as a 4-bit truth vector)
    all_hypotheses = list(product([0, 1], repeat=len(X)))

    # Version Space VS(H', D_c): all hypotheses consistent with training examples
    vs = [
        h
        for h in all_hypotheses
        if all(h[idx] == lbl for idx, lbl in train_labels.items())
    ]

    unseen_votes = []
    for idx in unseen_indices:
        pos_votes = sum(1 for h in vs if h[idx] == 1)
        neg_votes = sum(1 for h in vs if h[idx] == 0)
        unseen_votes.append(
            {
                "instance": list(X[idx]),
                "positive_votes": pos_votes,
                "negative_votes": neg_votes,
                "total_vs": len(vs),
                "classification": "UNCERTAIN (50/50 tie — cannot classify)",
            }
        )

    return {
        "instance_space": [list(x) for x in X],
        "num_instances": len(X),
        "num_hypotheses_unbiased": len(all_hypotheses),
        "training_examples": [
            {"instance": list(X[0]), "label": "Positive (1)"},
            {"instance": list(X[1]), "label": "Negative (0)"},
        ],
        "version_space_size": len(vs),
        "version_space_vectors": [list(h) for h in vs],
        "unseen_votes": unseen_votes,
    }


def render_terminal_image(title: str, lines: List[str], out_path: Path) -> None:
    n_lines = len(lines)
    fig_h = max(4.2, 0.25 * n_lines + 1.1)
    fig, ax = plt.subplots(figsize=(12.2, fig_h), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")

    ax.add_patch(
        mpatches.FancyBboxPatch(
            (0.01, 0.92),
            0.98,
            0.06,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            facecolor="#1e293b",
            edgecolor="#334155",
            linewidth=1.0,
            transform=ax.transAxes,
        )
    )
    ax.text(
        0.03,
        0.95,
        f"PS C:\\ITA0610\\Assignment-6>  {title}",
        color="#38bdf8",
        fontsize=10.2,
        fontfamily="monospace",
        fontweight="bold",
        va="center",
        transform=ax.transAxes,
    )
    ax.text(
        0.025,
        0.89,
        "\n".join(lines),
        color="#e2e8f0",
        fontsize=9.1,
        fontfamily="monospace",
        va="top",
        ha="left",
        linespacing=1.35,
        transform=ax.transAxes,
    )
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_bias_visual(sim: Dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Left: Inductive Bias Strength Spectrum
    learners = ["Rote Learner\n(No Bias)", "Candidate Elimination\n(Medium Bias)", "Find-S\n(Strongest Bias)"]
    strengths = [1, 2, 3]
    colors = ["#94a3b8", "#3b82f6", "#1d4ed8"]
    bars = ax1.barh(learners, strengths, color=colors, height=0.52, edgecolor="#0f172a", linewidth=0.8)
    ax1.set_xlim(0, 3.8)
    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels(["Weakest\n(None)", "Moderate\n(c in H)", "Strongest\n(c in H + Neg Default)"], fontsize=8.5)
    ax1.set_title("Inductive Bias Strength Ranking", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    annotations = [
        "Classifies seen\ninstances only",
        "Unanimous vote\nin VS(H, D)",
        "Uses S; assumes\nunseen = Negative",
    ]
    for bar, ann in zip(bars, annotations):
        ax1.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            ann,
            va="center",
            ha="left",
            fontsize=8.2,
            color="#334155",
        )

    # Right: Unbiased Learner Votes on Unseen Instances (50/50 split)
    labels = ["x3: (Sunny, Cold)", "x4: (Rainy, Warm)"]
    pos_v = [u["positive_votes"] for u in sim["unseen_votes"]]
    neg_v = [u["negative_votes"] for u in sim["unseen_votes"]]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax2.bar(x - w / 2, pos_v, width=w, label="Positive Votes (+)", color="#16a34a", edgecolor="#0f172a")
    b2 = ax2.bar(x + w / 2, neg_v, width=w, label="Negative Votes (-)", color="#dc2626", edgecolor="#0f172a")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(0, 3.2)
    ax2.set_ylabel("Consistent Hypotheses in VS(H', D)", fontsize=9)
    ax2.set_title("Unbiased Learner (H' = 2^X): Exact 50/50 Tie", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for b in list(b1) + list(b2):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.08,
            f"{int(b.get_height())}/4",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
        )

    plt.tight_layout(pad=1.2)
    plt.savefig(out_path, dpi=180, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    sim = simulate_unbiased_learner()

    lines = [
        "=== ITA0610 Session 8: Inductive Bias & Futility of Bias-Free Learning ===",
        f"Small Instance Space X (|X| = {sim['num_instances']}): {sim['instance_space']}",
        f"Unbiased Hypothesis Space H' = Power Set P(X): |H'| = 2^{sim['num_instances']} = {sim['num_hypotheses_unbiased']} hypotheses",
        "",
        "Training Set D_c (2 examples):",
        "  x1 = ('Sunny', 'Warm') -> Positive (1)",
        "  x2 = ('Rainy', 'Cold') -> Negative (0)",
        "",
        f"Consistent Hypotheses in Version Space VS(H', D_c): {sim['version_space_size']} hypotheses",
        "  [Format: (h(x1), h(x2), h(x3), h(x4))]",
    ]
    for i, vec in enumerate(sim["version_space_vectors"], 1):
        lines.append(f"  h{i}: {tuple(vec)}")

    lines.append("")
    lines.append("Classification of Unseen Instances under Unbiased Learner:")
    for u in sim["unseen_votes"]:
        lines.append(
            f"  {tuple(u['instance'])} -> Pos={u['positive_votes']}/{u['total_vs']}, "
            f"Neg={u['negative_votes']}/{u['total_vs']} => {u['classification']}"
        )

    lines.extend(
        [
            "",
            "Conclusion: For EVERY unseen instance x not in D_c, hypotheses in VS(H', D_c)",
            "pair up symmetrically (h agrees with x=+1, its twin agrees with x=0),",
            "yielding an exact 50/50 split. A bias-free learner CANNOT generalize!",
        ]
    )

    log_text = "\n".join(lines)
    print(log_text)

    (OUT_DIR / "session8_terminal_output.txt").write_text(log_text, encoding="utf-8")
    (OUT_DIR / "session8_results.json").write_text(json.dumps(sim, indent=2), encoding="utf-8")
    render_bias_visual(sim, OUT_DIR / "inductive_bias_comparison.png")
    render_terminal_image(
        "python inductive_bias_demo.py  # Unbiased Learner Simulation",
        lines,
        OUT_DIR / "program_output_inductive_bias.png",
    )
    print(f"\nSaved all Session 8 outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
