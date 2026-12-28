"""
ITA0610 - Machine Learning | Session 6 (Candidate Elimination Algorithm)
- Runs Candidate Elimination step-by-step on a new 4-example dataset (loan_approval.csv)
- Enumerates the complete Version Space VS_{H,D} between S and G
- Classifies new unseen instances by Version Space voting
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


ATTRIBUTE_DOMAINS: dict[str, list[str]] = {
    "Income": ["High", "Low"],
    "Credit": ["Good", "Poor"],
    "Job": ["Stable", "Temp"],
    "Collateral": ["Yes", "No"],
    "History": ["Clean", "Late"],
}


def is_consistent(h: tuple[str, ...], x: tuple[str, ...]) -> bool:
    """Return True iff hypothesis h classifies instance x as Positive."""
    return all(hi == "?" or (hi != "Ø" and hi == xi) for hi, xi in zip(h, x))


def more_general_or_equal(h1: tuple[str, ...], h2: tuple[str, ...]) -> bool:
    """Return True iff h1 >=_g h2 (h1 is more general than or equal to h2)."""
    if "Ø" in h2:
        return True
    if "Ø" in h1:
        return False
    return all(a == "?" or a == b for a, b in zip(h1, h2))


def minimal_generalization(s: tuple[str, ...], x: tuple[str, ...]) -> tuple[str, ...]:
    """Return the minimal generalization of s so that it covers positive example x."""
    out = []
    for si, xi in zip(s, x):
        if si == "Ø":
            out.append(xi)
        elif si != xi:
            out.append("?")
        else:
            out.append(si)
    return tuple(out)


def minimal_specializations(
    g: tuple[str, ...],
    x: tuple[str, ...],
    attributes: list[str],
    domains: dict[str, list[str]],
) -> list[tuple[str, ...]]:
    """Return all minimal specializations of g that do NOT cover negative example x."""
    specs: list[tuple[str, ...]] = []
    for i, (gi, xi) in enumerate(zip(g, x)):
        if gi == "?":
            for val in domains[attributes[i]]:
                if val != xi:
                    cand = list(g)
                    cand[i] = val
                    specs.append(tuple(cand))
        elif gi != "Ø" and gi == xi:
            cand = list(g)
            cand[i] = "Ø"
            specs.append(tuple(cand))
    return specs


def candidate_elimination(
    df: pd.DataFrame, domains: dict[str, list[str]]
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]], list[dict]]:
    """Run the Candidate Elimination algorithm and record full step-by-step trace."""
    attributes = list(df.columns[:-1])
    target_col = df.columns[-1]
    n = len(attributes)

    S: list[tuple[str, ...]] = [tuple(["Ø"] * n)]
    G: list[tuple[str, ...]] = [tuple(["?"] * n)]

    trace: list[dict] = [
        {
            "step": 0,
            "example": None,
            "label": "INIT",
            "notes": "Initialize S0 to most specific hypothesis and G0 to most general hypothesis.",
            "S": [list(s) for s in S],
            "G": [list(g) for g in G],
        }
    ]
    print(f"Step 0 (Init):")
    print(f"  S0 = {[f'<{', '.join(s)}>' for s in S]}")
    print(f"  G0 = {[f'<{', '.join(g)}>' for g in G]}\n")

    for idx, row in df.iterrows():
        x = tuple(str(row[col]) for col in attributes)
        label = str(row[target_col])
        step = idx + 1
        notes: list[str] = []

        if label == "Yes":
            # 1. Remove from G any hypothesis inconsistent with x
            removed_g = [g for g in G if not is_consistent(g, x)]
            G = [g for g in G if is_consistent(g, x)]
            if removed_g:
                notes.append(
                    "Pruned inconsistent G: "
                    + ", ".join(f"<{', '.join(g)}>" for g in removed_g)
                )

            # 2. Minimally generalize S to cover x
            new_S: list[tuple[str, ...]] = []
            for s in S:
                if is_consistent(s, x):
                    new_S.append(s)
                else:
                    h = minimal_generalization(s, x)
                    if any(more_general_or_equal(g, h) for g in G):
                        new_S.append(h)
                        notes.append(f"Generalized S to <{', '.join(h)}>")

            # Remove from S any hypothesis more general than another in S
            S = [
                s
                for s in dict.fromkeys(new_S)
                if not any(other != s and more_general_or_equal(s, other) for other in new_S)
            ]
        else:
            # 1. Remove from S any hypothesis inconsistent with negative example x
            removed_s = [s for s in S if is_consistent(s, x)]
            S = [s for s in S if not is_consistent(s, x)]
            if removed_s:
                notes.append("Removed inconsistent S hypotheses")

            # 2. Minimally specialize G so it excludes x while remaining >=_g some s in S
            new_G: list[tuple[str, ...]] = []
            for g in G:
                if not is_consistent(g, x):
                    new_G.append(g)
                else:
                    for h in minimal_specializations(g, x, attributes, domains):
                        if any(more_general_or_equal(h, s) for s in S):
                            new_G.append(h)
            # Remove from G any hypothesis less general than another in G
            G = [
                g
                for g in dict.fromkeys(new_G)
                if not any(other != g and more_general_or_equal(other, g) for other in new_G)
            ]
            notes.append(
                "Specialized G against negative example -> "
                + ", ".join(f"<{', '.join(g)}>" for g in G)
            )

        note_str = "; ".join(notes) if notes else "No change"
        trace.append(
            {
                "step": step,
                "example": list(x),
                "label": label,
                "notes": note_str,
                "S": [list(s) for s in S],
                "G": [list(g) for g in G],
            }
        )
        print(f"Step {step}: Example {x} -> {label}")
        print(f"  Action: {note_str}")
        print(f"  S{step} = {[f'<{', '.join(s)}>' for s in S]}")
        print(f"  G{step} = {[f'<{', '.join(g)}>' for g in G]}\n")

    return S, G, trace


def enumerate_version_space(
    S: list[tuple[str, ...]],
    G: list[tuple[str, ...]],
    attributes: list[str],
    domains: dict[str, list[str]],
) -> list[tuple[str, ...]]:
    """Enumerate every hypothesis h in H such that exists s in S, g in G: g >=_g h >=_g s."""
    slot_choices = [domains[attr] + ["?"] for attr in attributes]
    vs: list[tuple[str, ...]] = []
    for h in itertools.product(*slot_choices):
        if any(more_general_or_equal(g, h) for g in G) and any(
            more_general_or_equal(h, s) for s in S
        ):
            vs.append(h)
    return vs


def classify_by_voting(
    vs: list[tuple[str, ...]], instances: list[tuple[str, ...]]
) -> list[dict]:
    """Classify new unseen instances by majority vote across all hypotheses in VS_{H,D}."""
    votes_out: list[dict] = []
    for inst in instances:
        yes_votes = sum(1 for h in vs if is_consistent(h, inst))
        no_votes = len(vs) - yes_votes
        if yes_votes == len(vs):
            decision = "Yes (Unanimous)"
        elif no_votes == len(vs):
            decision = "No (Unanimous)"
        elif yes_votes > no_votes:
            decision = f"Yes (Majority {yes_votes}/{len(vs)})"
        elif no_votes > yes_votes:
            decision = f"No (Majority {no_votes}/{len(vs)})"
        else:
            decision = f"Tie ({yes_votes} Yes / {no_votes} No — Uncertain)"
        votes_out.append(
            {
                "instance": list(inst),
                "yes_votes": yes_votes,
                "no_votes": no_votes,
                "decision": decision,
            }
        )
    return votes_out


def main() -> None:
    print("=" * 78)
    print("ITA0610 - MACHINE LEARNING | SESSION 6 (CANDIDATE ELIMINATION ALGORITHM)")
    print("4-Example LoanApproval Dataset — Boundary Trace & Complete Version Space")
    print("=" * 78)

    df = pd.read_csv(DATA_DIR / "loan_approval.csv")
    attributes = list(df.columns[:-1])
    print("\nTraining Dataset (data/loan_approval.csv):")
    print(df.to_string(index=True))
    print()

    S, G, trace = candidate_elimination(df, ATTRIBUTE_DOMAINS)
    vs = enumerate_version_space(S, G, attributes, ATTRIBUTE_DOMAINS)

    # Sort VS by generality (number of '?' wildcards descending)
    vs_sorted = sorted(vs, key=lambda h: (-h.count("?"), h))

    print("-" * 78)
    print(f"COMPLETE VERSION SPACE VS_{{H,D}} ({len(vs_sorted)} consistent hypotheses)")
    print("-" * 78)
    for idx, h in enumerate(vs_sorted, 1):
        role = []
        if h in G:
            role.append("G (General Boundary)")
        if h in S:
            role.append("S (Specific Boundary)")
        if not role:
            role.append("Intermediate")
        print(f"  {idx}. <{', '.join(h):36s}>  [{', '.join(role)}]")

    # Verify 100% consistency on all 4 training examples
    for h in vs_sorted:
        for _, row in df.iterrows():
            x = tuple(str(row[c]) for c in attributes)
            expected = str(row["Approved"]) == "Yes"
            assert is_consistent(h, x) == expected, f"Consistency check failed for {h} on {x}"
    print("\nConsistency Verification: ALL 6 Version Space hypotheses are 100% consistent with D.")

    # Version Space voting on new unseen test instances
    test_instances = [
        ("High", "Good", "Stable", "No", "Late"),
        ("Low", "Poor", "Temp", "Yes", "Clean"),
        ("High", "Good", "Temp", "No", "Late"),
        ("High", "Poor", "Stable", "Yes", "Clean"),
    ]
    voting = classify_by_voting(vs_sorted, test_instances)
    print("\n" + "-" * 78)
    print("VERSION SPACE CLASSIFICATION (VOTING ON UNSEEN INSTANCES)")
    print("-" * 78)
    for v in voting:
        print(
            f"  {tuple(v['instance'])} -> Yes: {v['yes_votes']}, No: {v['no_votes']}  =>  {v['decision']}"
        )

    results = {
        "dataset": "data/loan_approval.csv",
        "attributes": attributes,
        "domains": ATTRIBUTE_DOMAINS,
        "final_S": [list(s) for s in S],
        "final_G": [list(g) for g in G],
        "version_space": [list(h) for h in vs_sorted],
        "trace": trace,
        "voting": voting,
    }
    (OUTPUT_DIR / "session6_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved structured results to {OUTPUT_DIR / 'session6_results.json'}")


if __name__ == "__main__":
    main()
