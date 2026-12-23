"""
Version Spaces, Candidate-Elimination (S & G Boundaries), & Hypothesis Space Counting
ITA0610 - Machine Learning (Slot B - Session 4: Version Spaces)

Implements:
  1. Candidate-Elimination algorithm on EnjoySport to derive S and G boundaries
  2. In-class 'Inside or Outside' Version Space membership checker
  3. Exact hypothesis-space counting (distinct instances, syntactically distinct hypotheses,
     semantically distinct hypotheses) for EnjoySport and TWO new post-class attribute sets
"""

import json
import math
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def is_consistent(h, x, label):
    match = all(hi == "?" or hi == xi for hi, xi in zip(h, x))
    return match if label == "Yes" else not match


def more_general_or_equal(h1, h2):
    """Returns True if h1 is more general than or equal to h2."""
    for a, b in zip(h1, h2):
        if a == "?":
            continue
        if b == "Ø":
            continue
        if a != b:
            return False
    return True


def candidate_elimination(dataset, domains):
    n = len(domains)
    S = [["Ø"] * n]
    G = [["?"] * n]
    trace = [{"step": 0, "example": None, "label": None, "S": [list(s) for s in S], "G": [list(g) for g in G]}]

    for step, (x, label) in enumerate(dataset, 1):
        if label == "Yes":
            G = [g for g in G if is_consistent(g, x, "Yes")]
            new_S = []
            for s in S:
                if is_consistent(s, x, "Yes"):
                    new_S.append(s)
                else:
                    gen = [xi if si == "Ø" else (si if si == xi else "?") for si, xi in zip(s, x)]
                    if any(more_general_or_equal(g, gen) for g in G):
                        new_S.append(gen)
            # Remove any hypothesis in S more general than another in S
            S = [s for s in new_S if not any(s != s2 and more_general_or_equal(s, s2) for s2 in new_S)]
        else:
            S = [s for s in S if is_consistent(s, x, "No")]
            new_G = []
            for g in G:
                if is_consistent(g, x, "No"):
                    new_G.append(g)
                else:
                    for i in range(n):
                        if g[i] == "?":
                            for val in domains[i]:
                                if val != x[i]:
                                    spec = list(g)
                                    spec[i] = val
                                    if any(more_general_or_equal(spec, s) for s in S):
                                        new_G.append(spec)
            # Remove duplicates & any hypothesis in G more specific than another in G
            unique_G = []
            for g in new_G:
                if g not in unique_G:
                    unique_G.append(g)
            G = [g for g in unique_G if not any(g != g2 and more_general_or_equal(g2, g) for g2 in unique_G)]

        trace.append({"step": step, "example": x, "label": label, "S": [list(s) for s in S], "G": [list(g) for g in G]})
    return S, G, trace


def count_hypothesis_space(name, attr_domains: dict):
    """
    For attributes with domain sizes d_1, d_2, ..., d_n:
      - Distinct instances |X| = prod(d_i)
      - Syntactically distinct hypotheses |H_syn| = prod(d_i + 2)   [each slot: d_i values, '?', or 'Ø']
      - Semantically distinct hypotheses |H_sem| = 1 + prod(d_i + 1) [all hypotheses containing any 'Ø' map to empty concept]
    """
    sizes = [len(vals) for vals in attr_domains.values()]
    distinct_instances = math.prod(sizes)
    syntactically_distinct = math.prod(s + 2 for s in sizes)
    semantically_distinct = 1 + math.prod(s + 1 for s in sizes)
    return {
        "name": name,
        "attributes": {k: len(v) for k, v in attr_domains.items()},
        "domain_sizes": sizes,
        "distinct_instances": distinct_instances,
        "syntactically_distinct_hypotheses": syntactically_distinct,
        "semantically_distinct_hypotheses": semantically_distinct,
    }


if __name__ == "__main__":
    enjoysport_domains = [
        ["Sunny", "Cloudy", "Rainy"],
        ["Warm", "Cold"],
        ["Normal", "High"],
        ["Strong", "Weak"],
        ["Warm", "Cool"],
        ["Same", "Change"],
    ]
    enjoysport_data = [
        (["Sunny", "Warm", "Normal", "Strong", "Warm", "Same"], "Yes"),
        (["Sunny", "Warm", "High", "Strong", "Warm", "Same"], "Yes"),
        (["Rainy", "Cold", "High", "Strong", "Warm", "Change"], "No"),
        (["Sunny", "Warm", "High", "Strong", "Cool", "Change"], "Yes"),
    ]

    S, G, trace = candidate_elimination(enjoysport_data, enjoysport_domains)

    # In-class "Inside or Outside" decision sheet on candidate hypotheses for EnjoySport
    candidate_hypotheses = [
        ["Sunny", "Warm", "?", "Strong", "?", "?"],
        ["Sunny", "?", "?", "Strong", "?", "?"],
        ["Sunny", "Warm", "?", "?", "?", "?"],
        ["?", "Warm", "?", "Strong", "?", "?"],
        ["Sunny", "?", "?", "?", "?", "?"],
        ["?", "Warm", "?", "?", "?", "?"],
        ["?", "?", "?", "Strong", "?", "?"],
        ["Sunny", "Cold", "?", "Strong", "?", "?"],
        ["Sunny", "Warm", "High", "Strong", "?", "?"],
        ["?", "?", "?", "?", "?", "?"],
    ]

    decision_sheet = []
    for h in candidate_hypotheses:
        consistent_all = all(is_consistent(h, x, lbl) for x, lbl in enjoysport_data)
        bounded = any(more_general_or_equal(h, s) for s in S) and any(more_general_or_equal(g, h) for g in G)
        decision_sheet.append({
            "hypothesis": h,
            "in_version_space": consistent_all and bounded,
            "reason": "Consistent with all 4 examples (S <= h <= G)" if (consistent_all and bounded) else "Fails at least one training example",
        })

    # Hypothesis counting: Reference (EnjoySport) + TWO new Post-Class Attribute Sets
    counting_sets = [
        count_hypothesis_space(
            "Reference: EnjoySport (6 attributes)",
            {
                "Sky": ["Sunny", "Cloudy", "Rainy"],
                "AirTemp": ["Warm", "Cold"],
                "Humidity": ["Normal", "High"],
                "Wind": ["Strong", "Weak"],
                "Water": ["Warm", "Cool"],
                "Forecast": ["Same", "Change"],
            },
        ),
        count_hypothesis_space(
            "New Attribute Set 1: Hospital Triage Priority (4 attributes)",
            {
                "AgeGroup": ["Child", "Adult", "Senior"],
                "Fever": ["None", "Moderate", "High"],
                "OxygenSat": ["Normal", "Low"],
                "ChestPain": ["Yes", "No"],
            },
        ),
        count_hypothesis_space(
            "New Attribute Set 2: Student Internship Shortlisting (5 attributes)",
            {
                "CGPA_Band": ["High", "Medium", "Low"],
                "CodingTest": ["Pass", "Fail"],
                "Projects": ["0", "1-2", "3+"],
                "Communication": ["Strong", "Average"],
                "Availability": ["Immediate", "NextMonth"],
            },
        ),
    ]

    lines = [
        "=" * 82,
        "CANDIDATE-ELIMINATION BOUNDARIES (EnjoySport)",
        "=" * 82,
        f"Final Specific Boundary S: {S}",
        f"Final General Boundary  G: {G}",
        "",
        "=" * 82,
        "IN-CLASS DECISION SHEET: INSIDE OR OUTSIDE VERSION SPACE",
        "=" * 82,
    ]
    for d in decision_sheet:
        status = "INSIDE " if d["in_version_space"] else "OUTSIDE"
        lines.append(f"  [{status}] <{', '.join(d['hypothesis'])}>  -- {d['reason']}")

    lines.extend(["", "=" * 82, "HYPOTHESIS-SPACE COUNTING EXERCISE (Reference + 2 New Attribute Sets)", "=" * 82])
    for c in counting_sets:
        lines.append(f"\n{c['name']}")
        lines.append(f"  Attributes & sizes        : {c['attributes']}")
        lines.append(f"  Distinct instances |X|    : {c['distinct_instances']:,}")
        lines.append(f"  Syntactically distinct |H|: {c['syntactically_distinct_hypotheses']:,}")
        lines.append(f"  Semantically distinct  |H|: {c['semantically_distinct_hypotheses']:,}")

    output_txt = "\n".join(lines) + "\n"
    print(output_txt)

    with open(os.path.join(OUTPUT_DIR, "version_spaces_terminal_output.txt"), "w", encoding="utf-8") as f:
        f.write(output_txt)

    with open(os.path.join(OUTPUT_DIR, "version_spaces_results.json"), "w", encoding="utf-8") as f:
        json.dump({"S": S, "G": G, "trace": trace, "decision_sheet": decision_sheet, "counting_sets": counting_sets}, f, indent=2)
