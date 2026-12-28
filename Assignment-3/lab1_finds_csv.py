"""
ITA0610 - Machine Learning | Session 5 (Lab Session 1)
Python Environment Setup, CSV Dataset Loading, Find-S Algorithm,
Debugging Negative-Example Generalization, and Second-CSV Extension.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_and_inspect_csv(csv_path: Path) -> tuple[pd.DataFrame, list[str], str]:
    """Load a CSV dataset and display its attributes, instances, and class labels."""
    df = pd.read_csv(csv_path)
    attributes = list(df.columns[:-1])
    target_col = df.columns[-1]

    print(f"Dataset File      : {csv_path.name}")
    print(f"Total Instances   : {len(df)}")
    print(f"Feature Attributes: {attributes} ({len(attributes)} attributes)")
    print(f"Target Class Col  : {target_col}")
    print(f"Class Distribution: {df[target_col].value_counts().to_dict()}")
    print("\nTraining Instances:")
    print(df.to_string(index=True))
    print()
    return df, attributes, target_col


def find_s(df: pd.DataFrame, positive_label: str = "Yes") -> tuple[list[str], list[dict]]:
    """
    Standard Find-S algorithm:
    - Initializes h to the most specific hypothesis <Ø, Ø, ..., Ø>
    - Updates h ONLY on positive training examples
    - Prints the hypothesis after every positive example
    """
    attributes = list(df.columns[:-1])
    target_col = df.columns[-1]
    n_attrs = len(attributes)

    hypothesis = ["Ø"] * n_attrs
    trace: list[dict] = [
        {
            "step": 0,
            "example": None,
            "label": "INIT",
            "action": "Initialize to most specific hypothesis",
            "hypothesis": list(hypothesis),
        }
    ]
    print(f"Initial Hypothesis h0: <{', '.join(hypothesis)}>")

    pos_count = 0
    for idx, row in df.iterrows():
        instance = [str(row[col]) for col in attributes]
        label = str(row[target_col])
        step = idx + 1

        if label == positive_label:
            pos_count += 1
            if hypothesis[0] == "Ø":
                hypothesis = list(instance)
                action = "First positive example -> replace Ø with attribute values"
            else:
                changed = []
                for i in range(n_attrs):
                    if hypothesis[i] != "?" and hypothesis[i] != instance[i]:
                        changed.append(f"{attributes[i]}({hypothesis[i]}->{instance[i]})")
                        hypothesis[i] = "?"
                action = (
                    f"Generalized {', '.join(changed)} to '?'"
                    if changed
                    else "Already consistent (no change)"
                )
            print(
                f"Step {step} [Positive #{pos_count}] {tuple(instance)} -> {label}\n"
                f"    Action    : {action}\n"
                f"    Hypothesis: <{', '.join(hypothesis)}>"
            )
        else:
            action = "Negative example -> ignored by Find-S"
            print(
                f"Step {step} [Negative]    {tuple(instance)} -> {label}\n"
                f"    Action    : {action}\n"
                f"    Hypothesis: <{', '.join(hypothesis)}> (unchanged)"
            )

        trace.append(
            {
                "step": step,
                "example": instance,
                "label": label,
                "action": action,
                "hypothesis": list(hypothesis),
            }
        )

    print(f"\nFinal Maximally Specific Hypothesis: <{', '.join(hypothesis)}>\n")
    return hypothesis, trace


def find_s_buggy(df: pd.DataFrame) -> tuple[list[str], list[dict]]:
    """
    Buggy Find-S implementation (In-Class Debugging Exercise):
    BUG: Does NOT check whether the class label is positive ('Yes'),
    causing it to erroneously generalize on negative ('No') examples!
    """
    attributes = list(df.columns[:-1])
    target_col = df.columns[-1]
    n_attrs = len(attributes)

    hypothesis = ["Ø"] * n_attrs
    trace: list[dict] = []

    for idx, row in df.iterrows():
        instance = [str(row[col]) for col in attributes]
        label = str(row[target_col])
        step = idx + 1

        # BUG: Missing `if label == "Yes":` guard!
        if hypothesis[0] == "Ø":
            hypothesis = list(instance)
        else:
            for i in range(n_attrs):
                if hypothesis[i] != instance[i]:
                    hypothesis[i] = "?"

        trace.append(
            {
                "step": step,
                "example": instance,
                "label": label,
                "hypothesis": list(hypothesis),
            }
        )
        print(
            f"Step {step} {tuple(instance)} -> {label}  |  "
            f"Buggy h = <{', '.join(hypothesis)}>"
        )

    print(f"\n[BUGGY] Final Hypothesis: <{', '.join(hypothesis)}>")
    print(
        "  -> ERROR: Over-generalized because negative Example 3 "
        "(Rainy, Cold, ..., No) was not filtered out!\n"
    )
    return hypothesis, trace


def main() -> None:
    print("=" * 78)
    print("ITA0610 - MACHINE LEARNING | SESSION 5 (LAB SESSION 1)")
    print("Python Environment Setup, CSV Loading & Find-S Algorithm")
    print("=" * 78)
    print(f"NumPy Version : {np.__version__}")
    print(f"Pandas Version: {pd.__version__}\n")

    # Part 1 & 2: Primary CSV Dataset (EnjoySport)
    print("-" * 78)
    print("PART 1 & 2: LOAD PRIMARY CSV (enjoysport.csv) AND RUN FIND-S")
    print("-" * 78)
    df1, attrs1, target1 = load_and_inspect_csv(DATA_DIR / "enjoysport.csv")
    h1, trace1 = find_s(df1, positive_label="Yes")

    # Part 3: Debugging Exercise
    print("-" * 78)
    print("PART 3: DEBUGGING EXERCISE — BUGGY vs FIXED FIND-S")
    print("-" * 78)
    print("Running BUGGY Find-S (missing class label check):")
    h_buggy, trace_buggy = find_s_buggy(df1)
    print("Comparison:")
    print(f"  Buggy Find-S Output : <{', '.join(h_buggy)}>  (WRONG - generalized on 'No')")
    print(f"  Fixed Find-S Output : <{', '.join(h1)}>  (CORRECT - ignores 'No')\n")

    # Part 4: Extension — Second CSV Dataset (StudentPlacement)
    print("-" * 78)
    print("PART 4 (EXTENSION): RUN FIND-S ON SECOND CSV (student_placement.csv)")
    print("-" * 78)
    df2, attrs2, target2 = load_and_inspect_csv(DATA_DIR / "student_placement.csv")
    h2, trace2 = find_s(df2, positive_label="Yes")

    results = {
        "primary_dataset": {
            "file": "data/enjoysport.csv",
            "attributes": attrs1,
            "target": target1,
            "num_instances": len(df1),
            "final_hypothesis": h1,
            "trace": trace1,
        },
        "debugging_exercise": {
            "buggy_final_hypothesis": h_buggy,
            "fixed_final_hypothesis": h1,
            "buggy_trace": trace_buggy,
        },
        "extension_dataset": {
            "file": "data/student_placement.csv",
            "attributes": attrs2,
            "target": target2,
            "num_instances": len(df2),
            "final_hypothesis": h2,
            "trace": trace2,
        },
    }
    (OUTPUT_DIR / "session5_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved structured results to {OUTPUT_DIR / 'session5_results.json'}")


if __name__ == "__main__":
    main()
