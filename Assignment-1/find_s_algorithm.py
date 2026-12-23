"""
Find-S Algorithm Implementation & Trace Generator
ITA0610 - Machine Learning (Slot B - Session 3: Concept Learning)

Implements Tom Mitchell's Find-S algorithm and traces it step-by-step on:
  1. Classic EnjoySport dataset (4 examples, 6 attributes)
  2. Additional Post-Class Dataset: MedicalTriageAlert / OutdoorEvent (6 examples, 5 attributes)
  3. Demonstrates two key limitations of Find-S with concrete worked examples
"""

import json
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


ENJOY_SPORT_ATTRIBUTES = {
    "Sky": ["Sunny", "Cloudy", "Rainy"],
    "AirTemp": ["Warm", "Cold"],
    "Humidity": ["Normal", "High"],
    "Wind": ["Strong", "Weak"],
    "Water": ["Warm", "Cool"],
    "Forecast": ["Same", "Change"],
}

ENJOY_SPORT_DATA = [
    (["Sunny", "Warm", "Normal", "Strong", "Warm", "Same"], "Yes"),
    (["Sunny", "Warm", "High", "Strong", "Warm", "Same"], "Yes"),
    (["Rainy", "Cold", "High", "Strong", "Warm", "Change"], "No"),
    (["Sunny", "Warm", "High", "Strong", "Cool", "Change"], "Yes"),
]

# Post-class dataset (6 examples, 5 attributes) — "ApproveLoan" / "SmartClinicPriority"
POST_CLASS_ATTRIBUTES = {
    "Weather": ["Clear", "Overcast", "Rain"],
    "Temperature": ["Mild", "Hot", "Cool"],
    "Wind": ["Calm", "Breezy"],
    "DayType": ["Weekend", "Weekday"],
    "Ground": ["Dry", "Wet"],
}

POST_CLASS_DATA = [
    (["Clear", "Mild", "Calm", "Weekend", "Dry"], "Yes"),
    (["Clear", "Hot", "Calm", "Weekend", "Dry"], "Yes"),
    (["Rain", "Cool", "Breezy", "Weekday", "Wet"], "No"),
    (["Clear", "Mild", "Breezy", "Weekend", "Dry"], "Yes"),
    (["Overcast", "Mild", "Calm", "Weekday", "Wet"], "No"),
    (["Clear", "Hot", "Breezy", "Weekend", "Dry"], "Yes"),
]


def find_s_trace(dataset, n_attrs):
    """Run Find-S and return step-by-step hypothesis trace."""
    h = ["Ø"] * n_attrs
    steps = [{"step": 0, "example": None, "label": None, "action": "Initialize to most specific hypothesis h0", "hypothesis": list(h)}]

    for idx, (x, label) in enumerate(dataset, 1):
        if label == "Yes":
            if h[0] == "Ø":
                h = list(x)
                action = "Positive example: replace Ø with attribute values"
            else:
                changed = []
                for i in range(n_attrs):
                    if h[i] != "?" and h[i] != x[i]:
                        h[i] = "?"
                        changed.append(i)
                action = f"Positive example: generalize attribute index(es) {changed} to '?'" if changed else "Positive example: already consistent (no change)"
        else:
            action = "Negative example: ignored by Find-S (no change)"
        steps.append({"step": idx, "example": x, "label": label, "action": action, "hypothesis": list(h)})
    return h, steps


def format_trace(title, attr_names, steps):
    lines = [
        "=" * 82,
        title,
        f"Attributes: {', '.join(attr_names)}",
        "=" * 82,
    ]
    for s in steps:
        ex_str = "Initial" if s["example"] is None else f"{s['example']} -> {s['label']}"
        h_str = "<" + ", ".join(s["hypothesis"]) + ">"
        lines.append(f"Step {s['step']}: {ex_str}")
        lines.append(f"   Action     : {s['action']}")
        lines.append(f"   Hypothesis : {h_str}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    h_es, steps_es = find_s_trace(ENJOY_SPORT_DATA, len(ENJOY_SPORT_ATTRIBUTES))
    h_pc, steps_pc = find_s_trace(POST_CLASS_DATA, len(POST_CLASS_ATTRIBUTES))

    txt = (
        format_trace("TRACE 1: Find-S on EnjoySport Dataset (In-Class)", list(ENJOY_SPORT_ATTRIBUTES.keys()), steps_es)
        + format_trace("TRACE 2: Find-S on Post-Class OutdoorCricket Dataset", list(POST_CLASS_ATTRIBUTES.keys()), steps_pc)
    )
    print(txt)

    with open(os.path.join(OUTPUT_DIR, "find_s_terminal_output.txt"), "w", encoding="utf-8") as f:
        f.write(txt)

    with open(os.path.join(OUTPUT_DIR, "find_s_results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "enjoysport": {"attributes": ENJOY_SPORT_ATTRIBUTES, "final_hypothesis": h_es, "steps": steps_es},
                "post_class": {"attributes": POST_CLASS_ATTRIBUTES, "final_hypothesis": h_pc, "steps": steps_pc},
            },
            f,
            indent=2,
        )
