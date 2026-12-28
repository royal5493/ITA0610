# ITA0610 – Machine Learning | Slot B – Session 3
## Concept Learning & Find-S Algorithm

**Student:** N.Jashwanth Royal | **Register No:** 192424256  
**Faculty:** Samuel Rajesh Babu R | **Term:** HS1 Dec – Mar 2027 (UG)  
**Deliverables Covered:** Pre-Class (`EnjoySport` Attributes), In-Class (Hypothesis Ordering Diagram + `EnjoySport` Find-S Trace), and Post-Class (Find-S Trace on New Dataset, Two Limitations with Examples, and Python/Jupyter Lab-1 Environment Setup).

---

## 1. Pre-Class Task: Attributes & Values of the `EnjoySport` Dataset

| # | Attribute | Possible Values | Domain Size (`d_i`) |
|---|---|---|---|
| 1 | `Sky` | `{Sunny, Cloudy, Rainy}` | 3 |
| 2 | `AirTemp` | `{Warm, Cold}` | 2 |
| 3 | `Humidity` | `{Normal, High}` | 2 |
| 4 | `Wind` | `{Strong, Weak}` | 2 |
| 5 | `Water` | `{Warm, Cool}` | 2 |
| 6 | `Forecast` | `{Same, Change}` | 2 |
| **Target** | **`EnjoySport`** | **`{Yes, No}`** | **Binary** |

---

## 2. In-Class Activity: General-to-Specific Hypothesis Ordering

A hypothesis $h_j$ is **more general than or equal to** $h_k$ ($h_j \ge_g h_k$) iff every instance $x$ classified positive by $h_k$ is also classified positive by $h_j$.  
Ordering from **most general** to **most specific** (see visual DAG in `outputs/hypothesis_ordering_diagram.png`):

1. `h_top = <?, ?, ?, ?, ?, ?>` *(Most general — accepts all 96 instances)*
2. `h_1   = <Sunny, ?, ?, ?, ?, ?>` and `h_2 = <?, Warm, ?, ?, ?, ?>`
3. `h_3   = <Sunny, Warm, ?, ?, ?, ?>`
4. `h_4   = <Sunny, Warm, ?, Strong, ?, ?>`
5. `h_5   = <Sunny, Warm, Normal, Strong, Warm, Same>` *(Matches 1 instance)*
6. `h_bot = <Ø, Ø, Ø, Ø, Ø, Ø>` *(Most specific — accepts 0 instances)*

---

## 3. In-Class Problem Solving: Find-S Trace on `EnjoySport`

| Step | Training Example `(Sky, AirTemp, Humidity, Wind, Water, Forecast)` | Target | Action Taken | Resulting Hypothesis `h` |
|---|---|---|---|---|
| **0** | *(Initialization)* | — | Initialize to most specific hypothesis | `<Ø, Ø, Ø, Ø, Ø, Ø>` |
| **1** | `(Sunny, Warm, Normal, Strong, Warm, Same)` | **Yes** | Replace `Ø` with example values | `<Sunny, Warm, Normal, Strong, Warm, Same>` |
| **2** | `(Sunny, Warm, High, Strong, Warm, Same)` | **Yes** | `Humidity` differs (`Normal` vs `High`) → `?` | `<Sunny, Warm, ?, Strong, Warm, Same>` |
| **3** | `(Rainy, Cold, High, Strong, Warm, Change)` | **No** | Negative example → **ignored by Find-S** | `<Sunny, Warm, ?, Strong, Warm, Same>` |
| **4** | `(Sunny, Warm, High, Strong, Cool, Change)` | **Yes** | `Water` & `Forecast` differ → `?` | **`<Sunny, Warm, ?, Strong, ?, ?>`** |

---

## 4. Post-Class Task 1: Find-S Trace on Additional Dataset (`OutdoorCricket`)

*(Note: Because no external dataset file was attached on the VStudy portal for Session 3, this trace is demonstrated on a 6-example, 5-attribute `OutdoorCricket` dataset and programmatically verified in `find_s_algorithm.py` and `Lab1_FindS_Concept_Learning.ipynb`.)*

**Attributes:** `Weather ∈ {Clear, Overcast, Rain}`, `Temperature ∈ {Mild, Hot, Cool}`, `Wind ∈ {Calm, Breezy}`, `DayType ∈ {Weekend, Weekday}`, `Ground ∈ {Dry, Wet}`.

| Step | Example `(Weather, Temp, Wind, DayType, Ground)` | Target (`Play`) | Action Taken | Resulting Hypothesis `h` |
|---|---|---|---|---|
| **0** | *(Initial)* | — | Initialize to most specific hypothesis | `<Ø, Ø, Ø, Ø, Ø>` |
| **1** | `(Clear, Mild, Calm, Weekend, Dry)` | **Yes** | Replace `Ø` with positive example | `<Clear, Mild, Calm, Weekend, Dry>` |
| **2** | `(Clear, Hot, Calm, Weekend, Dry)` | **Yes** | `Temperature` differs (`Mild` vs `Hot`) → `?` | `<Clear, ?, Calm, Weekend, Dry>` |
| **3** | `(Rain, Cool, Breezy, Weekday, Wet)` | **No** | Negative example → ignored | `<Clear, ?, Calm, Weekend, Dry>` |
| **4** | `(Clear, Mild, Breezy, Weekend, Dry)` | **Yes** | `Wind` differs (`Calm` vs `Breezy`) → `?` | `<Clear, ?, ?, Weekend, Dry>` |
| **5** | `(Overcast, Mild, Calm, Weekday, Wet)` | **No** | Negative example → ignored | `<Clear, ?, ?, Weekend, Dry>` |
| **6** | `(Clear, Hot, Breezy, Weekend, Dry)` | **Yes** | Already consistent (no change) | **`<Clear, ?, ?, Weekend, Dry>`** |

---

## 5. Post-Class Task 2: Two Key Limitations of Find-S (with Concrete Examples)

### Limitation 1: Cannot Determine Whether It Has Converged to the Unique Target Concept (Ignores Negative Examples)
- **Explanation:** Find-S outputs only a single hypothesis—the **most specific** consistent hypothesis—and completely ignores negative examples. It cannot tell whether other, more general hypotheses are equally consistent with the training data.
- **Concrete Example:** After the 4 `EnjoySport` training examples, Find-S returns `h = <Sunny, Warm, ?, Strong, ?, ?>`. However, `<Sunny, ?, ?, ?, ?, ?>` and `<?, Warm, ?, ?, ?, ?>` are **also 100% consistent** with all 4 examples! If a new day is `(Sunny, Warm, Normal, Weak, Warm, Same)`, Find-S predicts **No**, whereas `<Sunny, Warm, ?, ?, ?, ?>` predicts **Yes**—Find-S gives no indication of this ambiguity.

### Limitation 2: Highly Sensitive to Noisy or Mislabelled Training Data (Cannot Backtrack)
- **Explanation:** Because Find-S assumes noise-free training data and never checks negative examples, a single mislabelled positive example permanently over-generalizes the hypothesis, and a mislabelled negative example is never detected as an inconsistency.
- **Concrete Example:** Suppose Example 5 in `EnjoySport` is a noisy/mislabelled positive example: `(Rainy, Cold, High, Weak, Cool, Change) -> Yes`. Find-S immediately generalizes every differing attribute to `?`, collapsing the hypothesis to `<?, ?, ?, ?, ?, ?>` (predicting `Yes` for every possible day, including Example 3 which was labeled `No`!).

---

## 6. Post-Class Task 3: Python & Jupyter Environment Setup (Lab-1)
- **Python Version:** `Python 3.12.8`
- **Jupyter / Notebook Packages:** `jupyter`, `nbformat`, `matplotlib`, `networkx`, `pillow` installed and verified.
- **Runnable Lab-1 Notebook:** `Lab1_FindS_Concept_Learning.ipynb` (executed with all outputs preserved).
- **Verification Screenshots:** `outputs/python_jupyter_setup_screenshot.png`, `outputs/finds_trace_diagram.png`, `outputs/hypothesis_ordering_diagram.png`.
