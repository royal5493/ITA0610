# ITA0610 – Machine Learning | Slot B – Session 4
## Version Spaces, Candidate-Elimination & Hypothesis-Space Counting

**Faculty:** Samuel Rajesh Babu R | **Term:** HS1 Dec – Mar 2027 (UG)  
**Deliverables Covered:** In-Class Decision Sheet (*Inside or Outside Version Space*), Candidate-Elimination `S` & `G` Boundaries, Post-Class Hypothesis-Counting Exercise for Two New Attribute Sets, and Capstone Title & Team Proposal.

---

## 1. Version Space Boundaries (`S` and `G`) on `EnjoySport`

Using the **Version Space Representation Theorem**:
$$VS_{H,D} = \{ h \in H \mid (\exists s \in S)(\exists g \in G)\ (g \ge_g h \ge_g s) \}$$

Running Candidate-Elimination (`version_spaces_candidate_elim.py`) on the 4 `EnjoySport` training examples yields:
- **Specific Boundary `S`:** `{ <Sunny, Warm, ?, Strong, ?, ?> }`
- **General Boundary `G`:** `{ <Sunny, ?, ?, ?, ?, ?>, <?, Warm, ?, ?, ?, ?> }`
- **Complete Version Space (6 hypotheses):** Visualized in `outputs/version_space_boundaries_diagram.png`.

---

## 2. In-Class Activity: "Inside or Outside" Version Space Decision Sheet

| # | Candidate Hypothesis `h` | Inside `VS_{H,D}`? | Justification |
|---|---|---|---|
| 1 | `<Sunny, Warm, ?, Strong, ?, ?>` | **INSIDE** | Equals specific boundary `S`; consistent with all 4 examples. |
| 2 | `<Sunny, ?, ?, Strong, ?, ?>` | **INSIDE** | Strictly between `S` and `G_1 = <Sunny, ?, ?, ?, ?, ?>`. |
| 3 | `<Sunny, Warm, ?, ?, ?, ?>` | **INSIDE** | Strictly between `S` and both `G_1`, `G_2`. |
| 4 | `<?, Warm, ?, Strong, ?, ?>` | **INSIDE** | Strictly between `S` and `G_2 = <?, Warm, ?, ?, ?, ?>`. |
| 5 | `<Sunny, ?, ?, ?, ?, ?>` | **INSIDE** | Equals general boundary `G_1`; consistent with all 4 examples. |
| 6 | `<?, Warm, ?, ?, ?, ?>` | **INSIDE** | Equals general boundary `G_2`; consistent with all 4 examples. |
| 7 | `<?, ?, ?, Strong, ?, ?>` | **OUTSIDE** | Incorrectly classifies negative Example 3 `(Rainy, Cold, High, Strong, Warm, Change)` as `Yes`. |
| 8 | `<Sunny, Cold, ?, Strong, ?, ?>` | **OUTSIDE** | Fails positive Examples 1, 2, and 4 (`AirTemp = Warm`). |
| 9 | `<Sunny, Warm, High, Strong, ?, ?>` | **OUTSIDE** | Too specific; fails positive Example 1 (`Humidity = Normal`). |
| 10 | `<?, ?, ?, ?, ?, ?>` | **OUTSIDE** | Too general; misclassifies negative Example 3 as `Yes`. |

---

## 3. Post-Class Task 1: Hypothesis-Counting Exercise for Two New Attribute Sets

### Formulas (for $n$ attributes with domain sizes $d_1, d_2, \dots, d_n$)
- **Distinct Instances:** $|X| = \prod_{i=1}^{n} d_i$
- **Syntactically Distinct Hypotheses:** $|H_{\text{syn}}| = \prod_{i=1}^{n} (d_i + 2)$ *(each slot allows $d_i$ values, `?`, or `Ø`)*
- **Semantically Distinct Hypotheses:** $|H_{\text{sem}}| = 1 + \prod_{i=1}^{n} (d_i + 1)$ *(every hypothesis containing one or more `Ø` represents the same empty concept, counted once)*

### Reference Check: `EnjoySport` (6 attributes: `3, 2, 2, 2, 2, 2`)
- $|X| = 3 \times 2 \times 2 \times 2 \times 2 \times 2 = \mathbf{96}$
- $|H_{\text{syn}}| = 5 \times 4 \times 4 \times 4 \times 4 \times 4 = \mathbf{5,120}$
- $|H_{\text{sem}}| = 1 + (4 \times 3 \times 3 \times 3 \times 3 \times 3) = 1 + 972 = \mathbf{973}$

---

### New Attribute Set 1: **Hospital Triage Priority** (4 attributes)
- **Attributes & Values:**
  - `AgeGroup` $\in \{\text{Child, Adult, Senior}\}$ ($d_1 = 3$)
  - `Fever` $\in \{\text{None, Moderate, High}\}$ ($d_2 = 3$)
  - `OxygenSat` $\in \{\text{Normal, Low}\}$ ($d_3 = 2$)
  - `ChestPain` $\in \{\text{Yes, No}\}$ ($d_4 = 2$)
- **Calculations:**
  1. **Distinct Instances:** $|X| = 3 \times 3 \times 2 \times 2 = \mathbf{36}$
  2. **Syntactically Distinct Hypotheses:** $|H_{\text{syn}}| = (3+2)(3+2)(2+2)(2+2) = 5 \times 5 \times 4 \times 4 = \mathbf{400}$
  3. **Semantically Distinct Hypotheses:** $|H_{\text{sem}}| = 1 + (3+1)(3+1)(2+1)(2+1) = 1 + (4 \times 4 \times 3 \times 3) = 1 + 144 = \mathbf{145}$

---

### New Attribute Set 2: **Student Internship Shortlisting** (5 attributes)
- **Attributes & Values:**
  - `CGPA_Band` $\in \{\text{High, Medium, Low}\}$ ($d_1 = 3$)
  - `CodingTest` $\in \{\text{Pass, Fail}\}$ ($d_2 = 2$)
  - `Projects` $\in \{\text{0, 1-2, 3+}\}$ ($d_3 = 3$)
  - `Communication` $\in \{\text{Strong, Average}\}$ ($d_4 = 2$)
  - `Availability` $\in \{\text{Immediate, NextMonth}\}$ ($d_5 = 2$)
- **Calculations:**
  1. **Distinct Instances:** $|X| = 3 \times 2 \times 3 \times 2 \times 2 = \mathbf{72}$
  2. **Syntactically Distinct Hypotheses:** $|H_{\text{syn}}| = (3+2)(2+2)(3+2)(2+2)(2+2) = 5 \times 4 \times 5 \times 4 \times 4 = \mathbf{1,600}$
  3. **Semantically Distinct Hypotheses:** $|H_{\text{sem}}| = 1 + (3+1)(2+1)(3+1)(2+1)(2+1) = 1 + (4 \times 3 \times 4 \times 3 \times 3) = 1 + 432 = \mathbf{433}$

### Summary Table

| Attribute Set | # Attributes | Domain Sizes | Distinct Instances `|X|` | Syntactically Distinct `|H_syn|` | Semantically Distinct `|H_sem|` |
|---|---|---|---|---|---|
| Reference: `EnjoySport` | 6 | `3, 2, 2, 2, 2, 2` | 96 | 5,120 | 973 |
| **New Set 1: Hospital Triage Priority** | **4** | **`3, 3, 2, 2`** | **36** | **400** | **145** |
| **New Set 2: Internship Shortlisting** | **5** | **`3, 2, 3, 2, 2`** | **72** | **1,600** | **433** |

---

## 4. Post-Class Task 2: Capstone Title & Team Formation Proposal

> **Action for Student before VStudy Submission:** Replace the placeholder teammate names/register numbers below with your actual team members and confirm on the VStudy portal.

- **Proposed Capstone Title:** *Explainable Machine Learning Pipeline for Early Intrusion & Phishing Threat Detection in Campus/Hospital Networks*
- **Domain & ML Techniques:** Supervised classification (Decision Trees, Random Forest, SVM, Neural Networks) with feature-importance explainability on network/URL datasets.
- **Team Roster:**
  1. **Member 1 (Team Lead):** *[Your Name — Register Number]*
  2. **Member 2:** *[Teammate Name — Register Number]*
  3. **Member 3:** *[Teammate Name — Register Number]*

---

## 5. Evidence & Visual Outputs
- Version Space `S`/`G` Hasse Diagram: `outputs/version_space_boundaries_diagram.png`
- Hypothesis-Space Counting Bar Chart: `outputs/hypothesis_counting_chart.png`
- Runnable Notebook: `Session4_Version_Spaces.ipynb`
- Terminal Output Log: `outputs/version_spaces_terminal_output.txt`
