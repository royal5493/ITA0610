# ITA0610 – Machine Learning | Slot B – Session 7 (Lab Session 2)
## Candidate Elimination Algorithm, Version Space Classification, Debugging & Unseen-Instance Extension

**Student:** N.Jashwanth Royal | **Register No:** 192424256  
**Faculty:** Samuel Rajesh Babu R | **Term:** HS1 Dec 2026 – Mar 2027 (UG)  
**Deliverables Covered:** Pre-Lab Pseudocode (`S` and `G` updates), EnjoySport CSV Dataset, Candidate Elimination Implementation & Trace, Version Space Enumeration & Unseen-Instance Classification, Debugging Exercise (Fixing `G`-Set Pruning), Output Screenshots, Observations, and After-Class Extension (3 Additional Unseen Instances with `'uncertain'` Justifications).

---

## 1. Aim
1. Write pseudocode for updating the **Specific (`S`)** and **General (`G`)** boundary sets in the Candidate Elimination algorithm.
2. Implement the **Candidate Elimination algorithm** in Python for a CSV dataset (`data/enjoysport.csv`) and display `S` and `G` after every training example.
3. Enumerate the learned **Version Space** $VS_{H,D}$ and use it to classify unseen instances as **positive**, **negative**, or **uncertain**.
4. **Debugging Exercise:** Fix a faulty implementation in which `G` retains hypotheses that are **not more general than any member of `S`**.
5. **After-Class Extension:** Classify **3 additional unseen instances** using the learned Version Space and justify every `'uncertain'` classification.

---

## 2. Pre-Lab Task: Candidate Elimination Pseudocode (`S` and `G` Updates)

```text
Algorithm Candidate-Elimination(D, H):
1. Initialize:
       G <- { <?, ?, ..., ?> }    // Most general hypothesis in H
       S <- { <Ø, Ø, ..., Ø> }    // Most specific hypothesis in H

2. For each training example <x, c(x)> in D:
   If c(x) == Positive ('Yes'):
       a) Remove from G any hypothesis g inconsistent with x.
       b) For each hypothesis s in S inconsistent with x:
            - Remove s from S.
            - Add to S all minimal generalizations h of s such that:
                (i)  h is consistent with x, AND
                (ii) some member of G is more general than h.
            - Remove from S any hypothesis more general than another in S.
       c) Prune G so every g in G is more general than at least one s in S.

   Else (c(x) == Negative ('No')):
       a) Remove from S any hypothesis s consistent with x.
       b) For each hypothesis g in G consistent with x:
            - Remove g from G.
            - Add to G all minimal specializations h of g such that:
                (i)  h is consistent with x (does not cover x), AND
                (ii) h is more general than at least one member of S.
            - Remove from G any hypothesis less general than another in G.

3. Return (S, G)
```

---

## 3. Environment & Dataset

- **Environment:** Python `3.12.8` with `NumPy`, `Pandas`, and `Matplotlib`
- **Executable Script:** `lab2_candidate_elimination.py`
- **Dataset (`data/enjoysport.csv`):**

| # | Sky | AirTemp | Humidity | Wind | Water | Forecast | EnjoySport |
|---|---|---|---|---|---|---|---|
| 1 | Sunny | Warm | Normal | Strong | Warm | Same | **Yes** |
| 2 | Sunny | Warm | High | Strong | Warm | Same | **Yes** |
| 3 | Rainy | Cold | High | Strong | Warm | Change | **No** |
| 4 | Sunny | Warm | High | Strong | Cool | Change | **Yes** |

---

## 4. Step-by-Step Candidate Elimination Trace

| Step | Training Example | Label | Specific Boundary `S` | General Boundary `G` |
|---|---|---|---|---|
| 0 | Initialization | Init | `{ <Ø, Ø, Ø, Ø, Ø, Ø> }` | `{ <?, ?, ?, ?, ?, ?> }` |
| 1 | `<Sunny, Warm, Normal, Strong, Warm, Same>` | **Yes** | `{ <Sunny, Warm, Normal, Strong, Warm, Same> }` | `{ <?, ?, ?, ?, ?, ?> }` |
| 2 | `<Sunny, Warm, High, Strong, Warm, Same>` | **Yes** | `{ <Sunny, Warm, ?, Strong, Warm, Same> }` | `{ <?, ?, ?, ?, ?, ?> }` |
| 3 | `<Rainy, Cold, High, Strong, Warm, Change>` | **No** | `{ <Sunny, Warm, ?, Strong, Warm, Same> }` | `{ <Sunny, ?, ?, ?, ?, ?>, <?, Warm, ?, ?, ?, ?>, <?, ?, ?, ?, ?, Same> }` |
| 4 | `<Sunny, Warm, High, Strong, Cool, Change>` | **Yes** | `{ <Sunny, Warm, ?, Strong, ?, ?> }` | `{ <Sunny, ?, ?, ?, ?, ?>, <?, Warm, ?, ?, ?, ?> }` |

### Learned Version Space $VS_{H,D}$ (6 Consistent Hypotheses)
1. `H1: <?, Warm, ?, ?, ?, ?>` *(G)*
2. `H2: <?, Warm, ?, Strong, ?, ?>`
3. `H3: <Sunny, ?, ?, ?, ?, ?>` *(G)*
4. `H4: <Sunny, ?, ?, Strong, ?, ?>`
5. `H5: <Sunny, Warm, ?, ?, ?, ?>`
6. `H6: <Sunny, Warm, ?, Strong, ?, ?>` *(S)*

![Candidate Elimination Trace and Version Space Lattice](outputs/candidate_elimination_trace.png)

---

## 5. In-Class Unseen Instance Classification

| ID | Unseen Instance | Positive Votes | Negative Votes | Verdict |
|---|---|---|---|---|
| U1 | `<Sunny, Warm, Normal, Strong, Cool, Change>` | 6 / 6 | 0 / 6 | **POSITIVE** |
| U2 | `<Rainy, Cold, Normal, Weak, Warm, Same>` | 0 / 6 | 6 / 6 | **NEGATIVE** |
| U3 | `<Sunny, Warm, Normal, Weak, Warm, Same>` | 3 / 6 | 3 / 6 | **UNCERTAIN** |

![Program Output: Candidate Elimination & Version Space](outputs/program_output_candidate_elim.png)

---

## 6. Debugging Exercise: Fixing `G`-Set Retaining Invalid Hypotheses

### Root Cause of the Bug
When specializing a hypothesis `g` in `G` for a negative example (Example 3: `<Rainy, Cold, High, Strong, Warm, Change>`), minimal specialization generates candidate hypotheses across every attribute domain—including `<?, ?, ?, ?, Cool, ?>` (since `Water = Warm` in Example 3). Without checking `any(more_general(h, s) for s in S)`, `<?, ?, ?, ?, Cool, ?>` is retained in `G` even though it is **not more general** than `S = <Sunny, Warm, ?, Strong, Warm, Same>` (which requires `Water = Warm`) and remains in `G` after Example 4 (`Water = Cool`), corrupting the Version Space boundary.

### Fix Applied
Enforce the boundary invariant during negative-example specialization and positive-example updates:
```python
if any(more_general(h, s) for s in S):
    new_G.append(h)
```
- **Buggy Final `G` (3 hypotheses):** `<Sunny, ?, ?, ?, ?, ?>`, `<?, Warm, ?, ?, ?, ?>`, **`<?, ?, ?, ?, Cool, ?>` (SPURIOUS — not $\ge_g S$)**
- **Fixed Final `G` (2 hypotheses):** `<Sunny, ?, ?, ?, ?, ?>`, `<?, Warm, ?, ?, ?, ?>`

![Program Output: Debugging Exercise](outputs/program_output_debugging.png)

---

## 7. After-Class Extension: 3 Additional Unseen Instances & Justifications

| ID | Unseen Instance | Pos Votes | Neg Votes | Verdict |
|---|---|---|---|---|
| **E1** | `<Sunny, Warm, High, Weak, Cool, Change>` | 3 / 6 | 3 / 6 | **UNCERTAIN** |
| **E2** | `<Sunny, Cold, Normal, Strong, Warm, Same>` | 2 / 6 | 4 / 6 | **UNCERTAIN** |
| **E3** | `<Sunny, Warm, Normal, Strong, Warm, Change>` | 6 / 6 | 0 / 6 | **POSITIVE** |

### Justification for Each `'uncertain'` Case
1. **E1 = `<Sunny, Warm, High, Weak, Cool, Change>` → `UNCERTAIN` (3 Positive / 3 Negative):**
   - **Why uncertain:** The training data only contained `Wind = Strong` for all positive examples, so the Version Space has not yet determined whether `Wind = Strong` is a necessary condition.
   - **Hypotheses predicting Positive (3):** `<?, Warm, ?, ?, ?, ?>`, `<Sunny, ?, ?, ?, ?, ?>`, `<Sunny, Warm, ?, ?, ?, ?>` (all have `Wind = ?`).
   - **Hypotheses predicting Negative (3):** `<?, Warm, ?, Strong, ?, ?>`, `<Sunny, ?, ?, Strong, ?, ?>`, `<Sunny, Warm, ?, Strong, ?, ?>` (all require `Wind = Strong`, which conflicts with `Wind = Weak`).
   - Because the Version Space splits 50/50, no unanimous classification is possible; querying the true label of E1 would halve the Version Space.

2. **E2 = `<Sunny, Cold, Normal, Strong, Warm, Same>` → `UNCERTAIN` (2 Positive / 4 Negative):**
   - **Why uncertain:** In the training data, `Sky = Sunny` and `AirTemp = Warm` always co-occurred in positive examples, so the Version Space cannot yet distinguish whether `Sky = Sunny` alone is sufficient or whether `AirTemp = Warm` is also required.
   - **Hypotheses predicting Positive (2):** `<Sunny, ?, ?, ?, ?, ?>`, `<Sunny, ?, ?, Strong, ?, ?>` (require `Sky = Sunny`, allow `AirTemp = ?`).
   - **Hypotheses predicting Negative (4):** `<?, Warm, ?, ?, ?, ?>`, `<?, Warm, ?, Strong, ?, ?>`, `<Sunny, Warm, ?, ?, ?, ?>`, `<Sunny, Warm, ?, Strong, ?, ?>` (all require `AirTemp = Warm`, which conflicts with `AirTemp = Cold`).
   - Because consistent hypotheses disagree (2 vs. 4), the instance must be classified as **uncertain**.

3. **E3 = `<Sunny, Warm, Normal, Strong, Warm, Change>` → `POSITIVE` (6 Positive / 0 Negative):**
   - Matches `S = <Sunny, Warm, ?, Strong, ?, ?>`, and since every hypothesis in $VS_{H,D}$ is at least as general as `S`, all 6 hypotheses unanimously classify E3 as **positive**.

![Program Output: After-Class Extension](outputs/program_output_extension.png)

---

## 8. Observations & Result
- **Observations:**
  1. Candidate Elimination maintains both the most specific (`S`) and most general (`G`) boundaries, bounding all 6 hypotheses consistent with `enjoysport.csv`.
  2. Unlike Find-S (which returns only `S`), the Version Space identifies **ambiguous regions** where consistent hypotheses disagree (`uncertain` classifications).
  3. Omitting the `more_general(h, s)` pruning check allows spurious hypotheses (`<?, ?, ?, ?, Cool, ?>`) to persist in `G`.
- **Result:** The Candidate Elimination algorithm was implemented, debugged, and verified on `enjoysport.csv`. All 6 Version Space hypotheses were enumerated, and both in-class and 3 additional after-class unseen instances were classified with full justifications for every `'uncertain'` case.
