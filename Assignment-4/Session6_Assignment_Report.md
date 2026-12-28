# ITA0610 – Machine Learning | Slot B – Session 6
## Candidate Elimination Algorithm, Version Space & Lab-2 Pseudocode

**Student:** N.Jashwanth Royal | **Register No:** 192424256  
**Faculty:** Samuel Rajesh Babu R | **Term:** HS1 Dec 2026 – Mar 2027 (UG)  
**Deliverables Covered:** Post-Class Assignment — (1) Candidate Elimination Trace on a New 4-Example Dataset (`LoanApproval`), (2) Complete Version Space Diagram, (3) Version Space Voting Verification, and (4) Lab-2 Pseudocode for Candidate Elimination.

---

## 1. New 4-Example Training Dataset (`LoanApproval`)

### Attribute Domains
| # | Attribute | Possible Values | Domain Size |
|---|---|---|---|
| 1 | `Income` | `{High, Low}` | 2 |
| 2 | `Credit` | `{Good, Poor}` | 2 |
| 3 | `Job` | `{Stable, Temp}` | 2 |
| 4 | `Collateral` | `{Yes, No}` | 2 |
| 5 | `History` | `{Clean, Late}` | 2 |
| **Target** | **`Approved`** | **`{Yes, No}`** | **Binary** |

### 4 Training Examples (`data/loan_approval.csv`)
| Example | Income | Credit | Job | Collateral | History | Approved |
|---|---|---|---|---|---|---|
| **1** | High | Good | Stable | Yes | Clean | **Yes** |
| **2** | High | Good | Stable | No | Clean | **Yes** |
| **3** | Low | Poor | Stable | No | Late | **No** |
| **4** | High | Good | Stable | Yes | Late | **Yes** |

---

## 2. Step-by-Step Candidate Elimination Trace (`S` and `G`)

| Step | Training Example | Class | Boundary Updates Performed | Specific Boundary `S` | General Boundary `G` |
|---|---|---|---|---|---|
| **0** | *(Initialization)* | — | Initialize `S0` to most specific and `G0` to most general | `{ <Ø, Ø, Ø, Ø, Ø> }` | `{ <?, ?, ?, ?, ?> }` |
| **1** | `(High, Good, Stable, Yes, Clean)` | **Yes** | Generalize `S0` to match Example 1; `G0` stays consistent | `{ <High, Good, Stable, Yes, Clean> }` | `{ <?, ?, ?, ?, ?> }` |
| **2** | `(High, Good, Stable, No, Clean)` | **Yes** | Generalize `Collateral` (`Yes → ?`) in `S1`; `G1` stays consistent | `{ <High, Good, Stable, ?, Clean> }` | `{ <?, ?, ?, ?, ?> }` |
| **3** | `(Low, Poor, Stable, No, Late)` | **No** | `S2` already rejects Ex3; minimally specialize `G2` against Ex3 while staying `>=_g S3` | `{ <High, Good, Stable, ?, Clean> }` | `{ <High, ?, ?, ?, ?>, <?, Good, ?, ?, ?>, <?, ?, ?, ?, Clean> }` |
| **4** | `(High, Good, Stable, Yes, Late)` | **Yes** | Prune `<?, ?, ?, ?, Clean>` from `G3` (inconsistent with `Late`); generalize `History` (`Clean → ?`) in `S3` | **`{ <High, Good, Stable, ?, ?> }`** | **`{ <High, ?, ?, ?, ?>, <?, Good, ?, ?, ?> }`** |

![Boundary Evolution](outputs/candidate_elimination_trace.png)

---

## 3. Final Version Space (`VS_{H,D}`) & Diagram

By the **Version Space Representation Theorem**, $VS_{H,D}$ contains all hypotheses $h \in H$ bounded between `S4` and `G4`:

1. **`<High, ?, ?, ?, ?>`** — *General Boundary (`G4`)*
2. **`<?, Good, ?, ?, ?>`** — *General Boundary (`G4`)*
3. **`<High, ?, Stable, ?, ?>`** — *Intermediate (below `G1`, above `S4`)*
4. **`<High, Good, ?, ?, ?>`** — *Intermediate (below `G1` & `G2`, above `S4`)*
5. **`<?, Good, Stable, ?, ?>`** — *Intermediate (below `G2`, above `S4`)*
6. **`<High, Good, Stable, ?, ?>`** — *Specific Boundary (`S4`)*

![Version Space Diagram](outputs/version_space_diagram.png)

---

## 4. Programmatic Verification & Version Space Voting

Verified via `candidate_elimination_lab2.py` (all 6 hypotheses are 100% consistent with all 4 training examples):

| Unseen Test Instance `(Income, Credit, Job, Collateral, History)` | Yes Votes | No Votes | Version Space Classification |
|---|---|---|---|
| `(High, Good, Stable, No, Late)` | 6 | 0 | **Yes (Unanimous)** |
| `(Low, Poor, Temp, Yes, Clean)` | 0 | 6 | **No (Unanimous)** |
| `(High, Good, Temp, No, Late)` | 3 | 3 | **Tie (3 Yes / 3 No — Uncertain)** |
| `(High, Poor, Stable, Yes, Clean)` | 2 | 4 | **No (Majority 4/6)** |

![Terminal Output](outputs/program_output_candidate_elim.png)

---

## 5. Pseudocode for Lab-2 (Candidate Elimination Algorithm)

```text
Algorithm Candidate-Elimination(D, Attributes, Domains):
1. Initialize the General boundary G to the set of maximally general hypotheses:
       G <- { <?, ?, ..., ?> }
2. Initialize the Specific boundary S to the set of maximally specific hypotheses:
       S <- { <Ø, Ø, ..., Ø> }
3. For each training example d = <x, c(x)> in D:
   3a. If d is a POSITIVE example (c(x) == 'Yes'):
       - Remove from G any hypothesis g that is inconsistent with d (i.e., g(x) != 'Yes').
       - For each hypothesis s in S that is not consistent with d:
           * Remove s from S.
           * Add to S all minimal generalizations h of s such that:
                 (i)  h is consistent with d, AND
                 (ii) some member g in G is more general than or equal to h (g >=_g h).
           * Remove from S any hypothesis that is more general than another hypothesis in S.
   3b. If d is a NEGATIVE example (c(x) == 'No'):
       - Remove from S any hypothesis s that is inconsistent with d (i.e., s(x) == 'Yes').
       - For each hypothesis g in G that is not consistent with d:
           * Remove g from G.
           * Add to G all minimal specializations h of g such that:
                 (i)  h is consistent with d (h(x) == 'No'), AND
                 (ii) h is more general than or equal to some member s in S (h >=_g s).
           * Remove from G any hypothesis that is less general than another hypothesis in G.
   3c. If S is empty or G is empty:
       - Report "Version Space collapsed (noisy/inconsistent data or target not in H)" and halt.
4. Return (S, G) representing the final Version Space:
       VS_{H,D} = { h in H | (exists s in S)(exists g in G) (g >=_g h >=_g s) }
```

---

## 6. Key Observations
1. **Simultaneous Bi-Directional Search:** Candidate Elimination shrinks the hypothesis space from both ends—positive examples generalize `S` and prune `G`, while negative examples specialize `G` and prune `S`.
2. **Positive-Example Pruning of `G`:** Example 4 (`History = Late -> Yes`) demonstrates how a positive example removes `<?, ?, ?, ?, Clean>` from `G3` because it fails to cover the new positive instance.
3. **Convergence & Partially Learned Concepts:** Even before `S` and `G` converge to a single hypothesis, the 6-hypothesis Version Space can classify unseen instances unanimously when all hypotheses agree (e.g., `(High, Good, Stable, No, Late) -> Yes`), or flag genuine ambiguity when votes split (`3 vs 3`).
4. **Effect of Noise:** If a single mislabelled example contradicts the remaining hypotheses, either `S` or `G` becomes empty (Version Space collapse), immediately signaling noise or an insufficient hypothesis language.
