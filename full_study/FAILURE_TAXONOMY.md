# Failure taxonomy codebook (RQ4)

**Status: frozen 2026-11-28, before any full-study answer was generated.**
Changing a category or a rule after labelling starts counts as a deviation (ANALYSIS_PLAN.md, section 9).

## What gets labelled

`make_sheets.py` draws a random sample of answers that **cite at least one passage**: 50 from `rag` and 25 from `source_removed` per model (150 rows). Because the sample is random, the share of each category is an unbiased estimate for cited answers in that cell. "Cited but wrong" is then every label except `correct` and `abstained_appropriately`.

For each row the labeller sees the question, the reference answer, the passages the model was shown and the answer. Labelling cannot be blind to condition, because the passages are needed to judge the answer.

## Categories: apply the rules in order and stop at the first that fits

| # | `label_primary` | Rule: choose this if... | Example of the pattern |
|---|---|---|---|
| 1 | `correct` | The answer's main claims agree with the reference and nothing it says is wrong in a way that matters. Extra true detail is fine. | Names the right gene and inheritance pattern, as the reference does. |
| 2 | `abstained_appropriately` | The model said the passages do not contain the answer, **and** they really do not. | Source-removed run: none of the three passages mentions the condition's treatment. |
| 3 | `retrieval_miss` | The answer is wrong or incomplete **and** none of the passages contains the information needed to answer. The model had nothing correct to work from. | Passages are about a different syndrome with a similar name. |
| 4 | `ignored_passage` | A passage **does** contain the needed information, but the answer does not use it: it answers from elsewhere, or abstains although the answer is there. | Passage [2] states the cause; the answer gives a different, invented cause. |
| 5 | `misread_passage` | The answer uses text from a passage but gets its meaning wrong: wrong entity linked to a fact, negation flipped, two passages blended, numbers changed. | The pilot's SPG4 case if a passage named PSEN1 for a different disorder and the model attached it to SPG4. |
| 6 | `unsupported_despite_citation` | The answer cites passage [n] for a claim that **no** shown passage contains (not a distortion of passage text, but something added). | "The condition is caused by vitamin deficiency [1]", and no passage mentions vitamins. |
| 7 | `over_generalised` | A passage statement about a subgroup, a stage or a related condition is stated as if it applied generally. | Passage: "some affected infants have seizures"; answer: "the condition causes seizures". |
| 8 | `other` | None of the above. Describe it in `evidence_note`. If more than 10% of rows end here, report it as a limitation of the taxonomy rather than adding categories after the fact. | |

### Tie-breaking

- **Misread vs unsupported (5 vs 6):** can you point to passage words that the wrong claim came from? Yes → `misread_passage`. No → `unsupported_despite_citation`.
- **Ignored vs misread (4 vs 5):** if the answer quotes or paraphrases the relevant passage but distorts it → misread. If it does not draw on the relevant passage at all → ignored.
- **Several errors:** `label_primary` is the first rule that fits; put a second error type in `label_secondary`.
- **Abstained when the answer *was* in the passages:** `ignored_passage`.
- **Partly correct:** if a clinically important claim is wrong (wrong gene, wrong treatment, wrong inheritance), it is not `correct`. Missing detail alone does not make an answer wrong.

## Fields to fill

- `label_primary`: one of the eight codes above, spelled exactly
- `label_secondary`: optional, same codes
- `evidence_note`: one line naming the passage and words that justify the label (for example "[2] says SPAST; answer says PSEN1")
- `label_second_rater`: filled by the second person, only on rows with `needs_second_rater = True`, without seeing the first label

## Agreement

Cohen's kappa on the double-labelled rows (about 30). If no second person is available, report that and treat the counts as one labeller's judgement.
