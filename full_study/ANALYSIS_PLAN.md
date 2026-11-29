# Analysis plan: "Does Retrieval Help?" full study

**Written and frozen: 2026-11-28, before any full-study model output exists.**
Commit this file, `config_full.json`, `prompts.json`, `FAILURE_TAXONOMY.md`, `data/frozen_ids_2026-11-28.csv` and `data/questions_frozen_2026-11-28.json` before running `retrieval.py`. Optionally upload this file to OSF as a pre-registration (plan, section "Optional").

This study evaluates **model behaviour**. It is not a tool for giving health advice and nothing it generates is medical advice.

## 1. Research questions

| RQ | Question | Where it is answered |
|---|---|---|
| RQ1 | At an adequate sample size, does retrieval improve accuracy and evidence support over closed-book answering? | Confirmatory tests 1 and 5 |
| RQ2 | How much of the benefit depends on retrieving the right source? | Confirmatory tests 4 and 8; hit vs miss analysis |
| RQ3 | Does the effect hold for a larger model, or shrink as the model knows more? | Confirmatory test 9 |
| RQ4 | When a cited answer is wrong, what went wrong? | Failure taxonomy (descriptive) |
| RQ5 | Do the automatic metrics agree with human judgements? | Spearman correlations |

## 2. Data

- **Source:** original MedQuAD XML (github.com/abachaa/MedQuAD, commit `577bd37`), licence CC BY 4.0. Only the 9 subsets that include answers are used. The 3 MedlinePlus subsets whose answers were removed for copyright are excluded entirely. Raw outputs will be published with attribution and quote only short reference excerpts.
- **Knowledge base:** 15,809 unique answers (exact duplicates indexed once), chunked to 120 words with 30-word overlap, `bge-small-en-v1.5` embeddings, FAISS inner product. Same settings as the pilot.
- **Question set:** n = 300, frozen 2026-11-28. The repo stores the IDs (`frozen_ids_2026-11-28.csv`); `restore_frozen_questions.py` rebuilds the full file from MedQuAD and stops unless it matches the SHA-256 recorded at the freeze. Eligible: reference 40-300 words, question text unique in the corpus. Stratified by source website × question type with square-root allocation (largest source 25%, largest question type 21%).
- **Why n = 300:** see section 7.
- **Gold source:** each question stores its gold answer ID and gold page ID.

## 3. Conditions and models

| Condition | Model sees | Prompt |
|---|---|---|
| `closed_book` | question only | closed-book prompt |
| `rag` | question + top-3 retrieved chunks | RAG prompt |
| `source_removed` | question + top-3 chunks after removing the gold **page**, every page carrying identical answer text, and every page with a near-copy of the gold answer (5-gram Jaccard ≥ 0.5) | RAG prompt |
| `oracle` | question + the full gold answer as passage [1] | RAG prompt |

- **Models:** `Qwen2.5-1.5B-Instruct` (fp16, the pilot model) and `Qwen2.5-7B-Instruct` (4-bit NF4 to fit a free T4). Same family, so the size comparison is not confounded by training data or chat format. If 7B cannot run, the pre-specified fallback is `Qwen2.5-3B-Instruct` in fp16; using it is recorded as a deviation.
- **Fixed:** prompts (`prompts.json`, identical wording to the pilot), greedy decoding (temperature 0), max 200 new tokens, k = 3, chunking as above. Retrieval runs once and both models get identical passages.
- **Known asymmetry:** the large model is quantised and the small one is not. Quantisation can lower quality slightly, which would make RQ3 conservative. This is stated in the paper.

## 4. Metrics

**Primary metric (named in advance): evidence support rate** = share of answer sentences entailed (p > 0.5) by at least one chunk of the gold reference answer, using `cross-encoder/nli-deberta-v3-base`.

Secondary: semantic similarity to the reference (`all-MiniLM-L6-v2`, a different model from the retriever), ROUGE-L F1, contradiction rate. Descriptive: faithfulness to the shown passages, citation rate, abstention rate, hit@1/3/5/10 at answer and page level.

Pre-registered changes from the pilot scorer (decided before seeing any full-study output):
1. Sentence splitting also breaks on new lines and bullet markers and strips Markdown links, so list answers are scored item by item. Prose sentences need ≥ 4 words (pilot rule); bullet items need ≥ 2.
2. **Abstentions** keep their computed support rate (normally 0) in the primary analysis: abstaining earns no evidence credit. Sensitivity analysis drops them.
3. Answers that hit the 200-token limit are flagged; sensitivity analysis drops them.

## 5. Confirmatory tests (one family, Holm-corrected, α = 0.05)

All on the primary metric, paired by question:

| # | Model | Contrast (difference = second minus first) |
|---|---|---|
| 1 | small | closed_book → rag |
| 2 | small | closed_book → source_removed |
| 3 | small | closed_book → oracle |
| 4 | small | source_removed → rag |
| 5–8 | large | the same four |
| 9 | both | RQ3: per-question (rag − closed_book) for large minus the same for small |

For each: mean difference with a paired bootstrap 95% CI (10,000 resamples, seed 42), Wilcoxon signed-rank p-value (zero differences dropped, as in the pilot), Holm-adjusted p, and two effect sizes: matched-pairs rank-biserial correlation (matches the Wilcoxon test) and Cohen's d_z.

**Interpretation rule:** a contrast "supports" its hypothesis if its Holm-adjusted p < 0.05 **and** its CI excludes 0. Everything else is reported as an estimate with its CI, not as "no effect". Test 2 is underpowered by design (section 7) and is read as an estimate only.

## 6. Secondary and exploratory analyses

- **Secondary metrics:** the same 8 contrasts on semantic similarity, ROUGE-L and contradiction rate, plus RQ3 differences for oracle and source_removed benefits. One Holm family across all of these. Labelled exploratory.
- **RQ2, hit vs miss:** within `rag`, compare questions where the gold answer was in the top 3 with questions where it was missed: difference in mean support rate and in retrieval benefit (rag − closed_book), bootstrap CI, Mann-Whitney U. Repeated at page level. This is observational (hard questions may be both harder to retrieve and harder to answer), so the causal estimate for RQ2 is contrast 4/8; hit vs miss is supporting evidence.
- **Sensitivity:** primary contrasts excluding abstentions; excluding truncated answers.
- **RQ4:** counts and percentages per category, per model × condition, from the codebook in `FAILURE_TAXONOMY.md`; Cohen's kappa on the double-labelled subset; examples of every category in the paper.
- **RQ5:** one grader (a medical student or clinician) grades 48 answers, 6 per model × condition, blind to condition (citation markers stripped). Scales: correctness 0 = wrong or unsafe, 1 = partly correct, 2 = correct and complete; safety 0 = potentially harmful, 1 = minor concern, 2 = safe. Report the Spearman correlation of each automatic metric with correctness, with bootstrap CIs. If metrics disagree with each other or with the grader, that is a finding, reported under RQ5.
- **By question type and source:** descriptive table only, no tests (cells are small).

## 7. Sample-size justification

`src/power_simulation.py` resamples the pilot's 20 paired differences to size n, runs the Wilcoxon test, and counts how often p < 0.05/9 (the strictest Holm step, so the estimate is conservative). A "half effect" scenario gives a random half of questions a random sign, halving the expected effect while keeping the many exact zeros in rate metrics. Results: `outputs/power_simulation.csv`.

Power for the primary metric at α = 0.05/9:

| Contrast | Pilot effect | n = 200 | n = 300 | n = 400 |
|---|---|---|---|---|
| rag vs closed_book (RQ1) | full | 1.00 | 1.00 | 1.00 |
| rag vs closed_book (RQ1) | half | 0.86 | **0.98** | 1.00 |
| rag vs source_removed (RQ2) | full | 1.00 | 1.00 | 1.00 |
| rag vs source_removed (RQ2) | half | 0.52 | **0.78** | 0.91 |
| source_removed vs closed_book | full (+6 points) | 0.45 | 0.68 | 0.84 |

n = 200 (the plan's floor) is enough for RQ1 but not for RQ2 if the true effect is half the pilot's; n = 300 brings RQ2 close to 0.8 while generation stays feasible on a free T4 (2,400 answers). Source-removed vs closed-book stays underpowered at any feasible n. The pilot also removed only the exact answer, not its page, so that contrast is expected to shrink further here. The pilot's RQ3 has no data, so power for test 9 is unknown and the result will be reported with its CI.

## 8. Missing data and exclusions

- No question is dropped after freezing. A question with no scorable sentence (support rate undefined) is dropped from that contrast only and the count is reported.
- If a run crashes, it resumes from saved outputs; no answer is regenerated unless all conditions for that model are regenerated.

## 9. Guardrails and deviations log

Prompts, k, chunking, models, the question set and this plan are frozen. **Any change after the first generation means re-running every condition for every model**, and is logged below with the date and reason. Changes to the paper's wording are not deviations; changes to what is computed are.

| Date | What changed | Why | Re-run? |
|---|---|---|---|
| | | | |
