# Work log: from pilot to full study

What was done on **28 Nov 2026** to turn the n = 20 pilot into a full, workshop-ready study, following *Does Retrieval Help? — Full Study Plan*. Each entry gives what changed, why, and where to find it.

Status: **Week 1 deliverables done early** (power simulation, frozen question set, written analysis plan, taxonomy codebook). Code for weeks 2-4 is written and tested offline. **No model has been run yet**; that needs a GPU (Colab/Kaggle) and is the next step.

---

## 1. Switched the data source to the original MedQuAD XML

**What:** `src/build_corpus.py` reads github.com/abachaa/MedQuAD (pinned to commit `577bd37`) instead of the Hugging Face copy the pilot used.

**Why:**
- The plan asks to stratify by *source collection* and to check licensing. The HF copy has neither the source website nor a licence trail; the XML has both (CC BY 4.0).
- The XML also gives each answer's **page** (the NIH web page it came from), which fixes a design flaw in the pilot (entry 3).
- The 3 MedlinePlus subsets whose answers were removed for copyright are excluded, as the plan requires.

**Check:** the XML has exactly the same 16,407 answered pairs as the HF copy, so the knowledge base content is unchanged. 15,809 unique answers are indexed (pilot: 15,817; the small gap comes from stricter whitespace normalisation when removing duplicates).

## 2. Sample size: n = 300, justified by simulation

**What:** `src/power_simulation.py` resamples the pilot's paired differences and runs the same Wilcoxon test the analysis uses, at the strictest Holm threshold (0.05/9). Results in `outputs/power_simulation.csv` and ANALYSIS_PLAN.md section 7.

**Why 300 and not 200:** at 200, RQ1 (RAG vs closed-book) is well powered, but RQ2 (RAG vs source-removed) has only 0.52 power if the true effect is half the pilot's. At 300 it reaches 0.78, and RQ1 reaches 0.98. This matches the plan's "200 is the floor, not the target". Running 2 models × 4 conditions × 300 questions (2,400 answers) still fits on a free T4.

**One correction along the way:** my first "half effect" simulation shifted every difference by a constant. That is wrong for support rate, where many questions have a difference of exactly 0 and the shift turned those zeros into small negatives. The final method gives a random half of questions a random sign, which halves the expected effect and keeps the zeros.

## 3. Fixed a leak in the "source removed" condition

**What:** the pilot removed only the exact gold *answer* from the index. Sibling answers from the same page (for example "What causes X?" when the question was about the symptoms of X) stayed in.

**Evidence:** `src/audit_pilot_leakage.py` traced every passage in the pilot's condition C back to its page. **In 11 of 20 pilot questions, at least one of the three passages came from the gold page** (22 of 60 passages overall). Those 11 questions had higher semantic similarity than the 9 clean ones (0.755 vs 0.627) and abstained less (9% vs 22%). The groups are small, so this is suggestive, not conclusive.

**Fix:** in the full study, `source_removed` removes the whole gold page, every page carrying the identical answer text, and every page with a near-copy of the gold answer (5-word-shingle Jaccard ≥ 0.5). The near-copy step matters: **45 of the 300 frozen questions** have a near-copy on another NIH site (typically GARD reproducing GHR text) that would otherwise leak.

## 4. Froze the question set

**What:** `src/freeze_questions.py` drew 300 questions on 2026-11-28 → `data/questions_frozen_2026-11-28.csv`, with SHA-256 hashes of the questions and the corpus in the `.json` beside it. Re-running the script gives a byte-identical file.

**How it is stored (30 Nov):** the full file is 890 KB, mostly reference text already in MedQuAD. The repo keeps only the 300 frozen IDs (5 KB). `src/restore_frozen_questions.py` rebuilds the full file, including the leakage lists, and stops unless it matches the hash recorded on 28 Nov; it reproduces the original byte for byte. A second, format-independent content hash was added on 30 Nov so a different pandas version on Colab cannot cause a false alarm. The question set itself has not changed.

**How sampled:** stratified by source website × question type, with each cell's share proportional to the square root of its size. This sits between proportional sampling (where GARD/GHR and "information" questions would dominate) and equal allocation (where tiny cells would be over-represented). Result: no source above 25% and no question type above 21% (the pilot had 40% "information" questions). Only 1 of the 20 pilot questions is in the new set.

**Gold source:** every question records its gold answer ID and gold page ID, used by hit@k (RQ2) and the source-removed condition.

## 5. Added the oracle condition and the larger model

- **Oracle:** the full gold answer is given as passage [1] with the *same* RAG prompt, so rag / source_removed / oracle differ only in which passages are shown.
- **Larger model:** `Qwen2.5-7B-Instruct` in 4-bit. Same model family as the 1.5B pilot model, so RQ3 compares size rather than different training recipes. Pre-specified fallback: `Qwen2.5-3B-Instruct` in fp16. Quantising only the large model is a known asymmetry; it can only make RQ3 conservative, and is stated in the plan.
- **Retrieval runs once** (`src/retrieval.py`), so both models get identical passages and retrieval cannot explain differences between them. It logs hit@1/3/5/10 at answer and page level for every question.

## 6. Froze prompts and settings

`prompts.json` holds the pilot's exact wording; `config_full.json` holds every setting (k = 3, 120/30 chunking, greedy decoding, 200 new tokens, models, seeds, thresholds). `generate.py` stores the SHA-256 of the prompts file and all settings with every answer, so any silent change would show up in the outputs. Generation is resumable after a Colab disconnect.

## 7. Scoring: two pre-registered fixes to the pilot metrics

`src/score.py` keeps the pilot's metrics, with two changes decided before seeing any full-study output:
1. **List-style answers:** the pilot scored a bulleted list as one long "sentence", giving 0% support to a good answer (pilot README, example 5). The splitter now breaks on new lines and bullets, strips Markdown links, and accepts bullet items of 2+ words (prose still needs 4+).
2. **Abstentions and truncated answers** are flagged; the primary analysis keeps them (abstaining earns no evidence credit), and sensitivity analyses drop them.

## 8. Analysis plan written down before any run

`ANALYSIS_PLAN.md` names the **primary metric (NLI evidence support rate)** and the **9 confirmatory tests** (4 contrasts × 2 models + the RQ3 model difference), Holm-corrected as one family. It also sets effect sizes (rank-biserial and Cohen's d_z), the RQ2-RQ5 analyses, exclusion rules and a deviations log. It is ready to upload to OSF if Safiya wants a formal pre-registration.

`src/analyze.py` implements exactly that plan. **Validation:** run on the pilot data, it reproduces the pilot's published mean differences and p-values exactly (to 10⁻⁸); bootstrap CIs differ only in the third decimal, as expected from new random draws.

## 9. RQ4 and RQ5 materials

- `FAILURE_TAXONOMY.md`: the plan's six categories plus `abstained_appropriately` and `other`, applied in a fixed order with tie-break rules, so two people labelling the same answer should reach the same code.
- `src/make_sheets.py`: a 150-answer random taxonomy sample of *cited* answers (20% flagged for a second rater → Cohen's kappa), and a 48-answer blinded grading sheet for the medical grader (citation markers stripped; the condition key kept in a separate file).

## 10. Testing

`tests/test_pipeline.py` runs the whole chain offline, using stand-ins for the neural models (TF-IDF retrieval, a scripted "LLM", word-overlap "NLI"). It checks that no excluded page reaches `source_removed`, that resuming never duplicates or loses answers, that each condition gets the right prompt and passages, that bullet lists split correctly, that the grading sheet carries no citation markers, and that every analysis output is produced. The stand-ins say nothing about real results. **All tests pass.**

---

## What is left (Safiya)

| Week | Dates | To do |
|---|---|---|
| 1 | 2-8 Feb | Review this branch and commit/merge it **before** running anything. Recruit the grader. Check ML4H / CHIL deadlines. Optional: post ANALYSIS_PLAN.md on OSF. |
| 2 | 9-15 Feb | Run `notebooks/Full_Study_Runner.ipynb` cells 1-7 on a T4 (retrieval, both models, scoring). |
| 3 | 16-22 Feb | Cell 8: label the taxonomy sheet, send the grading sheet. |
| 4 | 23 Feb-1 Mar | Cell 9: analysis; build figures from `outputs/analysis/`. |
| 5 | 2-8 Mar | Write-up; update the main README from "pilot" to the full study. |
