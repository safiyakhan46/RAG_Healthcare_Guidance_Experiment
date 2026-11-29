# Full study (n = 300, 4 conditions, 2 models)

The full version of the pilot in the main README. Frozen design: [`ANALYSIS_PLAN.md`](ANALYSIS_PLAN.md). What changed from the pilot and why: [`WORK_LOG.md`](WORK_LOG.md).

> Evaluation of model behaviour. Nothing generated here is medical advice.

## Layout

```
full_study/
├── ANALYSIS_PLAN.md        frozen analysis plan (primary metric, 9 confirmatory tests, RQ1-RQ5)
├── FAILURE_TAXONOMY.md     RQ4 codebook
├── WORK_LOG.md             what was done and why
├── config_full.json        every setting (frozen)
├── prompts.json            prompts, identical to the pilot (frozen)
├── data/
│   ├── frozen_ids_2026-11-28.csv        the 300 frozen question IDs
│   ├── questions_frozen_2026-11-28.json hashes recorded at the freeze
│   ├── questions_frozen_2026-11-28.csv  rebuilt + verified by restore_frozen_questions.py (not committed)
│   └── corpus.csv          rebuilt by build_corpus.py (not committed)
├── src/
│   ├── build_corpus.py        MedQuAD XML -> knowledge base
│   ├── power_simulation.py    sample-size justification
│   ├── freeze_questions.py    stratified sampling + leakage audit (already run)
│   ├── restore_frozen_questions.py  rebuilds the frozen set from IDs, checks hashes
│   ├── audit_pilot_leakage.py same-page leakage in the pilot's condition C
│   ├── retrieval.py           step 1: passages + hit@k, once for both models
│   ├── generate.py            step 2: answers, 4 conditions, resumable
│   ├── score.py               step 3: metrics
│   ├── make_sheets.py         step 4: grading + taxonomy sheets
│   └── analyze.py             step 5: every number in the paper
├── notebooks/Full_Study_Runner.ipynb   runs steps 1-5 on Colab/Kaggle
├── tests/test_pipeline.py  offline end-to-end test (no GPU)
└── outputs/                all generated files
```

## Run

Open `notebooks/Full_Study_Runner.ipynb` in Colab with a T4 GPU and run the cells in order. Or, locally with a GPU:

```bash
git clone https://github.com/abachaa/MedQuAD.git && git -C MedQuAD checkout 577bd37
pip install -r full_study/requirements.txt
python full_study/src/build_corpus.py --medquad MedQuAD
python full_study/src/restore_frozen_questions.py
python full_study/src/retrieval.py --questions full_study/data/questions_frozen_2026-11-28.csv
python full_study/src/generate.py --model small
python full_study/src/generate.py --model large
python full_study/src/score.py
python full_study/src/make_sheets.py      # then fill the two *_TO_FILL sheets
python full_study/src/analyze.py
```

Test the plumbing without a GPU: `python full_study/tests/test_pipeline.py`.
