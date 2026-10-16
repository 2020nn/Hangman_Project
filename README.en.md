# Vessel Matching — DACON Port Problem-Solving AI Competition

> Korean version: [README.md](README.md)

Given a single port call record, find the same vessel's `vessel_id` in the standard vessel catalog (78,595 vessels).

- Competition: https://dacon.io/competitions/official/236771
- Metric: `0.7 × accuracy on Hangul vessel names + 0.3 × accuracy on non-Hangul names`
- Submission deadline: **2026-11-01**

## Current status

| Version | Method | Local score (unseen vessels) | Leaderboard |
|---|---|---|---|
| v1 | Organizer baseline (n-gram + RandomForest) | 0.429 | ~0.4 |
| v2 | Hangul names: tonnage-window candidates + phonetic-key matching | 0.909 | (pending) |
| v3 | Hangul names: phonetic rule fixes + flag/type + LightGBM ranker | 0.964 | ~0.95 |
| v4 | Hangul names: pre-score features removed, pinyin/exception phonetic keys, simpler trees | 0.990 | 0.966 |
| v5 | v4 + train memory (call sign, exact name + tonnage) | 0.990 (unseen vessels) / 0.995 (random) | 0.966 (same as v4) |
| v6 | v4 + non-Hangul LightGBM ranker (full-catalog typo search) | 0.993 | 0.97144 |
| v7 | v6 + LLM re-ranking (Qwen2.5-7B, 4-bit) only when the ranker is unsure | 98.2% (Hangul, test-like setting) | ~0.98 |
| v8 | v6 + transliteration model learned from the data (retrieval + ranker features), no LLM | 98.8% (Hangul, test-like setting) / 0.9999 (group) | (pending) |
| v9 | v8 + reverse transliteration, digit-match bug fix, renamed-vessel handling | 99.5% (Hangul, test-like setting) / 0.9935 (group) | (pending) |
| v10 | v9 + training on tonnage-free copies, wider retrieval without tonnage | Hangul 99.5% (98.2% without tonnage) / 1.0000 (group) | **0.990** |

See [docs/VERSIONS.en.md](docs/VERSIONS.en.md) for details.

## Project layout

```
open_data/
├── README.md / README.en.md     Project overview (Korean / English)
├── CLAUDE.md                    Instructions for Claude Code
├── docs/
│   ├── COMPETITION.md / .en.md  Rules, metric, server environment, schedule, data analysis, submission log
│   └── VERSIONS.md / .en.md     Hypothesis, changes, results and findings for each version
├── dacon/                       Files provided by DACON (kept unchanged)
│   ├── data/                    Competition data (not in the repo; redistribution is not allowed)
│   ├── open.zip                 Original data archive (not in the repo)
│   ├── baseline_submit/         v1: organizer baseline code
│   └── baseline_submit.zip      v1 submission file
├── v2/                          Version 2: Hangul phonetic-key matching (rule based)
│   ├── submit/                  Submission code (script.py, requirements.txt, model/)
│   │   └── model/                   baseline_lib.py, rf.pkl, phonetic.py, hangul_matcher.py
│   ├── submit_v2.zip            v2 submission file
│   └── experiments/             eval_baseline.py (v1 validation), eval_v2.py, analyze_errors.py (error analysis)
├── v3/                          Version 3: Hangul LightGBM ranker
    ├── train.py                 Cross-validation + final model training
│   ├── colab_v3.ipynb           Train, validate and build the submission in Colab (upload-based; prefer the v4 notebook)
│   ├── colab_v3.zip             Code bundle to upload to Colab
    ├── submit/                  Submission code
    │   ├── script.py                Inference entry point
    │   ├── requirements.txt
    │   └── model/
    │       ├── baseline_lib.py      Baseline candidate retrieval and features (non-Hangul names)
    │       ├── rf.pkl               Baseline RandomForest
    │       ├── phonetic.py          Phonetic consonant-skeleton keys (v3 bug fixes)
    │       ├── hangul_ranker.py     Hangul candidate generation + 31 features + ranker inference
    │       ├── hangul_ranker.txt    Trained LightGBM ranker
    │       └── hangul_tables.json   Flag and vessel-type mapping tables learned from train
    ├── submit_v3.zip            v3 submission file
│   └── experiments/             eval_v3.py, analyze_errors.py (v3 error analysis)
├── v4/                          Version 4: ranker improvements (same layout as v3)
    ├── train.py, colab_v4.ipynb, colab_v4.zip, submit_v4.zip
    ├── submit/                  script.py, requirements.txt, model/ (phonetic.py, hangul_ranker.py, trained model)
│   └── experiments/             eval_v4.py, analyze_errors.py
├── v5/                          Version 5: v4 + train memory (train_memory.py)
    ├── train.py, submit/, experiments/eval_v5.py
│   └── submit_v5.zip            (not in the repo: contains train call signs; rebuild with v5/train.py)
└── v6/                          Version 6: v4 + non-Hangul ranker
    ├── train.py (Hangul), train_latin.py (non-Hangul), submit_v6.zip
    ├── submit/model/latin_ranker.py   Non-Hangul retrieval (OSA edit distance) + 30 features
    └── experiments/eval_v6.py
```

Download the data from the DACON competition page and place `train.csv`, `vessel_catalog.csv` and `sample_submission.csv` in `dacon/data/`.

## Setup

Match the evaluation server's versions (Python 3.11, using [uv](https://docs.astral.sh/uv/)).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  pandas==2.0.3 numpy==1.26.4 scipy==1.15.3 scikit-learn==1.5.2 joblib==1.5.2 \
  threadpoolctl==3.7.0 lightgbm==4.6.0 rapidfuzz==3.14.3 Unidecode==1.4.0
```

On macOS, if LightGBM cannot find `libomp.dylib`, point it to the copy bundled with scikit-learn (not needed on Colab or the evaluation server).

```bash
export DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs
```

To run on Colab, put `dacon/open.zip` and `v4/colab_v4.zip` in a Google Drive folder `My Drive/dacon_vessel/`, open `v4/colab_v4.ipynb` and run the cells in order. The resulting `submit_v4.zip` is saved to the same Drive folder.

## Local validation

```bash
.venv/bin/python v4/train.py --data dacon/data --out v4/submit/model   # train
.venv/bin/python v4/experiments/eval_v4.py                                    # validate
```

- Holds out 20% of the training data and scores it, using two split schemes:
  - `random`: rows are held out at random.
  - `group`: whole vessels are held out.
- **The leaderboard tracks the `group` score**, so use it to judge improvements.
- The script also runs a row-independence test: shuffled order and single-row runs must give identical predictions (a competition rule).

## How to submit

1. Create a new version folder `vN/` with the submission code in `vN/submit/`. **Never modify a version that has already been submitted.**
2. Zip it so that only `script.py`, `requirements.txt` and `model/` sit at the top level:
   ```bash
   cd vN/submit && zip -qr ../submit_vN.zip script.py requirements.txt model -x '*__pycache__*' '*.DS_Store'
   ```
3. Rehearse before submitting:
   - Unzip into an empty folder and add `data/test.csv` and `data/vessel_catalog.csv`.
   - Run `python script.py` and check that `output/submission.csv` is created.
   - A runtime error still uses up one of the day's submissions, so always rehearse.
4. After submitting on DACON, update the "Submission log" table in [docs/COMPETITION.en.md](docs/COMPETITION.en.md) and [docs/VERSIONS.en.md](docs/VERSIONS.en.md).

## Key rules (summary)

- Use only `train.csv` and `vessel_catalog.csv`. External vessel databases and mapping tables are not allowed.
- Predict each test row from its own values and the official data only. Statistics over other test rows are not allowed.
- There is no internet access during inference, so any weights must be included in `model/`.
- 3 submissions per day; inference must finish within 20 minutes.

For the full rules, see [docs/COMPETITION.en.md](docs/COMPETITION.en.md).
