# Vessel Matching — DACON Port Problem-Solving AI Competition

> Korean version: [README.md](README.md)

Given a single port call record, find the same vessel's `vessel_id` in the standard vessel catalog (78,595 vessels).

- Competition: https://dacon.io/competitions/official/236771
- Metric: `0.7 × accuracy on Hangul vessel names + 0.3 × accuracy on non-Hangul names`
- Submission deadline: **2026-11-01**

## Current status

| Version | Method | Local score (unseen vessels) | Leaderboard |
|---|---|---|---|
| v0 | Organizer baseline (n-gram + RandomForest) | 0.429 | ~0.4 |
| v1 | Hangul names: tonnage-window candidates + phonetic-key matching | 0.909 | (pending) |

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
│   ├── baseline_submit/         v0: organizer baseline code
│   └── baseline_submit.zip      v0 submission file
├── v1/                          Version 1: Hangul phonetic-key matching
│   ├── submit/                  Submission code
│   │   ├── script.py                Inference entry point
│   │   ├── requirements.txt
│   │   └── model/
│   │       ├── baseline_lib.py      Baseline candidate retrieval and features (non-Hangul names)
│   │       ├── rf.pkl               Baseline RandomForest
│   │       ├── phonetic.py          Maps Hangul and English names to a shared consonant skeleton
│   │       └── hangul_matcher.py    Hangul name matcher (tonnage window + phonetic similarity)
│   ├── submit_v1.zip            v1 submission file
│   └── experiments/             Local validation scripts
│       ├── eval_baseline.py         v0 validation
│       └── eval_v1.py               v1 validation + row-independence test
└── v2/                          Version 2 (planned)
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

## Local validation

```bash
.venv/bin/python v1/experiments/eval_v1.py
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
