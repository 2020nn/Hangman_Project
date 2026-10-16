# Which Ship Is This? Matching Messy Port Records to a Vessel Catalog

> Korean version: [README.md](README.md)

Given one line of a port call record, find **the same ship** among the 78,595 vessels in a standard vessel catalog.
Entry for the DACON *Port Problem-Solving AI Competition* (hosted by the Korean Ministry of Oceans and Fisheries, organized by Ulsan Port Authority and the Federation of Korean Information Industries).

**Final result: leaderboard 0.990** (from a ~0.4 baseline, over ten versions)

---

## Why this problem

Every time a ship enters or leaves a Korean port, a record is filed. These records are kept separately from the standard vessel catalog, and the same ship is often written differently:

| Difference | Port record | Catalog |
|---|---|---|
| Korean ↔ English script | 글로비스 슈프림 | GLOVIS SUPREME |
| Typos | TORM ADVENUTRER | TORM ADVENTURER |
| Number position | 제2 오션파이오니어 | Ocean Pioneer No. 2 |
| Tonnage noise, blanks | Missing or rounded tonnage | Several ships share a name |

Today people match records to the catalog by hand. Automating it gives the port a clean, integrated dataset for quality control and cargo-flow analysis, and lets staff review a short list of suggested ships instead of searching from scratch.

## Task and metric

- **Input**: one record (vessel name, call sign, tonnage, flag, vessel type)
- **Output**: one catalog `vessel_id`
- **Metric**: `0.7 × accuracy on Korean (Hangul) names + 0.3 × accuracy on other names`
  - Hangul records are only 9.7% of the training data but carry 70% of the score: one Hangul row is worth about 21 others.
- **Constraints**: only the provided train set and catalog; each test row predicted independently; no internet at inference; 20-minute limit; 3 submissions a day

## Results at a glance

| Version | Model (learning algorithm) | What improved | Leaderboard |
|---|---|---|---|
| v1 | Organizer baseline (3-gram retrieval + RandomForest) | Starting point. Hangul names were matched almost only by tonnage (19%) | ~0.4 |
| v2 | Rule-based phonetic matching (no training) | Korean and English names compared as the same consonant skeleton (스타크리퍼 = Star Clipper); tonnage narrows the candidates | not recorded |
| v3 | **LightGBM LambdaRank** (Hangul) | Hand-tuned score replaced by a learned ranker; flag and vessel-type agreement added | ~0.95 |
| v4 | LightGBM (Hangul) | Removed a hand-made pre-score the model leaned on; Chinese pinyin and exception pronunciations | 0.966 |
| v5 | v4 + lookup of training vessels | Tested "test ships also appear in train" → rejected | 0.966 |
| v6 | LightGBM (Hangul + **non-Hangul**) | Typo-tolerant edit-distance search over the whole catalog: non-Hangul 98.3% → 99.9% | 0.97144 |
| v7 | v6 + **LLM re-ranking** (Qwen2.5-7B, 4-bit) | The LLM re-judges the top 5 only when the ranker is unsure | ~0.98 |
| v8 | LightGBM + **learned transliteration** (EM) | Korean → English spelling correspondences learned from the data, used for retrieval and features (beats v7 without an LLM) | not recorded |
| v9 | v8 + reverse transliteration | English → Korean model added; **digit-match bug fixed** ("11" was collapsed to "1"); renamed vessels with a new operator prefix | not recorded |
| **v10** | v9 + **data augmentation** | Trained on tonnage-free copies of Hangul records (a case absent from the training data) | **0.990** |

```mermaid
xychart-beta
    title "Leaderboard score (recorded versions)"
    x-axis ["v3", "v4", "v6", "v7", "v10"]
    y-axis "Score" 0.94 --> 1.0
    line [0.95, 0.966, 0.97144, 0.98, 0.990]
```
The v1 baseline (~0.4) is left out because it is far below the axis range.

## Final model (v10)

```
One port record
  │
  ├─ Hangul name
  │   1. Retrieval: tonnage window + phonetic keys + learned spellings → 40–70 vessels
  │   2. 37 features: phonetic / romanized similarity, transliteration probability
  │      (both directions), tonnage gap, digit match, flag and type agreement
  │   3. LightGBM LambdaRank → top 1 ─────────────────────────┐
  │                                                           ├─→ vessel_id
  └─ Latin-script name                                        │
      1. Retrieval: OSA edit distance over the whole catalog   │
         + tonnage window + shared name words (renamed ships)  │
      2. 34 features → 3. LightGBM LambdaRank → top 1 ─────────┘
```

- 1.2 MB submission; 3,000 rows in about a minute (worst case 6 minutes); no GPU needed
- Local validation (vessel-grouped 5-fold, unseen vessels): Hangul 99.5%, non-Hangul 99.9%

## What I learned

1. **The validation design decides what you believe.** Rules written after looking at training errors looked great in cross-validation but only partly carried over to the leaderboard (99.3% locally vs ~96% on test). I built a separate test-like setting using only the pre-analysis rules; it then predicted the v7 leaderboard gain correctly.
2. **Leakage sneaks in quietly.** In v8, transliteration scores for the ranker's training rows came from a model that had already seen those vessels, so the ranker over-trusted them and accuracy fell to 96%. Nested out-of-fold features fixed it (96% → 98.8%).
3. **Let the data teach the rules.** Replacing hand-written pronunciation rules (v2–v4) with correspondences learned by EM from 382 name pairs beat the LLM (v7) on unseen names (98.2% → 98.8%).
4. **Splitting errors by type shows the next step.** Two thirds of the remaining errors had the answer missing from the candidates entirely, so retrieval, not the ranker, was what needed fixing.
5. **Record the hypotheses that fail.** "Test ships appear in train" (v5), ensembles and monotone constraints (v10 experiments) changed nothing. Writing down before each submission which score would confirm what turned even failed submissions into information.

## Team

I competed as part of team **SmallChallenge**. Each member built and submitted their own model independently, and the team put forward the best-scoring one.

- This repository is **my individual model**, end to end. My best score was **0.990** (v10).
- Team presentation (Korean): [docs/team_presentation.pdf](docs/team_presentation.pdf)
  - The team's representative model (candidate generation → 90 features → ensemble of two LightGBM rankers)
  - Data analysis (typos are only deletions, duplications and swaps; tonnage distribution; Korean spelling patterns)
  - The models shared across members' work: LightGBM, Kanana Instruct (Kakao), Qwen (Alibaba)

## Documentation

| Document | Content |
|---|---|
| [docs/VERSIONS.en.md](docs/VERSIONS.en.md) | For every version: hypothesis, changes, local results, leaderboard, findings (v1–v11) |
| [docs/COMPETITION.en.md](docs/COMPETITION.en.md) | Rules, metric, server environment, schedule, data analysis, submission log |
| `vN/README.md` | Summary and commands for each version folder |

## Repository layout

```
├── README.md / README.en.md
├── docs/            version log, competition notes, team presentation
├── dacon/           organizer files (the data itself is not redistributable, so it is not in the repo)
├── v2/ … v10/       one folder per version: submit/ (submission code), train*.py, experiments/
└── v11/             unfinished experiment (tonnage cap), never submitted
```

## Reproduce

```bash
# 1. Environment (same versions as the evaluation server)
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python pandas==2.0.3 numpy==1.26.4 scikit-learn==1.5.2 \
  lightgbm==4.6.0 rapidfuzz==3.14.3 Unidecode==1.4.0

# 2. Data: download from DACON and place train.csv and vessel_catalog.csv in dacon/data/

# 3. Train and validate (v10)
.venv/bin/python v10/train.py --data dacon/data --out v10/submit/model
.venv/bin/python v10/train_latin.py --data dacon/data --out v10/submit/model
.venv/bin/python v10/experiments/eval_v10.py      # end to end + row-independence test
```

On macOS, if LightGBM cannot find `libomp.dylib`: `export DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs`

## Rule compliance

- Only `train.csv` and `vessel_catalog.csv` were used for training; no external vessel data.
- Every prediction is row-independent, checked in each version by shuffled-order and single-row runs.
- The v7 LLM is a public general-purpose model (Qwen2.5-7B-Instruct, Apache-2.0), used without fine-tuning.
- Competition data and files holding raw training values (e.g., the call-sign lookup) are not committed.
