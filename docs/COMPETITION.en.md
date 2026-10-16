# Competition Reference — Port Problem-Solving AI Competition (Vessel Matching)

> Korean version: [COMPETITION.md](COMPETITION.md)
> Use this document as the reference whenever rules, evaluation, schedule or environment are unclear.
> Sources: DACON competition overview and rules (provided by the user), evaluation page https://dacon.io/competitions/official/236771/overview/evaluation
> Written: 2026-10-12

---

## 1. Overview

- **Topic**: Resolving differences in how vessel information is written, using AI. Build a model that matches port call records to standard vessel specifications.
- **Input**: one row of a port call (arrival/departure) record
- **Output**: one `vessel_id` of the same vessel from the public vessel catalog (`vessel_catalog.csv`)
- Names may differ in spelling (Korean vs. English script, spacing, abbreviations, vessels with the same name), tonnage may be off, and some values may be missing. The model must use the name together with the other specifications to pick the right ID.
- **Format**: online preliminary round (code submission, run against the private test set on DACON's server) → final presentation round (methodology, experiments, real-world application)
- **Eligibility**: high school, undergraduate and graduate students in Korea or abroad, or unemployed people within 3 years of graduation
- **Host / Organizers / Operator**: Ministry of Oceans and Fisheries / Ulsan Port Authority and Federation of Korean Information Industries / DACON

## 2. Evaluation

- **Metric**: `0.7 × accuracy on Hangul records + 0.3 × accuracy on non-Hangul records`
  - Hangul vs. non-Hangul is decided by how the **vessel name** in the record is written.
  - Local implementation: `local_weighted_accuracy` in `dacon/baseline_submit/model/baseline_lib.py` (whether the name contains characters `가`–`힣`)
- **Public score**: 100% of the test data
- **Private score**: the public score at the end of the competition is used as-is → **leaderboard score = final score**
- **Advancing to the final**: the top **6 teams** of the preliminary round, after verification of reproducibility, submission format, rule compliance and eligibility (up to 9 teams in case of ties, withdrawals or disqualifications)
- The ranking published right after the competition is not final; finalists are confirmed after code verification.
- Only scores actually measured on the evaluation server count as official results.

## 3. Rules (violations lead to disqualification)

### Data
- The only data allowed for training and validation is **`train.csv` and `vessel_catalog.csv`**.
- **Not allowed**: external vessel databases, other port call records, external answers or mapping tables
  - Mappings we build ourselves (e.g., flag or vessel-type tables) must also be **derived from train/catalog only**. Avoid hand-written mappings based on outside knowledge.
- **Allowed**: weights of publicly available general-purpose pretrained models
  - However, further training or validation with external vessel answers or other datasets is not allowed.
- Competition data may only be used for this competition. Restoring original identifying information and redistribution are prohibited.

### Row independence (the rule to watch most closely)
- Each row of `test.csv` must be predicted **from that row's own input values plus the official data only**.
- **Not allowed**: means, frequencies, ranks, group votes, cumulative features or prediction adjustments that use other rows of the same test file or its overall distribution
- The same row must get **the same prediction** whether it is run with the full test set, a subset, on its own, or in a different order. The organizers can verify this by rerunning the code.
- Normalization statistics, dictionaries and indexes must be built from train/catalog only.

### No leakage
- Do not write private evaluation data or answers to logs or the submission file, and do not send them anywhere.
- Do not print test rows.

### Participation
- Participate as an individual or as a team (up to 5 people). One person cannot be registered in more than one team.
- Up to **3** submissions per day. Language: Python.
- Code and models under evaluation cannot be replaced after the preliminary round ends.

## 4. Submission format

```
submit.zip
├── script.py          # inference entry point (run automatically by the server)
├── requirements.txt   # must install with pip install -r
└── model/             # model weights, helper code, etc.
```
- Directory and file names must match exactly. **An extra top-level folder causes an installation error.**
- Paths added automatically by the server: `data/test.csv`, `data/vessel_catalog.csv` (read-only)
- Output: **`output/submission.csv`** (columns `sample_id,target_vessel_id`)
- Size: zip up to 10GB, up to 32GB unzipped
- **Errors**
  - Installation errors (zip structure, pip failure): **do not** count toward the daily limit
  - Runtime errors (any error after `script.py` starts): **do** count toward the daily limit → always rehearse locally before submitting

## 5. Evaluation server environment

| Item | Value |
|---|---|
| OS | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA L4 (VRAM 22.4GiB) |
| CPU / RAM | 6 vCPU / 26GB |
| Python / CUDA | 3.11.17 / 12.8 |
| Internet | **Disabled during inference** (weights must be included in `model/`) |
| Time limits | Package installation 10 min, inference 20 min (loading, preprocessing, inference and saving) |

**Preinstalled packages** (recommended **not** to list them in requirements.txt, to avoid version conflicts):
torch 2.7.1+cu128, pandas 2.0.3, numpy 1.26.4, scipy 1.15.3, scikit-learn 1.5.2, joblib 1.5.2, threadpoolctl 3.7.0, lightgbm 4.6.0, catboost 1.2.8, rapidfuzz 3.14.3, Unidecode 1.4.0, transformers 4.57.6, accelerate 1.9.0, safetensors 0.6.2, sentencepiece 0.2.0, tqdm 4.66.5

→ Train and save pkl files with these versions (scikit-learn 1.5.2 in particular).

## 6. Schedule (2026)

| Date | Event |
|---|---|
| 10/12 | Competition starts |
| **10/26** | Team merge deadline |
| **11/01** | **Leaderboard submission deadline** |
| 11/02 | Competition ends |
| 11/05 | Code verification deadline |
| 11/06 | Finalists announced |
| **11/09** | Final presentation slides (PDF) due |
| 11/10 | Final presentation (Seoul Biz Center) |
| 11/12 | Winners announced |

## 7. Data analysis notes (checked 2026-10-12)

- `train.csv`: 12,222 rows. Columns: `sample_id, vessel_name, call_sign, gross_tonnage, international_gross_tonnage, flag_name, vessel_type, arrival_year, target_vessel_id`
  - **Only 9.7% (about 1,190 rows) have Hangul names**, yet they carry 70% of the metric weight.
  - Missing values: tonnage 6.5%, flag_name 16.5%
  - Flag and vessel type are written **in Korean** (e.g., `라이베리아` Liberia, `원유운반선` crude oil tanker, `산물선(벌크선)` bulk carrier)
  - `call_sign` is hashed. Train has 5,851 call signs and 5,851 unique targets; each call sign maps to exactly one vessel (0 exceptions).
- `vessel_catalog.csv`: 78,595 vessels. Columns: `vessel_id, vessel_type, vessel_name, size, unit, deadweight_tonnage, gross_tonnage, flag_name`
  - Names are **all in English**, and almost no two vessels share a name.
  - Flag and vessel type are in English, and the vessel-type categories differ from train (`Bulk`, `GCargo`, `Products`, `PCC`, etc.).
- `sample_submission.csv`: 3,000 test rows
- Hangul → English examples:
  - 모닝쿠리어 → Morning Courier
  - 제7하나 → No. 7 Hana
  - 티와이아이리스호 → TY Iris
  - 펭슈하이 → Feng Xiu Hai
  - 가스오너 → Gas Honour
  - 돈카를로스 → Don Carlos
- Tonnage error example: 네스토르 레이 (Nestor Ray) 79121 → 75929. Gross tonnage and international gross tonnage can also differ (1546 / 1946).

## 8. Baseline (`dacon/baseline_submit/`) summary

- Candidate retrieval: up to 40 candidates from exact name match + character 3-grams + nearest tonnage
- 10 features: name n-gram similarity, prefix match ratio, length ratio, tonnage gaps, missing flags
- A RandomForest scores each candidate and the argmax is chosen.
- **Weaknesses**
  - No matching between Hangul and English (Hangul queries are effectively matched on tonnage alone).
  - Does not use flag, vessel_type or call_sign.
  - Does not measure candidate recall.

## 9. Strategy and to-do

1. **Environment**: match local Python 3.11 and the server's package versions. Retrain the pkl.
2. **Validation**:
   - Keep two splits: random and grouped by `target_vessel_id`.
   - Measure weighted accuracy and candidate recall (separately for Hangul and non-Hangul).
3. **Hangul matching (top priority)**:
   - Romanization + pronunciation-based similarity
   - Syllable ↔ spelling correspondences learned from the Hangul ↔ English pairs in train
   - Handle `호` (ship suffix) removal and `제N` ↔ `No. N`
   - If needed, fine-tune a general-purpose pretrained model as a transliterator (weights included in `model/`).
4. **Candidate retrieval and ranking**:
   - Typo-tolerant similarity with rapidfuzz
   - Flag and vessel-type mapping tables (derived from train)
   - Tonnage and DWT features
   - call_sign → train lookup (verify its value with the split experiments)
   - LGBMRanker or CatBoost
5. **Checks before every submission**:
   - Row-independence test (full, subset, single row and shuffled runs give the same results)
   - Fixed seeds
   - No logging of test data
   - Local rehearsal and runtime measurement
6. **Preparing for the final**:
   - Keep an experiment log and clean up the training code.
   - Presentation flow: problem definition → data analysis → architecture → Hangul matching → step-by-step gains → error analysis → real-world use (top-K candidates + confidence to support human review)

## 10. Experiment log

Local environment: `.venv` (Python 3.11, same package versions as the server, created with uv). Validation script: `v2/experiments/eval_baseline.py`.

| Date | Experiment | Split | Hangul acc. | Non-Hangul acc. | **Weighted acc.** | Hangul recall | Non-Hangul recall |
|---|---|---|---|---|---|---|---|
| 10-12 | Baseline RF | random 20% | 0.323 | 0.984 | **0.522** | 0.655 | 0.987 |
| 10-12 | Baseline RF | group 20% (unseen vessels) | 0.190 | 0.988 | **0.429** | 0.616 | 0.992 |

- The existing `rf.pkl` loads without warnings in scikit-learn 1.5.2.
- `script.py` rehearsed on 3,000 rows: about 3 seconds, output format correct.
- Conclusions:
  - Non-Hangul is nearly solved (around 98%).
  - **For Hangul, even the share of rows whose answer is among the candidates is low (62–66%).** Fixing Hangul matching in candidate retrieval is the top priority.

### Leaderboard and v2 (2026-10-12)

| Date | Experiment | Split | Hangul acc. | Non-Hangul acc. | **Weighted acc.** | Leaderboard |
|---|---|---|---|---|---|---|
| 10-12 | Baseline submitted as-is | — | — | — | — | **~0.4** |
| 10-12 | v2: phonetic-key matching for Hangul, RF for non-Hangul | random 20% | 0.915 | 0.984 | **0.936** | not submitted |
| 10-12 | v2: phonetic-key matching for Hangul, RF for non-Hangul | group 20% | 0.875 | 0.988 | **0.909** | not submitted |

- The leaderboard score of ~0.4 is close to the group-split score (0.429) → **the test set is likely made up mostly of vessels not seen in training**.
- Hangul records:
  - 0% missing tonnage
  - The answer's tonnage is always within ±5% (exact match in 71.5% of rows)
  - → Taking candidates within a tonnage window (6%, relative to the larger value) captures the answer in 99.3% of rows.
- v2 components:
  - `v2/submit/model/phonetic.py`: maps Hangul and English to a shared consonant skeleton (ㄱ/ㅋ↔K, ㄹ↔L/R, drop post-vocalic r, initialisms TY↔티와이, 제N↔No. N, drop trailing '호')
  - `hangul_matcher.py`: edit similarity of consonant skeletons + 0.3 digit-match bonus − 0.5 × tonnage gap
- Passed the row-independence test (shuffled order, 50 single-row runs). Rehearsal: 3,000 rows in 3.7 seconds.
- Remaining Hangul error types:
  - Only part of the name is written (장호 윈호 ↔ Jangho Win)
  - Short consonant skeletons that collide with other vessels (신간 ↔ Singan)
  - Very different transliterations (아르페지오 ↔ Arpeggio, 캐서린 ↔ Catherine)

## 11. Submission log

Rules:
- Increase the version number with every submission.
- Create a `vN/` folder for each version: submission code in `vN/submit/`, the submission file as `vN/submit_vN.zip`, validation scripts in `vN/experiments/`.
- **Never modify** the folder or zip of a version that has been submitted. Make a new version for any change.
- Add a row to the table below for every submission and fill in the leaderboard score when it is available.
- v1 is the organizer baseline (`dacon/baseline_submit.zip`, kept unchanged).
- Strategy, hypotheses and findings for each version are recorded in [VERSIONS.en.md](VERSIONS.en.md).

| Version | Date | File | Changes | Local score (group / random) | Leaderboard |
|---|---|---|---|---|---|
| v1 | 10-12 | `dacon/baseline_submit.zip` | Organizer baseline as-is | 0.429 / 0.522 | ~0.4 |
| v2 | 10-12 | `v2/submit_v2.zip` | Hangul names: ±6% tonnage candidates + phonetic-key matching. Non-Hangul: baseline RF | 0.909 / 0.936 | (pending) |
| v3 | 10-13 | `v3/submit_v3.zip` | Hangul names: phonetic rule fixes + flag/type + LightGBM ranker (31 features). Non-Hangul: baseline RF | 0.964 / 0.986 | **~0.95** |
| v4 | 10-13 | `v4/submit_v4.zip` | Hangul names: pre-score features removed from the ranker, pinyin / keep-R / TH-CH exception phonetic keys, num_leaves 7. Non-Hangul: baseline RF | 0.990 / 0.992 | **0.966** |
| v5 | 10-14 | `v5/submit_v5.zip` | v4 + train memory: exact call sign → vessel, name + tonnage → vessel | 0.990 / 0.995 | 0.966 (same as v4) |
| v6 | 10-14 | `v6/submit_v6.zip` | v4 Hangul ranker + **non-Hangul LightGBM ranker** (full-catalog OSA edit-distance search + tonnage-window search, 30 features) | 0.993 / 0.997 | **0.97144** |
| v7 | 10-14 | `v7/submit_v7.zip` (5.87 GB, not in the repo) | v6 + Qwen2.5-7B (4-bit) re-ranks the Hangul top 5 when the ranker's top-1 probability < 0.99 | Hangul 98.2% (test-like setting) | **~0.98** (first upload errored, cause unknown) |
| v8 | 10-16 | `v8/submit_v8.zip` (1.1 MB) | v6 + learned transliteration model (jamo → English spelling, EM) for retrieval and ranker features. No LLM | 0.9999 / 0.9999 (Hangul in the test-like setting 98.8%) | (pending) |
| v9 | 10-16 | `v9/submit_v9.zip` (1.2 MB) | v8 + reverse transliteration, numbers kept out of transliteration, digit-match bug fix, renamed non-Hangul vessels | 0.9935 / 1.0000 (Hangul in the test-like setting 99.5%) | (pending) |
| v10 | 10-16 | `v10/submit_v10.zip` (1.2 MB) | v9 + augmented training with tonnage-free Hangul copies, 50 spelling candidates without tonnage | 1.0000 / 1.0000 | **0.990** |
