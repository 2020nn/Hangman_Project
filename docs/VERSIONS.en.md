# Strategy Log by Submission Version

> Korean version: [VERSIONS.md](VERSIONS.md)

For each version, this records **what we wanted to find out (hypothesis)**, **what we changed**, and **what the results made certain**.
The score summary is in the "Submission log" section of [COMPETITION.en.md](COMPETITION.en.md).

## Overall strategy

1. **Measure first.**
   - First build a local validation that moves the same way as the leaderboard.
   - With only 3 submissions a day, we need a local score we can trust in order to experiment quickly.
2. **Fix where the points are.**
   - Score = 0.7 × Hangul + 0.3 × non-Hangul.
   - Focus first on the part that is both weakest and most heavily weighted (Hangul).
3. **Take the big, simple wins first.**
   - Start with rule-based improvements; use learned models or neural networks only where rules fall short.
4. **Every submission is an experiment that tests a hypothesis.**
   - Decide in advance what each submission will tell us ("if the score is X, then Y is true") and judge by the result.

## Local validation

Hold out 20% of the training data and score it as if it were the test set. Since we don't know what the test set looks like, we use two splits.

| Split | Meaning | If the leaderboard is close to this score |
|---|---|---|
| **random** | Rows held out at random; validation vessels may also appear in training | The test set contains many of **the same vessels** as train |
| **group** | Whole vessels held out; validation vessels never appear in training | The test set is mostly **vessels not seen in training** |

---

## v1 — Organizer baseline (`dacon/baseline_submit.zip`)

**Purpose**
This was not a submission meant to raise the score; it was meant to **get a reference point and information**. The code is the organizer's baseline, unchanged. The score was not deliberately low; it measured the starting point before any fixes.

**What we wanted to find out**
1. **Does the submission process work?**
   - Check the zip structure, server environment and runtime.
   - Runtime errors use up a submission, so we checked with code known to work.
2. **Does local validation predict the leaderboard?**
   - Local scores: random 0.522, group 0.429
   - See which one the leaderboard is closer to.
3. **Does the test set contain the same vessels as train?**
   - If yes, strategies that look up the training data directly (e.g., by call sign) would work.
   - If not, name matching is everything.

**Result**: leaderboard **~0.4**

**What became certain**
- The submission process works.
- The leaderboard (~0.4) **matches the group-split score (0.429)**. Therefore:
  - The test set is mostly **vessels not seen in training**. A call-sign lookup strategy will have little effect.
  - **The group-split local score can be used to predict the leaderboard.** From here on, improvements are judged by the group score.
- The baseline's Hangul accuracy is only 19%. Hangul and English characters never overlap, so its name comparison is useless.
  - Even the share of rows whose answer is among the candidates is only 62%.

---

## v2 — Hangul phonetic-key matching (`v2/submit_v2.zip`)

**Hypotheses**
1. Hangul vessel names are **English names written as they sound** (모닝쿠리어 = Morning Courier). Comparing by pronunciation should match them.
2. Hangul records have accurate tonnage. Narrowing candidates by tonnage should greatly reduce the comparison set without losing the answer.

**Evidence (training data analysis)**
- All 1,191 Hangul records have tonnage.
- The answer's tonnage is always within ±5%, and matches exactly in 71.5% of rows.
- We reviewed about 30 real Hangul ↔ English pairs. Most are loanword transliterations, with patterns for numbers (제7 ↔ No. 7), the "호" suffix and initialisms (티와이 ↔ TY).

**What changed** (Hangul names only; non-Hangul is unchanged from v1)

| Item | v1 | v2 |
|---|---|---|
| Candidate retrieval | 40 candidates by name n-grams and tonnage | **All vessels within 6% tonnage gap** (answer included: 62% → 99.3%) |
| Name comparison | Raw Hangul characters compared by n-grams | Hangul and English both mapped to a **shared consonant skeleton**, compared by edit similarity |
| Conversion rules | None | ㄱ/ㅋ↔G/K/C, ㄹ↔L/R, drop post-vocalic r (Morning→모닝), spell out initialisms (TY→티와이), 제N↔No. N, drop trailing '호' |
| Score | RandomForest probability | Name similarity + 0.3 digit-match bonus − 0.5 × tonnage gap |

- The rules need no training and no GPU. 3,000 rows take 3.7 seconds.
- Passed the row-independence test (same predictions with shuffled order and single-row runs).

**Local results**

| Split | Hangul | Non-Hangul | Weighted score |
|---|---|---|---|
| group | 19.0% → **87.5%** | 98.8% | 0.429 → **0.909** |
| random | 32.3% → **91.5%** | 98.4% | 0.522 → **0.936** |

**Leaderboard**: (pending)

**What this submission will confirm**
- If the leaderboard comes in **around 0.9**:
  - Hypotheses 1 and 2 also hold on the test set.
  - We can keep trusting the group-split local validation for further improvements.
- If it comes in **well below 0.9**:
  - The test set's Hangul records differ from train (e.g., more missing tonnage or different spelling conventions).
  - → First check the fallbacks for rows with no tonnage or tonnage outside the window.

**Remaining issues (about 12% of Hangul rows wrong)**
- Very different transliterations: 아르페지오 ↔ Arpeggio, 캐서린 ↔ Catherine
- Short consonant skeletons that collide with other vessels: 신간 ↔ Singan
- Only part of the name written: 장호 윈호 ↔ Jangho Win

---

## v2 error analysis (2026-10-13)

Script: `v2/experiments/analyze_errors.py`.
- The Hangul matcher has no learned parameters, so all 1,191 Hangul rows were analysed.
- Non-Hangul rows were analysed on the group-split holdout.

### Hangul: 95 errors out of 1,191 rows (92.0% accuracy)

**Where did the answer rank?**

| Answer rank | Count | Meaning |
|---|---|---|
| 2nd | 33 | Narrow loss |
| 3rd–5th | 33 | |
| 6th–20th | 9 | |
| Below 20th | 12 | Name comparison failed badly |
| Not among candidates | 8 | Tonnage gap over 6% |

**Why did it lose?** (87 cases where the answer was a candidate)
- 52: another vessel had **higher name similarity** than the answer.
  - Conversion rule bugs
  - Transliteration differences
- 35: name similarity was **tied**, and the answer lost on tonnage or digits.
  - The consonant skeleton alone cannot separate them. Example: Ever Alliance and Ever Reliance are both `PLNS`.
- The answer has an **exact** tonnage match in 55% of these cases; the winner only in 11%.
  - → The tonnage-gap penalty is too weak.

**Problems found and expected impact**

| # | Problem | Example | Fix | Expected impact |
|---|---|---|---|---|
| 1 | **Exact tonnage match is not rewarded** | | +0.2 bonus for an exact match | Hangul 92.0% → **94.1%** (tuned on all Hangul rows, so optimistic) |
| 2 | **Conversion rule bugs** | 신간 ↔ Singan (`SNKN` vs `SN`): NG treated as one sound across a syllable boundary<br>장호 ↔ Jangho: GH treated as silent<br>코랄젬 ↔ Coral Gem: soft G before e/i not mapped to ㅈ | Fix the rules | Fixes these error types |
| 3 | **Flag and vessel type are unused** | 장호 윈호: answer is South Korea / GCargo, winner is China / Products | Learn Korean ↔ English mapping tables from train and add agreement to the score | **58 of the 87** losses can be separated by flag or vessel type |
| 4 | **No vowel information** | Ever Alliance / Ever Reliance, Coral Gem / Glory Sea | Add a second key that keeps vowels | Some of the 35 ties |
| 5 | Very different transliterations | 아르페지오 ↔ Arpeggio, 캐서린 ↔ Catherine, 치셍 ↔ Chih Sheng | Learn correspondences from the Hangul ↔ English pairs in train | Some |
| 6 | Outside the tonnage window | 메가 파이오니아호 ↔ Mega Pioneer (identical keys) | Also add candidates outside the window when the key matches exactly | 8 cases |

### Risk: Hangul records without tonnage
- In train, 0% of Hangul records are missing tonnage. There is no guarantee the test set is the same.
- On 200 Hangul rows with tonnage removed, accuracy dropped from 92% to **42%**.
- If the test set has such rows, the loss is large. → We need a fallback for missing tonnage (flag, vessel type, better full-catalog name search).

### Non-Hangul: 26 errors out of 2,241 group-holdout rows (98.8%)
- In 65% of the errors, **the answer was not among the candidates at all**.
  - Character 3-gram retrieval is weak on transposed letters (TEHCISON ↔ Techison, STI VIRUTS ↔ STI Virtus).
  - Tonnage also differs by 3–5%.
  - → Retrieving candidates by **tonnage window + edit similarity**, as for Hangul, should fix this.
- Renamed vessels (BOW MERCURY ↔ Benten Galaxy, NAVIG8 VICTORIA ↔ Hafnia Viridian) cannot be solved by name; only exact tonnage plus flag and vessel type can separate them.
- Little headroom left: even 100% non-Hangul accuracy adds only +0.004.

### Headroom
- Hangul errors (8%) → up to **+0.056** overall (1 percentage point of Hangul = 0.007)
- Non-Hangul errors (1.2%) → up to **+0.004**
- → v3 stays **focused on Hangul**.

---

## v3 — Hangul LightGBM ranker (`v3/submit_v3.zip`)

**Hypothesis**
Fixing the causes found in the v2 error analysis will resolve most errors.
- Causes: rule bugs, exact tonnage match not rewarded, flag/type unused, ties
- Approach: instead of a hand-set score, combine many signals with **weights learned from data**.

**What changed** (Hangul names only; non-Hangul still uses the v1 RF)

| Item | v2 | v3 |
|---|---|---|
| Phonetic rules | NG/GH bugs across syllables, no soft G | Fixed (keys now match for 신간↔Singan, 장호↔Jangho, 코랄젬↔Coral Gem) |
| Candidates | Within 6% tonnage | Within 6% tonnage + **vessels with an identical key** (even outside the window) → top 40 by a pre-score. Without tonnage: the 300 closest names in the whole catalog |
| Score | Name similarity + 0.3 × digits − 0.5 × tonnage gap | **LightGBM ranker** (lambdarank), 31 features |
| Features | — | Consonant-key similarity, 5 romanized (vowel-aware) similarities, digits, token counts, tonnage gap / exact match / rank, **flag agreement probability**, **vessel-type agreement probability**, pre-score and its rank |
| Flag / type | Unused | "Korean value → English catalog value" probability tables learned from train (`hangul_tables.json`) |

**Validation**
- 5-fold cross-validation over Hangul rows, split **by vessel** so that no vessel appears in both training and validation.
- The flag and vessel-type tables were rebuilt from each fold's training part only.

**Local results**

| | Hangul accuracy |
|---|---|
| v2 | 92.0% |
| Rule fixes + exact-tonnage bonus (pre-score) | 94.3% |
| **v3 LightGBM ranker (5-fold CV)** | **96.6%** |

| Split | Hangul | Non-Hangul | Weighted score |
|---|---|---|---|
| group | 87.5% → **95.4%** | 98.8% | 0.909 → **0.964** |
| random | 91.5% → **98.7%** | 98.4% | 0.936 → **0.986** |

- Top features by gain: pre-score rank, pre-score, romanized edit similarity, **vessel-type agreement**, romanized token-sort similarity, tonnage rank, **flag agreement**
- Hangul rows with tonnage removed: v2 42% → v3 **66%**. These rows were seen in training, so the number is optimistic.
- Passed the row-independence test. Rehearsal: 3,000 rows in 5 seconds.
- The model trained locally and the one trained from a clean folder (Colab conditions) are **byte-identical** → reproducible.
- The Hangul training data has 1,191 rows but only **382 unique vessels**, so accuracy varies a lot between folds (92–100%).

**Leaderboard**: **~0.95** (2026-10-13)

**What became certain**
- About 0.01 from the local group score (0.964) → **local validation keeps predicting the leaderboard well.**
- Had the test set contained many Hangul records without tonnage, the score would have dropped much further → that risk looks small.
- Most of the remaining headroom is in Hangul (1 percentage point of Hangul = 0.007).

**Criteria set before submitting**
- If it comes in near the group local score (0.964): learned ranking also works on the test set.
- If it beats v2 but is well below 0.964: the test set has Hangul records without tonnage or with different spellings. → Prioritize the fallback in v4.

---

## v3 error analysis (2026-10-13)

Script: `v3/experiments/analyze_errors.py`.
- v3 is a trained model, so the analysis uses **out-of-fold predictions** from vessel-grouped 5-fold CV.
- In other words, each row is predicted by a model that never saw its vessel.

### Hangul: 41 errors out of 1,191 rows (96.6%), from 17 unique vessels

**Where did the answer rank?**

| Answer rank | Rows | Vessels |
|---|---|---|
| 2nd | 25 | 11 |
| 3rd | 6 | 3 |
| Not among candidates | 10 | 3 |

**Key finding: the problem is the model, not missing information**
- Of the 31 rows where the answer was a candidate but lost, **in 0 cases** was the answer's romanized similarity lower than the winner's.
- In 17 rows the answer was **equal or better on both** consonant and romanized similarity, and still lost.
  - Example: 포천 카렌 ↔ Fortune Karen. Consonant 0.83 vs 0.67, romanized 0.58 vs 0.09, flag 0.75 vs 0.03 — the answer leads on all of them, yet Sinar Agra ranked first.
  - Examples: 신간 ↔ Singan (romanized 1.00 vs 0.56), 아르고스 레이 ↔ Argus Ray (flag 0.85 vs 0.01), 그랜드 에이스11 ↔ Grand Ace 11 (digit match).
- Cause: the ranker **leans too heavily on the pre-score features (heuristic, heuristic_rank)**.
  - The pre-score is a hand-made formula that does not include romanized similarity, flag or vessel type.
  - With only 382 unique vessels in the training data, the model cannot correct this reliance.

**What-if experiment (same 5-fold CV)**

| Setting | Hangul accuracy |
|---|---|
| v3 as submitted | 96.6% |
| **Drop the two pre-score features** | **97.8%** (+1.2 pp, about +0.009 on the metric) |
| Monotone constraints only | 97.0% |
| Drop features + monotone constraints | 97.7% |

**Remaining error types**

| Type | Example | Rows (vessels) | Fix |
|---|---|---|---|
| Ranker ignores a better answer | 포천 카렌, 신간, 아르고스 레이, 그랜드 에이스11 | ~17 rows | Drop the pre-score features (experiment above) |
| Retrieval miss: Chinese pinyin | 제이에스 장인 ↔ JS **Jiangyin**, 치셍 ↔ **Chih Sheng** | 6 rows (2 vessels) | Add pinyin pronunciation rules (Jiang→장, Chih→치, Sheng→셍) |
| Retrieval miss: transliteration | 아르페지오 ↔ Arpeggio | 4 rows (1 vessel) | Loanword rule (post-vocalic r read as '르') |
| All features identical (inseparable) | 에버 얼라이언스 ↔ Ever **Alliance** / Ever **Reliance**, 마스그라치 ↔ Marsgracht / Maasgracht | 3 rows (2 vessels) | Better loanword romanization (vowels). Some are inherently ambiguous |
| Similar names + tonnage gap | 글로비스 코러스 ↔ Glovis Chorus / Courage, 펭슈하이 ↔ Feng Xiu Hai / Feng Ze Hai | ~10 rows | Better vowel-aware similarity |

### A small LLM is not needed for now
- Why an LLM was considered: LLMs already know loanword and Chinese spellings, so they could solve transliterations the rules miss (아르페지오 ↔ Arpeggio).
- The analysis shows there are only **3 such vessels, 10 rows (0.8% of Hangul)**.
- Most errors can be fixed by adjusting the model's features.
- An LLM is costly: several GB of weights in the zip, GPU inference time to manage, and harder reproducibility checks.
- → **Dropped from the priority list.** Revisit only if transliteration errors remain after the other fixes.

---

## v4 — Ranker improvements (`v4/submit_v4.zip`)

**Hypothesis**: fix the causes found in the v3 error analysis.
- The ranker leaning on the pre-score features
- 3 vessels missed at retrieval because of Chinese pinyin and loanword spellings

**What changed** (Hangul names only; non-Hangul still uses the v1 RF)

| Item | v3 | v4 |
|---|---|---|
| Pre-score (heuristic) | Used as ranker features | Used only to shortlist 40 candidates; **removed from features** |
| Phonetic keys | Plain, spelled initialisms | + **keep-R key** (아르페지오 = Arpeggio)<br>+ **exception key** (TH→ㅅ: Catherine = 캐서린, CH→ㅋ: Chorus = 코러스, Chemical = 케미칼) |
| Phonetic rules | — | **Chinese pinyin** (Jiangyin = 장인, Chih = 치, Xiu = 슈, Zh = ㅈ), soft G after GG (Arpeggio), H silent unless a vowel follows |
| LightGBM | num_leaves 15 | **num_leaves 7** (simpler trees generalize better with little data) |

**Tried and dropped**
- A vowel-aware loanword key (vowel_sim). The model used it heavily, but it **lowered accuracy in all three** repeated CV runs (98.1% vs 98.8%), so it was removed.
- Monotone constraints: almost no effect.

**Validation**
- In addition to the vessel-grouped 5-fold CV, the fold assignment was randomized three times.
- A difference of 1–2 vessels (3–5 rows) can be chance, so **only changes that improved all three runs** were kept.

**Local results**

| | Hangul accuracy (5-fold CV) | Candidate recall |
|---|---|---|
| v3 | 96.6% | 99.2% |
| Pre-score features removed | 97.8% | 99.2% |
| + pinyin / keep-R rules, num_leaves 7 | 99.0% (mean of repeated CV) | **100%** |
| **v4 (+ TH/CH exception key)** | **99.3%** | **100%** |

| Split | Hangul | Non-Hangul | Weighted score |
|---|---|---|---|
| group | 95.4% → **99.1%** | 98.8% | 0.964 → **0.990** |
| random | 98.7% → **99.6%** | 98.4% | 0.986 → **0.992** |

- The group holdout happened to contain the three hardest vessels (모닝 캐서린, 글로비스 코러스, 마스그라치), which is why v3 and v4 (before the exception key) both scored 95.4%. After adding the exception key it reached 99.1%.
- Remaining Hangul errors (CV): **8 rows, 6 vessels**, mostly cases where every signal is identical and cannot be separated in principle (Ever Alliance / Ever Reliance, Marsgracht / Maasgracht, Grand Ace 11 / Grand Ace1).
- Hangul rows with tonnage removed: v3 66% → v4 **85.5%** (rows seen in training, so optimistic)
- Passed the row-independence test. Rehearsal: 3,000 rows in 6 seconds.

**Colab notebook improvements** (`v4/colab_v4.ipynb`)
- The v3 notebook uploaded files through a file picker during the run. Picking two files from different folders was awkward, and re-running cells caused problems.
- The v4 notebook instead:
  - reads the zips from a **Google Drive folder** (`My Drive/dacon_vessel/`),
  - imports its own modules and checks its own results in every cell,
  - saves the resulting zip back to Drive.
- Tested locally end to end, with every cell run in a fresh namespace and re-run.

**Leaderboard**: **~0.96** (2026-10-13), about 0.03 below the local 0.990.

### Why local and leaderboard scores diverge

| | Local (group) | Leaderboard | Gap |
|---|---|---|---|
| v1 | 0.429 | ~0.4 | ~0.03 |
| v3 | 0.964 | ~0.95 | ~0.014 |
| v4 | 0.990 | ~0.96 | ~0.03 |

The v3 → v4 gain is +0.026 locally but about +0.01 on the leaderboard.

**Cause 1: overfitting of rules written from the errors (confirmed)**
- The v3/v4 phonetic rules (Catherine, Chorus, Jiangyin, ...) were written after looking at training-set errors.
- Cross-validation splits model training, but cannot hide what a person saw while writing rules.
- Keeping the v4 model but reverting the phonetic rules to the pre-analysis version (v2) drops CV from **99.3% to 96.8%**.
  - About 2.5 pp of the local gain came from rules written from training errors.
  - Only part of it carried over to the leaderboard.

**Cause 2: the test set may contain more name types that are rare in train (estimated)**
- The 382 Hangul vessels in train, by name type:
  - English-style, 299 vessels: 99.3%
  - Romanized Korean, 67 vessels: 100%
  - **Chinese-style, 15 vessels: 96.4%**
  - **Japanese-style (Maru): 1 vessel**
- The 80 vessels that appear only once in train: 96.3%
- Back-calculating from a leaderboard score of 0.96 with 98.8% non-Hangul accuracy gives a **test Hangul accuracy of about 94.8%**.
  - That is below even the CV with pre-analysis rules (96.8%), which suggests harder names in the test set.
- The number of Hangul test rows is unknown (about 290 rows / 100 vessels at the train ratio), so a few vessels can move the score noticeably.

**Conclusion**
- Adding more rules fitted to training errors has limited value.
- We need **general transliteration ability** that works on unseen name patterns.
- A **frozen validation set** that is never inspected while writing rules is needed to make local scores trustworthy again.

**What this submission will confirm**
- Whether the leaderboard improves over v3 (~0.95), and whether the gain is similar to the local gain (+0.026).

---

## v5 — Train memory (`v5/submit_v5.zip`)

**Trigger**
- The top six teams on the leaderboard scored **1.0**.
- Name matching alone cannot reach 100%: some pairs, such as Ever Alliance / Ever Reliance, cannot be separated in principle.
- → There must be another signal that pins down the answer.

**What we found (structure of the training data)**
- The same vessel is recorded year after year with **the same name, call sign and tonnage**.
- The number of records per vessel **stops at exactly 4**: 1 record 3,173 vessels / 2: 628 / 3: 407 / 4: 1,643 / 5 or more: 0.
  - This suggests the fifth and later records were taken out for the test set.
- Call signs map one-to-one to vessels (0 exceptions).

**Hypothesis**: many test records are other-year records of vessels already in train.

**Correction of the v1 conclusion**
- In v1 we concluded that the test set is mostly unseen vessels, because the baseline score (~0.4) was close to the group-split score (0.429).
- But the baseline **has no way to remember vessels**, so its score is about the same whether or not the test set repeats training vessels.
- That comparison could not tell the two cases apart, and we over-interpreted it.

**What changed**
1. Build "call sign → vessel" and "normalized name + gross tonnage → vessel" tables from train (`train_memory.json`).
   - Only keys that point to a single vessel are kept: 5,851 call signs, 5,733 name + tonnage keys.
2. For each test row, look up the call sign, then name + tonnage. If neither is found, predict with the v4 models.
3. Rule check:
   - The tables come only from the official training data.
   - Each row is looked up on its own values, so row independence holds.
   - train.csv is not available on the evaluation server, so the tables ship in `model/`.

**Local results** (the memory is also rebuilt from each split's training part only)

| Split | Vessels seen in training | Rows found in memory | Weighted score |
|---|---|---|---|
| random | 69.2% | 69.2% (all correct) | 0.992 → **0.995** |
| group | 0% | 0% | 0.990 → 0.990 (same as v4) |

- Passed the row-independence test. Rehearsal: 3,000 rows in 5 seconds.
- The memory and the v5 zip contain raw training call signs, so they are **not committed to GitHub** (rebuild them with `v5/train.py`).

**Leaderboard**: **0.966**, the same as v4 (2026-10-14).

**What became certain**
- The hypothesis was wrong: test vessels are almost never in train.
  - Had they been, the memory would have fixed the rows v4 gets wrong (1.6% of non-Hangul rows in the random split) and the score would have risen.
- We looked further for the signal behind 1.0, without success.
  - The call-sign hash is not a plain hash of catalog values (vessel_id, name, ...). Seven algorithms were checked, including md5, sha1 and sha256.
  - Tonnage follows no deterministic rule: record tonnage equals the catalog value in only about 53% of rows.
  - Excluding training vessels from the candidates: 0.9894 → 0.9907 in vessel-grouped 5-fold CV over all rows, a small effect.
- Measured with vessel-grouped CV over all rows, non-Hangul accuracy is **98.0%** (lower than the 98.8% used so far).
  - Back-calculating from 0.966 gives a test Hangul accuracy of about 96%.

**Criteria set before submitting**
- If it jumps to around 1.0: the test set is mostly vessels already in train.
  - → The only remaining task is the v4 model's quality on unseen vessels.
- If it stays near v4 (~0.96): the test set really is unseen vessels.
  - → Return to the original plan (frozen validation set, general transliteration ability).

---

## v6 — Non-Hangul LightGBM ranker (`v6/submit_v6.zip`)

**Trigger**
- Measured with vessel-grouped CV over all rows, non-Hangul accuracy was 98.3% (the RandomForest, unchanged since v1).
- In **161 of the 186 errors (87%) the answer was not among the candidates at all**.
  - Short names with typos: transposed letters (SOALNA ↔ Solana, MADODX ↔ Maddox), dropped letters (EALOR ↔ Ealdor, SEENA ↔ Serena)
  - Tonnage 3–5% off
  - The old retrieval (character 3-grams + nearest tonnage) cannot find these.

**What changed** (non-Hangul names only; Hangul is unchanged from v4)

| Item | v1–v5 | v6 |
|---|---|---|
| Retrieval | Exact name + 3-grams + nearest tonnage (up to 40) | + top 30 by **OSA edit distance over the whole catalog** (a transposition counts as one edit)<br>+ top 20 closest names within a 12% tonnage window |
| Ranking | RandomForest, 10 features | **LightGBM ranker**, 30 features |
| Features | Name n-grams, tonnage gap | OSA / Levenshtein / Jaro-Winkler / token similarities, rank within candidates, digits, tonnage gap / exact match / rank, flag and vessel-type agreement |

**Local results**

| | Non-Hangul accuracy (vessel-grouped 5-fold CV) | Candidate recall |
|---|---|---|
| RandomForest (v1–v5) | 98.31% | ~98.5% |
| **v6 LightGBM ranker** | **99.92%** (99.8–100% per fold) | **99.98%** |

| Split | Hangul | Non-Hangul | Weighted score |
|---|---|---|---|
| group | 99.1% | 98.8% → **99.96%** | 0.990 → **0.993** |
| random | 99.6% | 98.4% → **99.96%** | 0.992 → **0.997** |

- Non-Hangul has plenty of data (11,031 rows, 5,471 vessels) and no hand-written rules were added, so unlike the v4 Hangul rules the **overfitting risk is small**.
- Passed the row-independence test. Rehearsal: 3,000 rows in 32 seconds (20-minute limit).

**Leaderboard**: **0.97144** (2026-10-14), matching the expectation (~0.97).
- Taking non-Hangul as 99.9%, test Hangul accuracy is (0.97144 − 0.300) ÷ 0.7 ≈ **96%**.
- About 3 pp below local Hangul (99.1–99.3%). Almost all of the remaining 0.029 gap to 1.0 is on the Hangul side.

**Expectation**
- If test non-Hangul goes from about 98% to 99.9%, the metric rises by about **+0.005–0.006**, to about 0.97.
- Most of the remaining gap to 1.0 is on the Hangul side (test Hangul about 96%).

---

## v7 — LLM re-ranking experiment (Colab T4, 2026-10-14)

**Hypothesis**: public pretrained LLMs already know how loanwords and Chinese names are written in Korean, so they can fix unseen name patterns that 382 training vessels cannot teach.

**Method** (`v7/llm_rerank.py`)
- An LLM re-scores the v6 Hangul ranker's out-of-fold top-5 candidates.
- Prompt: six "Korean → English" examples, then the record's Korean name. The LLM score is the mean log-probability of each candidate's English name as the continuation.
- Final score = ranker score (log-softmax within the candidates) + w × LLM score
- Two settings:
  - `rules_v2`: phonetic rules from before error analysis. Ranker 96.75%, close to the test difficulty (~96%)
  - `rules_v4`: the submitted rules

**Results: Qwen2.5-7B-Instruct (4-bit), 1,169 rows** (few-shot vessels excluded)

| Setting | Ranker only | w=0.25 | w=0.5 | **w=1.0** | w=2.0 | w=4.0 | LLM only | Top-5 ceiling |
|---|---|---|---|---|---|---|---|---|
| rules_v2 | 96.75% | 97.69% | 97.60% | **98.20%** | 98.12% | 98.12% | 95.72% | 98.80% |
| rules_v4 | 99.32% | 99.57% | 99.57% | **99.57%** | 99.32% | 99.32% | 97.26% | 100% |

- **+1.45 pp** in the test-like setting: about 70% of the errors fixable within the top 5 (2.05 pp) were fixed.
- w=1.0 is best or near-best in both settings, and w=1–4 is stable.
- Speed: about 0.64 s per row on a T4. In a 30-row check, 1.5B scored only 86.7% as LLM-only, far below 7B (97.3%).
- Expected effect: test Hangul ~96% → ~97.5%, metric ~0.971 → ~0.981.

**To solve before submitting**
- The 15 GB 7B weights exceed the 10 GB zip limit → ship saved 4-bit weights (~5 GB, created on a Colab GPU).
- Many Hangul test rows could hit the 20-minute limit → call the LLM only where the ranker is unsure, and reuse the shared prompt prefix for speed.

### v7 submission result

- Package: built on a Colab T4 with `v7/colab_v7_build.ipynb`; 5.87 GB including the 4-bit 7B weights.
- Rehearsal: 3,000 rows in 144 s (53 LLM calls), row independence passed, **worst case (3,000 Hangul rows) 5.2 min** (20-minute limit).
- The first upload errored and the cause was not identified; a later run was scored normally.
- **Leaderboard: ~0.98** (v6 0.97144).
  - Taking non-Hangul as 99.9%, test Hangul went from ~96.0% to **~97.2%**.
  - The gain matches the local experiment (+1.45 pp in the test-like setting) → this experiment design predicts the leaderboard well.
- The remaining gap (~0.02 to 1.0) is still Hangul. Next candidates: transliteration features learned from the data (not rules written from errors), and hardening the LLM fallback.

---

## v8 — Transliteration model learned from the data (`v8/submit_v8.zip`)

**Trigger**: splitting v7's remaining errors (1.80% in the test-like setting) showed that **two thirds (1.20%) had the answer missing from the candidates entirely**. Re-ranking or fine-tuning an LLM that chooses among candidates cannot fix those. → Retrieval has to improve.

**Hypothesis**: learning spelling correspondences **automatically** from the Hangul ↔ English pairs, instead of a person adding rules from errors, brings unseen names into the candidates.

**Method** (`v8/submit/model/translit.py`)
- Hangul is split into jamo (initial, vowel, final); the probability that each jamo is written as an English chunk (0–3 letters) is learned with the **EM algorithm**.
  - Learned examples: ㄹ → r 58% / l 11%, ㅡ → no letters 100%, ㅊ → ch 65% — the rules once written by hand, found from the data.
- Retrieval: generate the 20 most likely English spellings and add catalog vessels with close spellings, from the whole catalog and within the tonnage window.
- Four ranker features: similarity to the generated spellings, the probability that the English name is the spelling of the Korean name (forward algorithm), and each one's gap to the best candidate.

**Leakage problem and fix**
- At first top-1 accuracy dropped (test-like 96.8% → 96.1%, submitted rules 99.3% → 96.0%).
- Cause: transliteration scores for the ranker's training rows came from **a model that had already learned those vessels**, so the ranker over-trusted them.
- Fix: the ranker's training rows get transliteration features from **a model that did not see their vessel** (vessel-grouped 5-fold inside the training data, nested CV). The final model is trained the same way.

**Local results** (vessel-grouped 5-fold; the transliterator is also trained on each fold's training part only)

| Setting | Variant | Answer among candidates | Answer in top 5 | Top-1 |
|---|---|---|---|---|
| Test-like (pre-analysis rules) | v6 | 98.82% | 98.82% | 96.81% |
| | v7 (v6 + LLM) | 98.82% | 98.82% | 98.20% |
| | **v8** | **100%** | **100%** | **98.82%** |
| Submitted rules | v6 | 100% | 100% | 99.33% |
| | v8 | 100% | 100% | 99.16% |

| Split | Hangul | Non-Hangul | Weighted score |
|---|---|---|---|
| group | 99.1% → **100%** | 99.96% | 0.993 → **0.9999** |
| random | 99.6% → **100%** | 99.96% | 0.997 → **0.9999** |

- In the test-like setting it **beats v7 without an LLM**: learning from data generalizes to unseen name patterns.
- The ranker's most-used feature is now the transliteration probability (`translit_logprob_minus_best`).
- Passed the row-independence test. Rehearsal: 3,000 rows in 53 s; worst case (3,000 Hangul rows) 294 s. Zip 1.1 MB.

**Leaderboard**: (pending). Expected ~0.986 (test Hangul ~98%).

**Next**: the answer is in the top 5 100% of the time, so v8 + LLM re-ranking can reduce the remaining 1.18% further.

---

## v9 — Reverse transliteration, digit bug fix, renamed vessels (`v9/submit_v9.zip`)

**Trigger**: out-of-fold analysis of v8 (`v9/experiments/analyze_v8.py`): 10 rows (4 vessels) in the submitted setting, 14 rows (6 vessels) in the test-like setting.
- Numbered names: 제2 오션파이오니어 ↔ Ocean Pioneer No. 2, 두라7 ↔ Doola No. 7. The number comes first in Korean and last in English, which broke the left-to-right transliteration alignment.
- Sibling names: Feng Xiu Hai / Feng Shou Hai, Ever Alliance / Ever Reliance, Glovis Courage / Crown
- Non-Hangul, 9 rows (0.08%): mostly renamed vessels. Often only the operator prefix changes and the vessel's own name stays (HAFNIA MERLIN ↔ BW Merlin, BOW SUCCESS ↔ Fairchem Success).

**What changed** (general principles, not per-vessel rules)

| Change | Content | Effect (test-like setting, Hangul 5-fold) |
|---|---|---|
| Reverse transliteration | An English → Korean-jamo model also learned with EM; its probability added as features | 98.82% → 99.16% |
| Numbers out of transliteration | Digits and 제/No. are removed from transliteration; the digit feature compares them | Fixed 제2 오션파이오니어 |
| **Digit-match bug fix** | The phonetic keys collapse repeated characters, which turned "11" into "1" (since v2). Digits now come straight from the name | 99.16% → **99.50%** |
| Non-Hangul: renamed vessels | Vessels sharing a name word within 3% tonnage are added as candidates; four shared-word features | 99.92% → 99.93%, candidate recall 100% |

**Local results**

| | Hangul 5-fold (submitted rules) | Hangul 5-fold (test-like) | group split | random split |
|---|---|---|---|---|
| v8 | 99.16% | 98.82% | 0.9999 | 0.9999 |
| **v9** | **99.50%** | **99.50%** | 0.9935 | **1.0000** |

- The 2 rows v9 misses in the group split are both 마스그라치 (Marsgracht / Maasgracht, sibling names with the same flag and type); v8 got it right by chance. The 5-fold CV over all 1,191 rows is more reliable than one 216-row group split.
- Non-Hangul is 100% in both splits.
- Passed the row-independence test. Rehearsal: 3,000 rows in 86 s; worst case (3,000 Hangul rows) about 6 min. Zip 1.2 MB.

**Leaderboard**: (pending)

---

## v10 — Records without tonnage (`v10/submit_v10.zip`)

**Trigger**: after v9 the leaderboard did not rise as much as local scores. Train has 0% missing tonnage among Hangul rows, so local validation never measured that case. Removing tonnage drops v9 from 99.50% to 96.22%.

**Tried**
- Ranker ensembles (5 seeds, mixed tree sizes): no effect (same 6 errors)
- Monotone constraints (tonnage and digits, or all signals): no effect (same 6 errors) → the remaining errors come from a consistent judgement, not model variance
- **Data augmentation**: tonnage-free copies of the Hangul training rows → without tonnage 96.22% → 97.82%, with tonnage unchanged at 99.50%
- **Wider spelling retrieval without tonnage** (15 → 50 vessels) → 98.24%, candidate recall 98.49% → 98.91%

**Result**: Hangul 5-fold 99.50% (98.24% without tonnage), group and random splits both 1.0000, row independence passed. Rehearsal: 3,000 rows in 58 s; worst case (3,000 Hangul rows without tonnage) 378 s.

**Leaderboard**: **0.990** (v7 ~0.98). Taking non-Hangul as 100%, test Hangul is about 98.6%, still about 0.9 pp below local (99.5%).

---

## Wrap-up (2026-10-16)

- **Final submission: v10 (leaderboard 0.990)**
- Leaderboard by version: v1 ~0.4 → v3 ~0.95 → v4 0.966 → v6 0.97144 → v7 ~0.98 → **v10 0.990**
- Unfinished experiment: v11 (12% tonnage cap). The project was wrapped up with v10 during its validation, so it was not trained or submitted (`v11/README.md`).
- Open issue: about 1.4% of test Hangul rows. The gap between local validation (99.5%) and the back-calculated leaderboard value (~98.6%) was not explained.
