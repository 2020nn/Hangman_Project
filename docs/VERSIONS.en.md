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

## v4 — (planned)

| Candidate | Content |
|---|---|
| Fallback for missing tonnage | Better full-catalog name search, filter candidates by flag and vessel type |
| Learned transliteration | Learn character correspondences from Hangul ↔ English pairs in train, or rerank top candidates with a small LLM |
| Non-Hangul | Tonnage window + edit similarity retrieval (typo tolerance) |

To be decided after the v3 leaderboard score and a v3 error analysis.
