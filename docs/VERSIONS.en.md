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

## v0 — Organizer baseline (`dacon/baseline_submit.zip`)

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

## v1 — Hangul phonetic-key matching (`v1/submit_v1.zip`)

**Hypotheses**
1. Hangul vessel names are **English names written as they sound** (모닝쿠리어 = Morning Courier). Comparing by pronunciation should match them.
2. Hangul records have accurate tonnage. Narrowing candidates by tonnage should greatly reduce the comparison set without losing the answer.

**Evidence (training data analysis)**
- All 1,191 Hangul records have tonnage.
- The answer's tonnage is always within ±5%, and matches exactly in 71.5% of rows.
- We reviewed about 30 real Hangul ↔ English pairs. Most are loanword transliterations, with patterns for numbers (제7 ↔ No. 7), the "호" suffix and initialisms (티와이 ↔ TY).

**What changed** (Hangul names only; non-Hangul is unchanged from v0)

| Item | v0 | v1 |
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

## v2 — (planned)

**Candidate improvements** (to be finalized after seeing the v1 leaderboard score)
1. **Learn transliteration correspondences** from the 1,191 Hangul ↔ English pairs in train, to cover patterns the rules miss (e.g., 캐서린 ↔ Catherine).
2. Add vowel information so short names are easier to tell apart.
3. Build flag and vessel-type mapping tables from train to break ties between candidates.
4. Replace the rule-based score with a LightGBM ranker combining the features (phonetic similarity, tonnage, flag, vessel type).
