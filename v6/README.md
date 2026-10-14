# v6 — Non-Hangul LightGBM ranker / 비한글 LightGBM 랭커

Details: [docs/VERSIONS.en.md](../docs/VERSIONS.en.md) · 자세한 내용: [docs/VERSIONS.md](../docs/VERSIONS.md)

| | Non-Hangul accuracy (vessel-grouped CV) / 비한글 정확도 | Weighted score (group split) / 가중 점수 |
|---|---|---|
| v4 (RandomForest) | 98.31% | 0.990 |
| **v6** | **99.92%** | **0.993** |

```bash
.venv/bin/python v6/train.py --data dacon/data --out v6/submit/model        # Hangul ranker (same as v4) / 한글 랭커
.venv/bin/python v6/train_latin.py --data dacon/data --out v6/submit/model  # non-Hangul ranker, ~17 min / 비한글 랭커, 약 17분
.venv/bin/python v6/experiments/eval_v6.py
```

**Submit / 제출**: `submit_v6.zip`
