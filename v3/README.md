# v3 — Hangul LightGBM ranker / 한글 LightGBM 랭커

Details: [docs/VERSIONS.en.md](../docs/VERSIONS.en.md) · 자세한 내용: [docs/VERSIONS.md](../docs/VERSIONS.md)

| | Hangul accuracy (5-fold CV) / 한글 정확도 | Weighted score (group split) / 가중 점수 |
|---|---|---|
| v2 | 92.0% | 0.909 |
| **v3** | **96.6%** | **0.964** |

**Run locally / 로컬 실행**
```bash
.venv/bin/python v3/train.py --data dacon/data --out v3/submit/model   # CV + train / 교차검증 + 학습
.venv/bin/python v3/experiments/eval_v3.py                             # end-to-end check / 전체 검증
```

**Run on Colab / Colab 실행**: open `colab_v3.ipynb`, upload `dacon/open.zip` and `colab_v3.zip`, run all cells.
`colab_v3.ipynb`를 열고 `dacon/open.zip`과 `colab_v3.zip`을 업로드한 뒤 모든 셀을 실행한다.

**Submit / 제출**: `submit_v3.zip`
