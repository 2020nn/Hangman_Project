# v4 — Ranker improvements / 랭커 개선

Details: [docs/VERSIONS.en.md](../docs/VERSIONS.en.md) · 자세한 내용: [docs/VERSIONS.md](../docs/VERSIONS.md)

| | Hangul accuracy (5-fold CV) / 한글 정확도 | Weighted score (group split) / 가중 점수 |
|---|---|---|
| v3 | 96.6% | 0.964 |
| **v4** | **99.3%** | **0.990** |

**Run on Colab / Colab 실행**
1. Put `dacon/open.zip` and `v4/colab_v4.zip` in Google Drive `My Drive/dacon_vessel/`.
   Google Drive의 `내 드라이브/dacon_vessel/` 폴더에 `dacon/open.zip`과 `v4/colab_v4.zip`을 넣는다.
2. Open `colab_v4.ipynb` in Colab and run the cells in order. `submit_v4.zip` is saved to the same Drive folder.
   Colab에서 `colab_v4.ipynb`를 열고 셀을 차례로 실행한다. `submit_v4.zip`이 같은 드라이브 폴더에 저장된다.

**Run locally / 로컬 실행**
```bash
.venv/bin/python v4/train.py --data dacon/data --out v4/submit/model
.venv/bin/python v4/experiments/eval_v4.py
```

**Submit / 제출**: `submit_v4.zip`
