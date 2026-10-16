# v8 — Learned transliteration / 데이터에서 학습한 음역

Details: [docs/VERSIONS.en.md](../docs/VERSIONS.en.md) · 자세한 내용: [docs/VERSIONS.md](../docs/VERSIONS.md)

| | Hangul top-1, test-like setting / 한글 1등, 테스트와 비슷한 조건 | Weighted score (group) / 가중 점수 |
|---|---|---|
| v6 | 96.81% | 0.993 |
| v7 (v6 + LLM) | 98.20% | — |
| **v8** | **98.82%** | **0.9999** |

```bash
.venv/bin/python v8/train.py --data dacon/data --out v8/submit/model     # ~8 min; also saves translit.json
.venv/bin/python v8/experiments/eval_translit.py                         # v8 vs rule settings
.venv/bin/python v8/experiments/eval_v8.py                               # end to end + row independence
cd v8/submit && zip -qr ../submit_v8.zip script.py requirements.txt model -x '*__pycache__*' '*.DS_Store'
```

**Submit / 제출**: `submit_v8.zip` (1.1 MB, no LLM)
