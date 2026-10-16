# v9 — Reverse transliteration, digit fix, renamed vessels / 반대 방향 음역, 숫자 버그 수정, 이름이 바뀐 선박

Details: [docs/VERSIONS.en.md](../docs/VERSIONS.en.md) · 자세한 내용: [docs/VERSIONS.md](../docs/VERSIONS.md)

| | Hangul 5-fold, test-like / 한글, 테스트와 비슷한 조건 | Non-Hangul 5-fold / 비한글 |
|---|---|---|
| v8 | 98.82% | 99.92% |
| **v9** | **99.50%** | **99.93%** |

```bash
.venv/bin/python v9/train.py --data dacon/data --out v9/submit/model         # Hangul (~10 min)
.venv/bin/python v9/train_latin.py --data dacon/data --out v9/submit/model   # non-Hangul (~6 min)
.venv/bin/python v9/experiments/eval_v9_cv.py                                # both rule settings
.venv/bin/python v9/experiments/eval_v9.py                                   # end to end + row independence
cd v9/submit && zip -qr ../submit_v9.zip script.py requirements.txt model -x '*__pycache__*' '*.DS_Store'
```

**Submit / 제출**: `submit_v9.zip` (1.2 MB, no LLM)
