# v5 — Train memory / 학습 데이터 기억

Details: [docs/VERSIONS.en.md](../docs/VERSIONS.en.md) · 자세한 내용: [docs/VERSIONS.md](../docs/VERSIONS.md)

Test rows whose call sign (or exact name + tonnage) appears in train.csv are matched directly; all other rows use the v4 models.
호출부호(또는 이름+톤수)가 학습 데이터에 있는 테스트 행은 바로 매칭하고, 나머지는 v4 모델로 예측한다.

```bash
.venv/bin/python v5/train.py --data dacon/data --out v5/submit/model   # also builds train_memory.json / 대응표도 생성
.venv/bin/python v5/experiments/eval_v5.py
cd v5/submit && zip -qr ../submit_v5.zip script.py requirements.txt model -x '*__pycache__*' '*.DS_Store'
```

`train_memory.json` and `submit_v5.zip` are not committed: they contain raw train call signs.
`train_memory.json`과 `submit_v5.zip`은 학습 데이터 호출부호를 담고 있어 커밋하지 않는다.
