# v7 — LLM re-ranking experiment / LLM 재순위 실험

Does a pretrained LLM pick the right vessel among the Hangul ranker's top-5 candidates,
especially for name patterns the hand-written rules do not cover?
사전학습 LLM이 한글 랭커의 상위 5개 후보 중 정답을 고르는지, 특히 규칙이 다루지 못하는 이름 패턴에서 측정한다.

1. Export out-of-fold top-5 candidates (local) / 상위 5개 후보 추출 (로컬)
   ```bash
   .venv/bin/python v7/experiments/export_candidates.py --out v7/colab_data
   zip -qr v7/colab_v7.zip v7/llm_rerank.py v7/colab_data/candidates_rules_v2.jsonl v7/colab_data/candidates_rules_v4.jsonl
   ```
   | Setting / 조건 | Ranker top-1 / 랭커 1등 | Answer in top-5 / 상위 5개 포함 |
   |---|---|---|
   | rules_v4 (submitted rules / 제출 규칙) | 99.3% | 100% |
   | rules_v2 (pre-analysis rules, test-like / 분석 전 규칙, 테스트와 비슷) | 96.8% | 98.8% |
2. Put `colab_v7.zip` in Google Drive `My Drive/dacon_vessel/`, open `colab_v7.ipynb` on a T4 GPU runtime, run the cells.
   `colab_v7.zip`을 `내 드라이브/dacon_vessel/`에 넣고, T4 GPU 런타임에서 `colab_v7.ipynb`를 실행한다.
3. LLM scoring (`llm_rerank.py`): few-shot Korean → English prompt; each candidate scored by the mean token
   log-probability of its English name; combined with the ranker score at several weights.
   LLM 점수: 한국어 → 영문 예시 프롬프트 뒤에 각 후보 영문명이 이어질 평균 로그 확률. 랭커 점수와 여러 가중치로 결합.

`v7/colab_data/` and `colab_v7.zip` are git-ignored (they contain train rows). / 학습 데이터를 담고 있어 커밋하지 않는다.
