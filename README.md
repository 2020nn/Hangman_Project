# 선박 정보 매칭 — DACON 항만 문제해결 AI 기술 공모전

> English version: [README.en.md](README.en.md)

항만 입출항 기록 한 행을 보고, 표준 선박 제원 카탈로그(78,595척)에서 같은 선박의 `vessel_id`를 찾는 모델이다.

- 대회: https://dacon.io/competitions/official/236771
- 평가: `0.7 × 한글 선명 정확도 + 0.3 × 비한글 선명 정확도`
- 제출 마감: **2026-11-01**

## 현재 상태

| 버전 | 방법 | 로컬 점수 (처음 보는 선박) | 리더보드 |
|---|---|---|---|
| v1 | 주최 측 베이스라인 (n-gram + RandomForest) | 0.429 | 약 0.4 |
| v2 | 한글 선명: 톤수 범위 후보 + 발음 키 매칭 | 0.909 | (대기) |
| v3 | 한글 선명: 발음 규칙 수정 + 국적·선종 + LightGBM 랭커 | 0.964 | 약 0.95 |
| v4 | 한글 선명: 사전 점수 피처 제거, 병음·예외 발음 키, 단순한 트리 | 0.990 | 0.966 |
| v5 | v4 + 학습 데이터 기억 (호출부호, 이름+톤수 일치) | 0.990 (처음 보는 배) / 0.995 (random) | 0.966 (v4와 같음) |
| v6 | v4 + 비한글 LightGBM 랭커 (카탈로그 전체 오타 검색) | 0.993 | 0.97144 |
| v7 | v6 + 랭커가 애매할 때만 LLM(Qwen2.5-7B, 4bit) 재순위 | 98.2% (한글, 테스트와 비슷한 조건) | 약 0.98 |
| v8 | v6 + 데이터에서 학습한 음역 모델 (후보 검색 + 랭커 피처), LLM 없음 | 98.8% (한글, 테스트와 비슷한 조건) / 0.9999 (group) | (대기) |
| v9 | v8 + 반대 방향 음역, 숫자 비교 버그 수정, 이름이 바뀐 선박 처리 | 99.5% (한글, 테스트와 비슷한 조건) / 0.9935 (group) | (대기) |
| v10 | v9 + 톤수 없는 복사본으로 증강 학습, 톤수 없을 때 넓은 후보 검색 | 한글 99.5% (톤수 없음 98.2%) / 1.0000 (group) | **0.990** |

자세한 내용은 [docs/VERSIONS.md](docs/VERSIONS.md) 참고.

## 폴더 구조

```
open_data/
├── README.md / README.en.md     프로젝트 소개 (한국어 / 영어)
├── CLAUDE.md                    Claude Code 작업 지침
├── docs/
│   ├── COMPETITION.md / .en.md  대회 규칙, 평가, 서버 환경, 일정, 데이터 분석, 제출 기록
│   └── VERSIONS.md / .en.md     버전별 가설, 변경점, 결과, 확인된 사실
├── dacon/                       DACON에서 받은 파일 (원본 그대로)
│   ├── data/                    대회 데이터 (저장소에는 없음, 재배포 금지 규칙)
│   ├── open.zip                 대회 데이터 원본 압축 파일 (저장소에는 없음)
│   ├── baseline_submit/         v1: 주최 측 베이스라인 코드
│   └── baseline_submit.zip      v1 제출 파일
├── v2/                          버전 2: 한글 발음 키 매칭 (규칙 기반)
│   ├── submit/                  제출 코드 (script.py, requirements.txt, model/)
│   │   └── model/                   baseline_lib.py, rf.pkl, phonetic.py, hangul_matcher.py
│   ├── submit_v2.zip            v2 제출 파일
│   └── experiments/             eval_baseline.py (v1 검증), eval_v2.py, analyze_errors.py (오답 분석)
├── v3/                          버전 3: 한글 LightGBM 랭커
    ├── train.py                 교차검증 + 최종 모델 학습
│   ├── colab_v3.ipynb           Colab에서 학습, 검증, 제출 파일 생성 (업로드 방식, v4 노트북 권장)
│   ├── colab_v3.zip             Colab에 업로드할 코드 묶음
    ├── submit/                  제출 코드
    │   ├── script.py                추론 진입점
    │   ├── requirements.txt
    │   └── model/
    │       ├── baseline_lib.py      베이스라인 후보 검색과 피처 (비한글 선명용)
    │       ├── rf.pkl               베이스라인 RandomForest
    │       ├── phonetic.py          발음 자음 골격 변환 (v3 버그 수정판)
    │       ├── hangul_ranker.py     한글 후보 생성 + 피처 31개 + 랭커 추론
    │       ├── hangul_ranker.txt    학습된 LightGBM 랭커
    │       └── hangul_tables.json   train에서 학습한 국적·선종 대응표
    ├── submit_v3.zip            v3 제출 파일
│   └── experiments/             eval_v3.py, analyze_errors.py (v3 오답 분석)
├── v4/                          버전 4: 랭커 개선 (구조는 v3와 같음)
    ├── train.py, colab_v4.ipynb, colab_v4.zip, submit_v4.zip
    ├── submit/                  script.py, requirements.txt, model/ (phonetic.py, hangul_ranker.py, 학습된 모델)
│   └── experiments/             eval_v4.py, analyze_errors.py
├── v5/                          버전 5: v4 + 학습 데이터 기억 (train_memory.py)
    ├── train.py, submit/, experiments/eval_v5.py
│   └── submit_v5.zip            (저장소에는 없음: 학습 데이터 호출부호 포함. v5/train.py로 다시 생성)
└── v6/                          버전 6: v4 + 비한글 랭커
    ├── train.py (한글), train_latin.py (비한글), submit_v6.zip
    ├── submit/model/latin_ranker.py   비한글 후보 검색(OSA 편집 거리) + 피처 30개
    └── experiments/eval_v6.py
```

데이터는 DACON 대회 페이지에서 받아 `dacon/data/`에 `train.csv`, `vessel_catalog.csv`, `sample_submission.csv`로 둔다.

## 환경 설정

평가 서버와 같은 버전을 맞춘다 (Python 3.11, [uv](https://docs.astral.sh/uv/) 사용).

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  pandas==2.0.3 numpy==1.26.4 scipy==1.15.3 scikit-learn==1.5.2 joblib==1.5.2 \
  threadpoolctl==3.7.0 lightgbm==4.6.0 rapidfuzz==3.14.3 Unidecode==1.4.0
```

macOS에서 LightGBM이 `libomp.dylib`를 찾지 못하면, scikit-learn에 들어 있는 libomp를 연결한다 (Colab과 평가 서버에서는 필요 없음).

```bash
export DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs
```

Colab에서 돌리려면 Google Drive의 `내 드라이브/dacon_vessel/` 폴더에 `dacon/open.zip`과 `v4/colab_v4.zip`을 넣고, `v4/colab_v4.ipynb`를 열어 셀을 차례로 실행한다. 결과 `submit_v4.zip`은 같은 드라이브 폴더에 저장된다.

## 로컬 검증

```bash
.venv/bin/python v4/train.py --data dacon/data --out v4/submit/model   # 학습
.venv/bin/python v4/experiments/eval_v4.py                                    # 검증
```

- 학습 데이터의 20%를 떼어 채점한다. 분할 방식은 두 가지다.
  - `random`: 행을 무작위로 뗀다.
  - `group`: 선박 단위로 뗀다.
- **리더보드는 group 점수와 비슷하게 나온다.** 개선 여부는 group 점수로 판단한다.
- 행 독립성 테스트도 함께 실행한다. 순서를 섞거나 한 행씩 실행해도 예측이 같아야 한다 (대회 규칙).

## 제출 방법

1. 새 버전 폴더 `vN/`을 만들고 제출 코드는 `vN/submit/`에 둔다. **이미 제출한 버전은 수정하지 않는다.**
2. zip 최상위에 `script.py`, `requirements.txt`, `model/`만 들어가게 압축한다.
   ```bash
   cd vN/submit && zip -qr ../submit_vN.zip script.py requirements.txt model -x '*__pycache__*' '*.DS_Store'
   ```
3. 제출 전에 리허설한다.
   - 빈 폴더에 zip을 풀고 `data/test.csv`, `data/vessel_catalog.csv`를 넣는다.
   - `python script.py`를 실행해 `output/submission.csv`가 생성되는지 확인한다.
   - 실행 오류가 나면 제출 1회가 차감되니 반드시 리허설한다.
4. DACON에 제출한 뒤, [docs/COMPETITION.md](docs/COMPETITION.md)의 "제출 버전 관리" 표와 [docs/VERSIONS.md](docs/VERSIONS.md)를 갱신한다.

## 꼭 지켜야 할 규칙 (요약)

- 데이터는 `train.csv`와 `vessel_catalog.csv`만 쓴다. 외부 선박 데이터와 매핑표는 금지다.
- 테스트의 각 행은 그 행의 값과 공식 데이터만으로 예측한다. 다른 테스트 행의 통계는 쓸 수 없다.
- 추론 중에는 인터넷이 없다. 필요한 가중치는 `model/`에 넣는다.
- 하루 3회 제출, 추론 20분 제한.

전체 규칙은 [docs/COMPETITION.md](docs/COMPETITION.md) 참고.
