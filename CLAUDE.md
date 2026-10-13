# CLAUDE.md

DACON 선박 정보 매칭 대회(236771) 작업 폴더.

- 대회 규칙, 평가 기준, 제출 규격, 서버 환경, 일정, 데이터 분석, 전략은 [docs/COMPETITION.md](docs/COMPETITION.md)에 정리돼 있다.
- **규칙 해석, 허용 데이터나 패키지, 제출 형식, 마감일 등이 확실하지 않으면 추측하지 말고 먼저 docs/COMPETITION.md를 읽는다.** 거기에도 없으면 사용자에게 묻는다.
- 특히 지켜야 할 것:
  - 데이터는 train.csv와 vessel_catalog.csv만 쓴다.
  - 테스트 행 하나하나를 독립적으로 예측한다.
  - pkl은 서버 버전(scikit-learn 1.5.2 등)으로 저장한다.
  - 추론 중에는 인터넷이 없다.
- 폴더 구조:
  - `dacon/`: DACON에서 받은 파일. 데이터는 `dacon/data/`, 베이스라인(v0)은 `dacon/baseline_submit/`. 원본 그대로 두고 수정하지 않는다.
  - `vN/`: 버전별 작업.
  - `docs/`: 문서.
  - 자세한 구조와 실행 방법은 README.md에 있다. 구조나 실행 방법이 바뀌면 README.md도 갱신한다.
- 새로 확인한 대회 정보나 데이터 분석 결과는 docs/COMPETITION.md에 반영한다.
- 제출 버전 관리:
  - 새 버전은 `vN/` 폴더에 만든다. 제출 코드는 `vN/submit/`, 제출 파일은 `vN/submit_vN.zip`, 검증 스크립트는 `vN/experiments/`에 둔다.
  - 이미 제출한 버전은 수정하지 않는다.
  - 제출할 때마다 docs/COMPETITION.md의 "제출 버전 관리" 표를 갱신한다.
  - 버전마다 목적과 가설, 변경점, 결과, 확인된 사실을 docs/VERSIONS.md에 기록한다.
- 문서는 한국어 원본(`README.md`, `docs/COMPETITION.md`, `docs/VERSIONS.md`)과 영어판(`*.en.md`)을 함께 둔다. 한쪽을 고치면 다른 쪽도 같이 갱신한다.
- 이 저장소는 사용자가 나중에 호주에서 포트폴리오로 쓸 예정이다.
  - **커밋 메시지는 영어와 한국어를 함께** 쓴다: 영어 제목 줄, 영어 본문, 그다음 한국어 본문.
  - 코드 주석과 docstring은 영어로 쓴다.
