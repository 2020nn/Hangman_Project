# v2 (planned / 작업 예정)

Plans will be finalized after the v1 leaderboard score is in. See [docs/VERSIONS.en.md](../docs/VERSIONS.en.md).
v1 리더보드 점수를 확인한 뒤 확정한다. [docs/VERSIONS.md](../docs/VERSIONS.md) 참고.

Candidate improvements / 개선 후보:
1. Learn transliteration correspondences from the Hangul ↔ English pairs in train / 학습 데이터의 한글↔영문 쌍에서 음역 대응 학습
2. Add vowel information for short names / 짧은 이름 구분을 위해 모음 정보 추가
3. Flag and vessel-type mapping tables derived from train / train에서 만든 국적·선종 대응표
4. LightGBM ranker combining the features / 피처를 결합하는 LightGBM 랭커
