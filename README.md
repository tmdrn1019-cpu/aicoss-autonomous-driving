# AICOSS 자율주행 경진대회 — AutoCar3G Autonomous Delivery

경북대학교 인공지능 혁신융합대학사업단 주최 「AICOSS 자율주행 경진대회」 팀 레포지토리 (4인 1팀).

- 일시: 2027-01-06 (수) ~ 2027-01-08 (금)
- 장소: 호텔라온제나 르미에르홀 (대구 수성구 범어천로 73)
- 장비: 한백전자 AutoCar3G ([hanback-lab/Autocar3G](https://github.com/hanback-lab/Autocar3G))

## 최종 미션

출발 → Delivery 과제 3회 → free run 구간 → 도착까지 걸린 시간을 겨루는 타임어택.
트랙 라인을 벗어나거나 delivery에 실패하면 penalty가 부여된다.
세부 과제와 트랙 형태는 대회 1일차에 공개된다.

## 세부 미션과 브랜치

| 세부 미션 | 브랜치 / 커밋 scope |
|---|---|
| Vision 기반 E2E 주행 데이터셋 구축 | `dataset` |
| 자율주행(E2E) 모델 학습 | `e2e` |
| Pickup / Delivery zone 객체 인식 모델 학습 | `detect` |
| 정지 제어 알고리즘 구현 | `control` |
| 모델 통합 구현 | `integration` |

## 협업 규칙

- 작업마다 브랜치를 따로 만들고 `main`으로 PR을 연다.
- 커밋 메시지는 Conventional Commits를 따른다. 예: `feat(detect): add pickup zone detector`
- 데이터셋, 주행 영상, 모델 가중치, 비밀 키는 커밋하지 않는다 (`.gitignore` 참고).
- 전체 규칙은 [AGENTS.md](AGENTS.md)에 있다.

## 현재 상태

아직 코드가 없다. 설치 · 학습 · 실행 명령은 환경이 정해지면 여기에 추가한다.
