# RFM: 의미 기반 행동 표현을 갖는 Robot Foundation Model

이 저장소는 RGB 이미지·자연어 명령·로봇 상태로부터 로봇이 실행 가능한
**Executable Semantic Action(ESA)** 을 예측하는 연구의 설계 노트와 구현 코드를 담고 있습니다.

Frozen `Qwen2.5-VL-3B` 백본을 공유하고, 작은 ESA Query Decoder가 대상 객체·행동 종류·
접촉/접근/힘 전략·성공·실패·복구 조건을 typed output으로 생성합니다.

## 구성

| 폴더 | 내용 |
|---|---|
| [`Project/`](Project/) | ESA 구현 코드 — Qwen 백본 wrapper, ESA Query Decoder, RGB-D perception, MuJoCo 데이터 생성, 테스트. 자세한 설명은 **[Project/README.md](Project/README.md)** 참고 |
| [`Document/`](Document/RFM_For_All/) | RFM/ESA 설계 노트 (Obsidian 마크다운) — 문제의식, 아키텍처, 데이터셋·시뮬레이터 전략, Motion Executor 설계 |

## 빠른 시작

```powershell
cd Project
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe scripts/smoke_test_pipeline.py
```

전체 파이프라인(MuJoCo RGB-D 데이터 생성 → feature 캐싱 → ESA Decoder 학습)은
[Project/README.md](Project/README.md)에 정리되어 있습니다.

## 설계 노트 (읽는 순서)

1. [의미 기반 행동 표현을 갖는 Robot Foundation Model](Document/RFM_For_All/01.%20%EC%9D%98%EB%AF%B8%20%EA%B8%B0%EB%B0%98%20%ED%96%89%EB%8F%99%20%ED%91%9C%ED%98%84%EC%9D%84%20%EA%B0%96%EB%8A%94%20Robot%20Foundation%20Model.md)
2. [VLM Semantic Reasoner vs ESA Generator](Document/RFM_For_All/02.%20VLM%20Semantic%20Reasoner%20vs%20ESA%20Generator.md)
3. [VLM backbone 공유 + ESA 전용 decoder](Document/RFM_For_All/03.%20VLM%20backbone%20%EA%B3%B5%EC%9C%A0%20+%20ESA%20%EC%A0%84%EC%9A%A9%20decoder.md)
4. [Motion Executor](Document/RFM_For_All/04.%20Motion%20Executor.md)
