# 2026-08-19 · 연휴 장기학습 6대 원본 결과 (README 2026-11-25 추가)

2026-08-14에 계획한 [연휴 장기학습 6대](../2026-08-14_round3-30epoch-screening-and-longrun-plan/)를 학교 노트북에서 회수한 **원본 결과 ZIP**이다. 각 ZIP에는 `results/training/<run>/`의 config, device, history, training_status와 `results/longrun/<run>/longrun_state.json`이 들어 있다. 공통 구조는 FPN48, expansion 2.0, box weight 2.0, center radius 1.5, 단계별 200 epoch 상한이다.

| ZIP | 노트북 | 실험 | 최고 epoch | 최고 mAP50:95 | 그때 Recall |
|---|---|---|---:|---:|---:|
| `results.34.zip` | 학교 1 | 320×240 · seed 11 | 47 | 0.2486 | 0.546 |
| `results.33.zip` | 학교 2 | 320×240 · seed 14 | 38 | 0.2524 | 0.263 |
| `results.35.zip` | 학교 3 | 320×240 · seed 15 | 24 | 0.2436 | 0.368 |
| `results.38.zip` | 학교 4 | 1단계 480×360 · seed 11 | 30 | 0.2441 | 0.346 |
| | | 2단계 → 320 미세조정 | 12 | 0.2015 | 0.209 |
| `results.37.zip` | 학교 5 | 1단계 640×480 · seed 11 | 52 | **0.2881** | 0.382 |
| | | 2단계 → 320 미세조정 | 24 | 0.2317 | 0.360 |
| `results.36.zip` | 학교 6 | 1단계 640×480 · seed 14 | 29 | 0.2773 | 0.264 |
| | | 2단계 → 320 미세조정 | 29 | 0.2009 | 0.145 |

수치는 각 ZIP의 `history.csv`에서 Valid mAP50:95 최고 epoch를 뽑은 값이다. 

**ZIP 이름과 실험 이름은 다르다.** `results.33.zip`은 "33번째로 회수한 묶음"이라는 뜻이고, 다른 문서의 R33은 실험 `r33_res576_seed11_60e`다. 각 ZIP에는 위 장기학습 외에 같은 노트북에서 돌린 다음 실험이 checkpoint까지 함께 들어 있다.

| ZIP | 함께 들어 있는 해상도 실험 (R32~R37) | 이전 라운드 |
|---|---|---|
| `results.33.zip` | **R33** 576×432 seed 11 (v1 최고 mAP 0.301) | baseline, R2-2, R3-2 |
| `results.34.zip` | R32 512×384 seed 11 | school1, R2-1, R3-1 |
| `results.35.zip` | R34 576×432 seed 14 | school5, R2-3, R3-3 |
| `results.36.zip` | R37 768×576 seed 11 | school4, R2-6, R3-6 |
| `results.37.zip` | R36 704×528 seed 11 | school3, R2-5, R3-5 |
| `results.38.zip` | R35 640×480 seed 15 | school2(results.4), R2-4, R3-4 |

## 이 결과로 내린 판단

- 320 입력은 200 epoch로 길게 학습해도 최고 0.244~0.252로, 짧은 실험의 0.25 근처를 넘지 못했다. 같은 설정에서 seed에 따라 Recall이 0.263~0.546으로 크게 갈렸다.
- 640 입력으로 학습하면 0.277~0.288로 처음 큰 폭의 향상이 나왔다. `results.37`의 640 단계가 [`results27`](../2026-08-18_r25-r31-and-longrun-study/)(0.288)의 출처다.
- 하지만 고해상도로 배운 모델을 320으로 미세조정하면 0.200~0.232로 오히려 떨어졌다. "크게 배우고 작게 쓰기"는 실패했고, 이후 해상도 자체를 배포 후보로 비교하는 [`final-resolution-search`](../2026-08-20_final-resolution-search/)로 이어졌다.

ZIP 용량이 합계 약 258MB라 저장소 대부분을 차지한다. 원본 보존을 위해 그대로 두며, 저장소 크기를 줄일 때는 GitHub Release 첨부나 Git LFS로 옮기고 이 README의 표를 기준으로 남긴다.
