# 탐지 모델 v2 연구 계획 — RESEARCH_SPEC (확정, 2026-12-08)

**상태: 확정(Approved, 2026-12-08), 연구 완료(2026-12-13, 결과는 [FINAL_REPORT.md](FINAL_REPORT.md)).** §0의 사용자 결정에 따라 Phase 0을 진행합니다. §1~§11은 조사 기록이고, 결정과 충돌하는 부분은 §0이 우선합니다.

- 범위: **Raspberry Pi 4B(ORT 1.29 C++ CPU EP) 한 가지 환경**에서 도는 실시간 `person` 단일 클래스 탐지 모델. 대상은 ① RC카 `rc_car_v2` ② 단독 Pi 4 보드를 쓰는 별도 탐지 프로젝트입니다. Pi 5 등 다른 하드웨어는 설계·튜닝 대상이 아닙니다.
- 용어: **수업 모델**은 선생님(연구회 선배)이 수업 자료로 준 모델입니다([`TEACHER_BASELINE.md`](../2026-12-06_pi4-model-zoo/TEACHER_BASELINE.md)). **증류 교사**는 지식 증류(KD)에 쓸 큰 모델입니다. 두 용어를 섞어 쓰지 않습니다.
- 근거 표기: 실측이나 파일로 확인한 값에는 출처를 붙였습니다. 확인하지 않은 값은 **[가설]** 또는 **[추정]**으로 표시했습니다.

---

## 0. 확정 사항 (2026-12-08 사용자 결정)

| # | 결정 | 계획에 미치는 영향 |
|---|---|---|
| HW | Raspberry Pi 4B + ORT 1.29 C++ CPU EP 하나에만 맞춰 설계·최적화. Pi 5는 제외 | 지연 판단은 Pi 4 `rc_bench` 실측만 사용 |
| Q1 | 최종 모델은 **자체 설계 `rc_detector v2`**만. 사전학습 YOLO(v8n/11n/26n)는 ① 비교 기준 ② Phase 3 증류 교사로만 사용. YOLO가 수치가 더 높아도 최종 모델로 채택하지 않고, 차이의 원인을 분석해 설계 한계·개선 인사이트로 기록 | §7 트랙 B는 기준선·교사 전용. 최종 보고서에 "v2 vs YOLO 격차 분석" 절을 둠 |
| Q2 | `person` 단일 클래스. 1차 RC카, 2차 단독 Pi 4 보드. 입력은 4:3(320×240, 384×288, 448×336) 기본 + **letterbox 전처리 기본** | 학습·평가·배포 모두 letterbox. 16:9 전용 입력은 만들지 않음 |
| Q3 | 사람 사진 직접 촬영·수동 라벨링은 하지 않음. **v1_grouped + COCO person 서브셋 자동 혼합 + 강한 증강**으로 일반화 | E4(현장셋) 삭제 → E3을 근접·상반신·실내 대리 slice로 세분화(§8). 낮은 시점(차체 높이)은 측정 불가한 한계로 명시 |
| Q4 | 최종 모델이 자체 설계이므로 라이선스 문제 없음. Ultralytics는 Colab 비교 실험·증류 교사 학습에만 사용 | 배포물·Zoo에 Ultralytics 코드·가중치를 넣지 않음 |
| Q5 | KPI 수정 전부 동의: 추론 ≤ 70 ms, Recall@P0.75, teacher_fixed 대비 mAP ≥ 0.23·F1 ≥ 0.62, 원본 419장 단위 그룹 평가·신뢰구간 | §9 확정 |
| Q6 | COCO person 중 근접·상반신·다양한 시점을 보강하는 서브셋(~2~3 GB) 자동 필터링·다운로드 → v1_grouped와 병합 → Drive 업로드용 zip 스크립트. 사용자가 로컬 실행 후 Drive에 1회 업로드 | Phase 0-3 산출물 |
| Q7 | Colab은 사용자가 '모두 실행(Ctrl+F9)'만 누르는 원클릭 노트북: ① Drive 마운트 + `/content` 복사 ② 매 epoch Drive 체크포인트 + 자동 이어가기 ③ 마지막 셀 `google.colab.runtime.unassign()` | Phase 0-4 산출물 |
| Q8 (12-08 2차) | Phase 1 스크리닝 후보 확정: A d_n_dw_p2@320, B d_n@320, C d_t_p2@384, D d_n_dw@384, E d_t_dw@448, ref v1_relu@320, YOLO 비교군(yolo26n, yolo26n_relu). **CU 절약 규칙**: 스크리닝은 35~40 epoch 단기 탐색(36 epoch, 목표 ≤ 12 CU)으로 상위 2~3개만 고르고, 남은 예산은 본학습(100+ epoch)과 KD에 집중 | §11 예산 재배분 |

**Phase 0 실행 순서 (확정)**
1. 이 문서 확정 ✔
2. 0 CU Pi 4 속도 지도: 미학습 가중치로 자체 설계 후보(`rc_detector` 변형, dense 3×3 + ReLU 하이브리드)와 비교용 경량 모델을 export → `rc_bench` 실측 → 70 ms 이내 후보군 표 (결과: [`LATENCY_MAP.md`](LATENCY_MAP.md))
3. 평가 체계(원본 그룹 단위 bootstrap) + COCO person 필터링·병합 스크립트 ✔ (결과: [`BASELINES.md`](BASELINES.md), `tools/eval_v2.py`, `tools/prepare_coco_person.py`)
4. 통합 학습·증류 코드(Mosaic/Scale/밝기/가림 증강, EMA, Warmup, 개선된 손실) + 원클릭 Colab 노트북 + 로컬 CPU 10장 1 epoch → ONNX → 평가 스모크 테스트 ✔ (결과: [`TRAINING_GUIDE.md`](TRAINING_GUIDE.md), `train_colab.ipynb`, `tools/smoke_pipeline.py` 0 실패)

## 1. 한눈에

1. 받은 그대로의 수업 모델은 이미 이겼습니다. 하지만 **디코드 버그만 고친 수업 모델(teacher_fixed)과는 정확도가 같습니다.** 지금 앞서는 것은 효율(파라미터 1/9, 속도 1.8배)뿐이므로, v2의 정확도 기준선은 teacher_fixed입니다.
2. Pi 4 + ORT에서는 **연산량(MAC)으로 지연을 예측할 수 없습니다.** dense 3×3 + ReLU 구조는 Pi 4에서 ≈10 GMAC/s를 냅니다. depthwise + SiLU + stride-4 구조는 ≈2.9, 같은 구조를 ReLU로 바꿔도 ≈4.6 GMAC/s입니다. 즉 MAC당 2~3.5배 효율적입니다(Phase 0 실측, [`LATENCY_MAP.md`](LATENCY_MAP.md)). 같은 지연 예산이라면 용량을 훨씬 많이 넣을 수 있습니다.
3. 가장 싸게 크게 얻을 수 있는 곳은 **학습 레시피**로 보입니다 [가설]. rc_detector는 증강이 좌우 반전 하나뿐이고 EMA·warmup이 없으며 batch는 8입니다.
4. 데이터는 "낮 운동장" 데이터가 아니라 **실내와 실외가 섞인 일반 사진**입니다(PASCAL VOC 계열 61~69%). Pi 실내 시험에서 실패한 원인은 **차체 높이 시점, 근접 촬영, 카메라 화질** 차이일 가능성이 큽니다 [가설].
5. valid의 실제 표본은 1,531장이 아니라 **원본 약 419장**입니다(Roboflow 증강 사본). 그래서 0.01~0.03 차이는 판정할 수 없고, 그룹 단위 신뢰구간이 필요합니다.
6. 권장 순서:
   1. 0 CU로 **Pi 지연 지도**와 **평가 체계**를 먼저 만듭니다.
   2. Phase 1에서 "레시피가 병목인가, 사전학습·용량이 병목인가"를 진단하는 학습을 4회 합니다.
   3. **내 설계 v2**(dense ReLU + 다중 스케일 head + 새 레시피)를 주력으로 하고, 사전학습 YOLO는 기준선과 증류 교사로 씁니다.
   4. 증류, seed 2개, test 1회 평가로 확정합니다.

## 2. 수업 모델이 계획에 새로 더한 것

| # | 사실 | 근거 | 계획에 반영 |
|---|---|---|---|
| T1 | teacher_fixed와 정확도가 같거나 뒤집니다. 차와 같은 cv2 리사이즈, clean 509 기준으로 mAP 0.191 = 0.191입니다. best F1은 0.582 vs **0.508**, Recall@0.25는 0.584 vs **0.437**, small R은 0.366 vs **0.162**입니다. | TEACHER_BASELINE §4-3-2 | KPI에 "teacher_fixed 대비 확실한 정확도 우위"를 넣습니다(§9). |
| T2 | 수업 모델은 1.49 GMAC를 139 ms에 처리합니다(≈10.7 GMAC/s). 내 모델은 0.217 GMAC에 75 ms(≈2.9 GMAC/s)이고, ReLU로 바꿔도 47 ms(≈4.6 GMAC/s)입니다. *(정정 12-08: 예전 문서의 0.129 GMAC는 잘못 센 값입니다. ONNX 그래프를 ORT로 실행해 다시 세면 217M MAC이고, 수업 모델과의 연산량 차이는 11.6배가 아니라 6.9배입니다.)* | TEACHER_BASELINE §4-7, `act_probe_latency.csv` | 설계 원칙을 "얕고 넓은 dense ReLU, stride-4 처리 최소화"로 정합니다(§6). |
| T3 | 구조가 조잡한데도(단일 stride 16 격자, 칸당 박스 1개, 2.87M params) 내 0.32M 모델과 동률입니다. | 같음 | 용량 부족을 병목 가설 H2로 둡니다. dense 구조로 용량을 늘립니다. |
| T4 | 수업 노트북은 밝기·대비, 이동·스케일·회전, CoarseDropout(가림), batch 64를 썼습니다. 내 레시피는 hflip, batch 8입니다. | 수업 노트북 cell 2, `train_v1.json` | 레시피 교체를 Phase 1의 첫 진단 항목으로 둡니다(H1). |
| T5 | clean셋에서 수업 모델의 small R이 앞서는 데에는 stretch 학습 몫도 있습니다. clean셋의 55%가 16:9인데, letterbox 학습에서는 16:9 사진 속 사람이 25% 작아집니다. 같은 letterbox로 맞추면 0.200 vs 0.165, 같은 stretch로 맞추면 0.283 vs 0.208입니다. | TEACHER_BASELINE §4-3 | 차는 4:3 카메라라서 영향이 없습니다. 다른 프로젝트의 카메라 비율은 확인해야 합니다(Q2). |
| T6 | 수업 모델은 **v1_grouped valid+test의 83%를 학습에서 봤습니다.** | TEACHER_BASELINE §4-1 | **수업 모델은 증류 교사나 의사 라벨 생성기로 쓰지 않습니다.** 비교 기준으로만 씁니다. |
| T7 | 학습과 추론의 박스 공식이 서로 달랐고(sigmoid vs exp), 그 때문에 mAP를 0.12 잃었습니다. | TEACHER_BASELINE §3 | 계약 테스트 3종을 둡니다(§8). |
| T8 | 차의 cv2 `INTER_LINEAR` 리사이즈와 학습 때의 PIL 리사이즈가 달라서 mAP가 0.007 떨어집니다. NMS 0.3은 오히려 나빴습니다. | TEACHER_BASELINE §4-3-2, §4-4 | 학습 전처리를 차와 같은 경로로 맞춥니다. NMS는 0.5를 유지합니다. |

## 3. 데이터 감사 결과 (2026-12-08 새로 측정)

재현은 `tools/dataset_stats.py`, `tools/video_leak.py`로 하고 원자료는 `results/`에 있습니다. 박스 크기는 평가 코드(`rc_detector.metrics`)와 같은 정의인 **박스 높이**(letterbox 프레임 기준)입니다.

| 항목 | train | valid | test | clean 509 |
|---|---:|---:|---:|---:|
| 이미지 / 박스 | 12,322 / 88,750 | 1,531 / 12,404 | 1,531 / 12,306 | 509 / 5,222 |
| **원본 그룹 수** (그룹당 이미지) | 5,844 (2.11) | **419 (3.65)** | **417 (3.67)** | 201 (2.53) |
| PASCAL VOC 계열 그룹 | 61% | 69% | 64% | 20% |
| 이미지당 사람 (평균 / 10명 이상 비율) | 7.2 / 19.5% | 8.1 / 22.5% | 8.0 / 21.2% | 10.3 / 30.1% |
| 박스 h/w < 1.5 (앉음·상반신·잘림) | 33.7% | 33.6% | 33.6% | 29.4% |
| 가장자리에 걸린 박스 | 33.0% | 34.7% | 32.9% | 25.8% |
| **근접** (화면 높이 60% 이상) | **4.8%** | 4.8% | 4.8% | 2.3% |
| 이미지 비율 4:3 / 16:9 / 정사각 | 21% / 37% / 16% | 27% / 30% / 15% | 24% / 33% / 13% | 10% / 55% / 9% |

**박스 높이 분포 (train)**

| 입력 | < 8 px | < 16 px | 16~32 px | 32~96 px | ≥ 96 px |
|---|---:|---:|---:|---:|---:|
| 320×240 | 5.5% | 19.6% | 26.1% | 40.9% | 13.4% |
| 384×288 | 3.3% | 15.3% | 20.9% | 44.9% | 18.9% |
| 448×336 (평가 기준 프레임) | 2.2% | 11.9% | 18.1% | 46.4% | 23.6% |

읽을 점:
1. 출처는 PASCAL VOC, Penn-Fudan 보행자, 낙상 영상 프레임, 회의실·사무실 스톡 사진, 거리 군중 영상입니다. 실내·실외가 섞인 **사람 눈높이에서 찍은 일반 사진**입니다. RETRAINING_GUIDE §2.5의 "학습 도메인 = 낮 운동장 전신"은 모델의 **용도**를 쓴 것이고 데이터를 설명한 것은 아니므로 정정이 필요합니다.
2. 상반신·잘린 사람은 이미 많습니다(34%). 부족한 것은 **근접(4.8%)**과 **낮은 시점**(데이터에 거의 없음)입니다.
3. 320×240에서는 박스의 46%가 32 px 미만입니다. 8 px 미만(5.5%)은 사실상 검출할 수 없습니다.
4. 장면 분리는 유효합니다. 같은 영상·시퀀스의 프레임이 train에도 있는 이미지는 valid 22장(1.4%), test 28장(1.8%)뿐입니다.
5. valid 765장(step 2)에는 같은 원본의 증강 사본이 섞여 있습니다. 유효 표본은 약 419개이므로 **그룹 단위 bootstrap**으로 신뢰구간을 내야 합니다.

## 4. 현재 자산

### 4.1 모델 (Pi p50 3 threads, valid는 765장, clean은 PIL/cv2)

| 모델 | 구조 | params / 연산 | Pi p50 | valid mAP | clean mAP |
|---|---|---|---:|---:|---|
| S1_HN2 320 (차 기본) | rc_detector FPN48, SiLU | 0.32M / 0.22 GMAC | 75 ms | 0.267 | 0.198 / 0.191 |
| R46 448 | 같음 | 같음 | 145 ms | 0.260 | 0.210 / – |
| R33 576 | 같음 | 같음 | 247 ms | 0.308 | 0.239 / – |
| teacher_fixed | dense ReLU, stride 16 단일 격자 | 2.87M / 1.49 GMAC | 136 ms | (누수 0.264) | 0.190 / 0.191 |
| rc_detector ReLU (미학습 지연 probe) | FPN48 ReLU | 0.32M / 0.22 GMAC | 46 ms (448: 89) | – | – |

남아 있는 체크포인트: R33·R36·longrun S1의 `best.pt`가 로컬 보관소 `02_experiments/00_raw_laptop_results/2026_08_19/extracted_33_38/`에 있습니다. R33을 증류 교사로 쓰면 0 CU입니다.

### 4.2 rc_detector 구조와 레시피 (코드 분석)

- **backbone**: stem 16ch → DSResidual 24×2 / 48×3 / 96×3 / 160×2 (expansion 2). SiLU가 코드에 고정돼 있어 바꿀 수 없습니다.
- **neck**: FPN48 top-down(P2~P5)이고 PAN은 없습니다.
- **head**: FCOS형 공유 decoupled tower(DW 2단)이고, 출력은 cls + quality(centerness형) + LTRB(softplus)입니다.
- **할당**: center sampling r = 1.5·stride. 크기 구간이 P2 (0,32) / P3 (32,64) / P4 (64,128) / P5 (128,∞)로 고정돼 있고, 데이터 통계로 조정하지 않았습니다.
- **손실·점수**: focal(0.25, 2) + quality BCE + 2·GIoU이고, 점수는 cls×quality입니다. 그래서 점수가 낮게 깔립니다(best-F1 임계값 0.19~0.27).
- **학습**: AdamW 1e-3, cosine, warmup·EMA 없음, batch 8, AMP, 증강은 hflip뿐, letterbox(PIL)입니다.
- **증상**: R46은 25 epoch에서 최고점을 찍은 뒤 과적합했습니다(small·medium부터 하락). seed 편차는 0.03~0.05, AP50 0.57 vs AP75 0.21(박스가 느슨함), tiny R은 0~0.05입니다.

### 4.3 데이터 자원 (로컬 보관소 `Desktop/folder/2026_01/deeplearning`)

| 자원 | 상태 | 용도 |
|---|---|---|
| v1_grouped | 위 표 | 주 학습·평가 |
| hard-negative v1 | 운동장 무인 사진 343장 (2026-08-19 촬영) | 현장 오탐 평가, negative 학습 |
| CrowdHuman | val 4,370장 + annotation (train 이미지 없음, 비상업 라이선스) | 군중·가림 평가셋 후보 |
| KITTI | 7,481장 | 과거에 섞었을 때 0.2013으로 하락 → 보류 |
| COCO | 없음 | 실내·근접·다양한 시점 보강 후보 (부분 다운로드 필요) |
| **Pi 카메라 현장 데이터** | 라벨 있는 것 없음 (스크린샷 10장) | **가장 큰 공백** |

### 4.4 환경 (2026-12-08 확인)

- **로컬 PC**: Intel 16 threads, Python 3.14, torch 2.13 CPU, ORT 1.28. onnx는 venv `~/.venvs/rc-onnx-export`에만 있고, ultralytics·pycocotools는 설치돼 있지 않습니다.
- **Pi 4**: SSH 접속 정상, 42°C, throttled 0x0, rc_bench 빌드 있음. ORT는 C++ 1.29(rc_bench), Python 1.27(prof.py)입니다.
- **Colab**: 96.63 CU. 2026년 제3자 측정으로 T4는 1.15~1.19 CU/h, L4는 1.71~1.94 CU/h입니다. 계획은 보수적으로 T4 1.5 CU/h(≈64시간)로 잡고, 첫 세션에서 실측해 보정합니다.
- **Drive**: 검색해 보니 데이터셋과 Colab 노트북이 아직 없습니다.
- **Claude in Chrome**: 이 세션에는 연결돼 있지 않습니다. 그래서 Colab 셀 실행은 사용자가 하거나, 확장을 연결해야 합니다.

## 5. 병목 가설 (우선순위)

| # | 가설 | 근거 | 검증 (비용) |
|---|---|---|---|
| H1 | 학습 레시피(증강·EMA·batch)가 가장 큰 병목이다 | hflip만 사용, 조기 과적합, 큰 seed 편차, T4 | rc_detector + 새 레시피 1회 (≈3 CU) |
| H2 | 용량·사전학습이 부족하다 | 0.32M params, T3 | COCO 사전학습 YOLO n급 fine-tune (≈3 CU/회) |
| H3 | 점수·할당 설계가 맞지 않는다 | cls×centerness로 점수가 낮음, 크기 구간 고정, small R 부진 | QFL/VFL + TAL/ATSS (Phase 2) |
| H4 | 320 해상도의 한계 | 320에서 32 px 미만 46%, 384에서 36% | 384×288 ReLU (rc_detector 기준 ≈65 ms [추정]) |
| H5 | 범용성 문제는 시점·근접·화질에서 온다 | 근접 4.8%, 눈높이 사진 위주 | E3·E4 기준선을 측정한 뒤 판단 |

## 6. Pi 4에서 빠른 구조: 설계 원칙 (실측 근거)

1. **활성화**: Conv와 합쳐지는 것만 씁니다(ReLU, ReLU6, LeakyReLU). SiLU·HardSwish·Softplus처럼 별도 커널로 도는 연산은 최소화합니다.
2. **해상도 배분**: 계산은 stride 8~32의 dense 3×3·1×1 conv에 싣습니다. stride 4(P2) 처리는 최소화합니다(현재 stride-4 계층이 24%).
3. **depthwise**: 고해상도에서는 메모리 병목이 되므로 저해상도에서만 쓰거나 dense로 바꿉니다. RepVGG식 구조(학습 때 다중 분기, 배포 때 단일 3×3)도 검토합니다.
4. **정밀도와 런타임**: FP32를 유지합니다. INT8 PTQ·XNNPACK·4번째 스레드·HardSwish는 기존 실측에서 이득이 없었으므로 쓰지 않습니다.
5. **지연 판단**: MAC가 아니라 **Pi 실측(rc_bench p50)**으로만 판단합니다. 미학습 가중치로 export해서 재면 0 CU로 구조 후보를 거를 수 있습니다(act probe로 이미 검증한 방법).
6. **입력 비율**: 차 카메라에 맞춰 4:3을 씁니다. 다른 프로젝트 카메라가 16:9라면 16:9 입력(예: 384×216)을 따로 검토합니다.

## 7. 후보 트랙

| 트랙 | 내용 | 장점 | 단점 |
|---|---|---|---|
| **A. rc_detector v2** (내 설계) | dense ReLU backbone(수업 모델에서 배운 점) + P3~P5(+얇은 P2) PAN-lite + GFL/QFL head + TAL 할당, 새 레시피, 증류 | 내 설계 계보 유지, Pi에 맞춘 최적화, 라이선스 자유 | 사전학습이 없어 증류와 데이터로 보완해야 함 |
| **B. COCO 사전학습 YOLO** (YOLO26n / YOLO11n / YOLOv8n) | ReLU로 바꿔 fine-tune, 320 또는 384 | 사전학습 덕분의 범용성, 검증된 파이프라인, 빠른 구축 | AGPL-3.0, SiLU 가중치를 ReLU로 바꿀 때의 손실이 미지수, Pi 지연 미측정, 내 설계가 아님 |
| (참고) NanoDet-Plus-m | ShuffleNetV2 + GFL, LeakyReLU, Apache-2.0, COCO 27.0 @320 | 라이선스 자유, ARM용 설계 | ORT에서 depthwise 효율이 미지수, 별도 코드베이스 |

YOLO 연산량 환산 [추정]: 공식 GFLOPs(640×640)를 320×240 픽셀 수로 환산하면 YOLOv8n ≈ 0.82 GMAC, YOLO11n ≈ 0.61, YOLO26n ≈ 0.51 GMAC입니다(YOLO26은 NMS가 없고 DFL을 제거했습니다). 수업 모델 수준의 효율이 나온다면 ReLU 버전은 50~80 ms 범위일 수 있습니다. Pi 4 공개 실측은 찾지 못했으므로 Phase 0-2에서 직접 잽니다. → 실측(320×256 입력): v8n 0.81 / 11n 0.63 / 26n 0.52 GMAC이고, ReLU 버전은 95 / 81 / 69 ms입니다([`LATENCY_MAP.md`](LATENCY_MAP.md)).

**확정 (Q1)**: 최종 모델은 A(`rc_detector v2`)만입니다. B는 Phase 1 진단 기준선과 Phase 3 증류 교사로만 씁니다. B가 더 높게 나와도 채택하지 않고, 격차를 원인 분석(사전학습, 용량, 할당·손실, 데이터)해 설계 인사이트로 기록합니다.

## 8. 평가 체계 (모든 모델 같은 조건)

| 셋 | 내용 | 쓰임 |
|---|---|---|
| E1 | v1_grouped valid 1,531장 전체 + 그룹 bootstrap 95% CI. 기존 Zoo 표와 비교하도록 765장(step 2) 값도 같이 기록 | 개발 중 주 지표 |
| E2 | clean-valid 235장(개발 중) / clean 509장(마지막에 1회, test 274장 포함) | teacher_fixed 대비 |
| E3 | 일반화: COCO val2017 person + CrowdHuman val(가시 박스, 군중·가림). **slice별 Recall**: 근접(박스 높이 ≥ 화면 60%), 상반신·잘림(h/w < 1.5 또는 가장자리 접촉), 실내 대리(침대·소파·TV·식탁 등 실내 물체가 같이 있는 COCO 이미지) | 범용성 (Q3: 현장 촬영 대신) |
| ~~E4~~ | ~~현장 Pi 카메라셋~~ — Q3에 따라 삭제. 차에서는 정성 확인(라이브 화면)만 | – |
| E5 | hard-negative 무인 장면 → 이미지당 오탐 | 현장 오탐 |
| T | v1_grouped test, 최종 후보 확정 후 1회 | 최종 기록 |

**지표**
- mAP50:95, AP50, AP75, best-F1(임계값)
- **Recall@Precision 0.75** (임계값과 무관한 지표)
- tiny/small/medium/large Recall (448×336 기준 프레임, 높이 기준)
- **발끝점 오차**: TP 박스의 |y2 예측 − 정답| / 박스 높이. 거리 추정이 박스 아래 변 중심을 쓰므로 넣습니다.
- 무인 장면 FP/이미지
- Pi p50·p95·CPU%

**판정 규칙**: seed 2개 이상의 평균을 쓰고, 차이가 bootstrap CI(대략 ±0.01~0.02)를 넘을 때만 개선으로 인정합니다. 최종 판단은 차와 같은 cv2 전처리 결과로 합니다.

**계약 테스트** (T7의 교훈)
1. target 인코딩 → 디코딩 왕복 시 IoU가 1에 가까운지
2. PyTorch와 ONNX의 출력 차이
3. 학습 전처리, eval_onnx, rc_car_v2 전처리가 일치하는지

## 9. KPI (Q5 확정, 기존 목표 대비)

| 지표 | 현재 (S1_HN2 320) | 기존 목표 | 제안 |
|---|---|---|---|
| Pi 추론 p50 (rc_bench, 3T) | 75 ms | ≤ 80 ms | **≤ 70 ms** (앱 전체 ≤ 80 ms, 여름·케이스 여유) |
| E1 mAP50:95 | 0.267 (Zoo step2·PIL) / **0.254** (새 E1 1,531장·cv2) | ≥ 0.32 | ≥ 0.32 (seed 2개 평균, 새 E1 기준) |
| E1 Recall | 0.485 @conf 0.30 (P 0.777) | ≥ 0.60 @conf 0.30 | **≥ 0.60 @ P ≥ 0.75** (점수 분포가 다른 모델끼리도 공정) |
| E1 small R (16~32 px) | 0.317 @0.25 / 0.216 @0.30 | ≥ 0.45 | ~~≥ 0.45~~ → **≥ 0.32** (best-F1 운영점; 2026-12-13 조정, 320×240·≤ 70 ms의 구조적 한계) |
| E1 AP75 | 0.212 | – | ≥ 0.27 (거리 추정용 박스 정밀도) |
| E2 vs teacher_fixed (cv2) | mAP 0.191 = 0.191, F1 0.508 < 0.582 | – | **mAP ≥ 0.23, best F1 ≥ 0.62** |
| E3 COCO mAP / slice Recall / 발끝점 오차 | mAP 0.148, 근접 0.80, 상반신·잘림 0.36, 실내 0.45, 발끝 0.041 (teacher 0.096 / 0.61 / 0.31 / 0.37) | "안정적 검출" | **확정 (12-10)**: mAP ≥ 0.25, 근접 ≥ 0.80 유지, 상반신·잘림 ≥ 0.45, 실내 ≥ 0.52, 발끝 중앙값 ≤ 0.04 (근거: PHASE2A_REPORT §6) |

## 10. 데이터 전략

1. **기본**: v1_grouped train에 hard-negative를 섞습니다(mosaic 안에서 negative로).
2. **범용성 보강** (Q3·Q6): COCO train2017에서 person 이미지만 골라 내려받습니다. annotation 기준으로 근접·실내·다양한 시점 위주 1~2만 장을 고르고, 긴 변 640으로 줄입니다(Drive 1~2 GB). 혼합 비율 0/25/50%는 E1·E3·E4 파레토로 정합니다.
   - **오염 검사**: `find_teacher_overlap.py` 방식(16×16 회색조, 좌우 반전 포함)으로 valid/test와 겹치는 이미지를 뺍니다.
3. ~~현장 데이터~~ (Q3에 따라 하지 않음): 근접·상반신은 COCO 서브셋과 확대 crop 증강으로, 카메라 화질은 blur·노이즈·JPEG 증강으로 대신합니다. 차체 높이(약 10 cm) 시점은 공개 데이터에 거의 없으므로 측정할 수 없는 한계로 기록합니다.
4. **기타 데이터**: CrowdHuman val은 평가 전용입니다. KITTI는 보류합니다.
5. **새 레시피의 증강**
   - mosaic (마지막 10 epoch는 끔)
   - 랜덤 스케일 0.5~1.5 + 확대 crop (근접·잘린 사람 생성)
   - HSV·밝기, blur·노이즈·JPEG 열화 (Pi 카메라 화질)
   - CoarseDropout (가림)
   - scale-aware copy-paste (작은 사람)

## 11. 단계별 계획과 CU 예산

### Phase 0 — 기반 (0 CU, 로컬 + Pi)

| # | 작업 | 산출물 |
|---|---|---|
| 0-1 | 이 문서 확정 | RESEARCH_SPEC.md |
| 0-2 | **Pi 지연 지도**: 미학습 가중치로 export한 후보 구조를 {320×240, 384×288} × {SiLU, ReLU}로 rc_bench·prof.py 측정. 후보는 rc_detector 변형 3~4종(P2 제거, tower 1단 등), dense-ReLU 하이브리드 2종, YOLOv8n/11n/26n, 선택으로 NanoDet-Plus | 지연 표 → 학습할 구조만 선정 |
| 0-3 | 평가 체계 E1~E5 구축, 현재 모델(S1_HN2, R33, teacher_fixed) 기준선 측정 | 기준선 표 |
| 0-4 | 데이터 파이프라인: COCO 부분 다운로드·축소·오염 검사, CrowdHuman val 변환, Drive 업로드 패키지 | zip + manifest |
| 0-5 | 통합 학습 코드: 설정 파일 하나로 백엔드(rc_detector v2 / Ultralytics), 활성화, 해상도, 손실, 증강, 증류를 제어. Colab 노트북은 Drive → `/content` 복사, 매 epoch Drive 체크포인트·자동 이어가기, AMP, EMA, 마지막 셀 `runtime.unassign()`. 계약 테스트 포함 | 코드 + `train_colab.ipynb` |
| 0-6 | 로컬 CPU에서 10장 1 epoch → ONNX → eval_onnx 통과 | 스모크 로그 |

### Phase 1 — 진단 기준선 (≤ 12 CU, Q8 확정)

> **확정(12-08)**: 아래 B1~B4 대신 [`TRAINING_GUIDE.md`](TRAINING_GUIDE.md) §3의 8개 run(A~E, ref, yolo26n, yolo26n_relu)을 36 epoch로 스크리닝해 상위 2~3개를 고릅니다. 판정 논리(레시피 효과 = ref vs 이전 v1, 사전학습·용량 효과 = YOLO vs A~E)는 그대로입니다.

| run | 내용 | 답하는 질문 |
|---|---|---|
| B1 | 사전학습 YOLO(0-2에서 가장 빠른 n급) SiLU, 320 fine-tune | 사전학습·용량의 상한 |
| B2 | B1과 같고 ReLU | ReLU 전환의 정확도 비용 |
| B3 | rc_detector(현 구조) ReLU + 새 레시피, scratch | 레시피 효과 (H1) |
| B4 (선택) | 0-2에서 고른 A 트랙 프로토타입 | 내 설계 v2의 출발점 |

- **판정**: B3 ≈ B1이면 레시피가 병목이므로 A 트랙에 집중합니다. B1 ≫ B3(+0.05 이상)이면 사전학습·용량이 병목이므로 증류와 사전학습 활용 비중을 늘립니다.
- **예산 보정**: 첫 세션에서 CU/h와 epoch당 시간을 실측하고(T4 vs L4), 이후 예산을 다시 계산합니다.

### Phase 2 — 본학습 + 정밀 튜닝 (≤ 40 CU, Q8: 상위 2~3개 × 100+ epoch)

선택한 트랙에서 ≤ 70 ms 안에 드는 조합을 탐색합니다.
- 해상도(320 vs 384)
- P2 유무, head 경량화
- QFL/VFL, CIoU, 할당 방식
- 소형 객체 증강, COCO 혼합 비율
- multi-scale 학습: 한 가중치를 여러 입력 크기로 export해도 되는지 E1로 검증

결과는 Pi 실측 정확도·속도 파레토로 정리합니다.

### Phase 3 — 증류와 확정 (≤ 30 CU)

1. **증류 교사**: train(+COCO)만으로 학습한 YOLO11s/m 640급(≈4~6 CU) 또는 R33(0 CU). 수업 모델은 쓰지 않습니다(T6).
2. 상위 2개 후보 × seed 2를 학습합니다.
3. test 1회, clean 509 1회 평가합니다.
4. Pi 최종 벤치(rc_bench, prof.py, 온도·`get_throttled`)를 돌립니다.
5. EVAL_THR로 운영 임계값을 정합니다.
6. Zoo와 `rc_car_v2`에 등록합니다.

**예비 14.63 CU** (Q8 재배분: Phase 1 ≤ 12, Phase 2 ≤ 40, Phase 3 ≤ 30): 끊김·재실행, 그리고 Phase 2 확장에 씁니다.

## 12. 결정 기록

2026-12-08 사용자가 Q1~Q7을 모두 답했습니다. 내용은 §0에 있습니다.

2026-12-10 Phase 2a 판정 규칙(PHASE1_REPORT §3)에 따라 Phase 2b 레시피를 AdamW(lr 0.002, batch 64)로 정했습니다. 근거는 PHASE2A_REPORT.md에 있습니다.

2026-12-10 사용자가 Phase 2b 판정 규칙을 승인하고, E3 KPI 확정을 맡겼습니다. mAP 목표는 0.18에서 0.25로 올렸습니다. 36 epoch 모델이 이미 0.219를 냈기 때문이며, 0.25는 E1 목표와 같은 배율입니다. 나머지 E3 목표는 제안값을 유지합니다. 근거는 PHASE2A_REPORT.md §6에 있습니다.

2026-12-12 Phase 2b 결과에 판정 규칙을 적용했습니다. 공식 E1은 C 0.323, D 0.318, B 0.301입니다(Colab 640 조건 C 0.328, D 0.325, B 0.308). C는 규칙으로 확정했습니다. D와 B는 차이가 0.017로 0.02 미만이라 미리 정한 타이브레이크로 갔고, 결과는 D 2 : B 1이었습니다. 그러나 D의 E3 근접 R이 0.702로 하한선 KPI(≥ 0.80)에 크게 못 미쳐, 사용자가 두 번째 후보를 B로 정했습니다. 이후 판정은 하한선 KPI를 먼저 확인한 뒤 순위를 비교합니다. 100 epoch 이득은 +0.026으로 기준 이상이므로 100 epoch를 유지합니다. 과적합 신호는 없습니다. Colab 잔량은 53.56 CU이고, 2a + 2b에 24.7 CU를 썼습니다(실측 소모율 1.36 CU/h). 근거는 PHASE2B_REPORT.md에 있습니다.

2026-12-13 Phase 3 결과에 미리 정한 규칙(PHASE2B_REPORT §5, PHASE3_REPORT §0)을 적용했습니다. 공식 평가의 seed 평균은 C가 E1 0.331, E3 0.256이고, B가 E1 0.325, E3 0.257입니다. 두 후보 모두 하한선 KPI를 통과했고, KPI 충족 수가 B 9개, C 8개라서 최종 후보는 B입니다. 배포 seed는 공식 E1이 높은 p3_kd_B_s1입니다. 그 뒤 E2final과 T를 한 번 쟀습니다(B 평균 T 0.317, E2final 0.277, S1_HN2보다 +0.072, +0.085). 운영 임계값의 기본값은 0.25이고, 차에서 확인한 뒤 확정합니다. Pi 4 실측은 B_s1 58.6 ms, S1_HN2 73.7 ms입니다. Phase 3에 25.23 CU를 썼고 28.33 CU가 남았습니다. 근거는 PHASE3_REPORT.md에 있습니다.

2026-12-13 사용자가 E1 small R 목표를 ≥ 0.45에서 ≥ 0.32로 조정했습니다(2026-12-10 재검토 메모의 결론). 320×240 입력과 Pi 4 ≤ 70 ms 제약에서는 구조적 한계로 0.45에 닿지 못하기 때문입니다. 70 ms 안의 어떤 모델도 넘지 못했고, 가장 높은 값은 p2b_D 0.417이었습니다. 이 조정은 최종 후보 판정(B) 뒤에 했으며, 판정 결과는 바뀌지 않습니다. 조정한 목표로 세면 B는 10/12, C는 9/12입니다.

## 13. 위험과 대응

- **YOLO-ReLU가 70~80 ms 안에 들어오지 않을 수 있습니다.** 0-2에서 먼저 확인합니다(0 CU).
- **현장 데이터 없음 (Q3)**: 실내·근접 일반화는 COCO·CrowdHuman 대리 slice로만 판단합니다. 차체 높이 시점의 성능은 정량 측정이 불가하며, 차에서 정성 확인만 합니다.
- **CU 유효기간**: Pay-As-You-Go 구매분은 유효기간(90일로 알고 있음)이 있으니 확인이 필요합니다.
- **세션 끊김**: 무구독 Colab은 세션이 끊길 수 있으므로 매 epoch 체크포인트와 자동 이어가기가 필수입니다. 노트북 탭은 열어 둡니다.
- **라벨 품질**: VOC·Roboflow 라벨에서 작은 사람이 빠졌을 수 있습니다. 0-3에서 tiny 박스 표본을 눈으로 점검합니다.
- **seed 편차**(0.03~0.05)가 효과 크기보다 클 수 있습니다. 판정 규칙(§8)을 지킵니다.

## 14. 출처

- 저장소: `rc_car_v2/docs/SPEC_V2.md`(당시 루트 `SPEC.md`) §14~16, `07_post-project/2026-12-06_pi4-model-zoo/{README,RETRAINING_GUIDE,TEACHER_BASELINE}.md`, `results/{act_probe_latency.csv, pi4_profile.txt}`
- 코드: `01_model-development/2026-08-12_custom-anchor-free-detector/src/rc_detector/` (backbone, fpn, head, assignment, losses, metrics, dataset, training)
- 실험: `02_training-experiments/*` (round1~3, R22~R50, hard-negative), `06_retrospective/*` (D5·D8·D9·D10, R46 오류 분석), `05_final-release/2026-08-20_tail004/{MODEL_CARD,INTEGRATION_CONTRACT}.md`, `04_team-integration/.../PERSON_DISTANCE_ESTIMATION.md` (발끝점 = 박스 아래 변 중심)
- 로컬 보관소: `Desktop/folder/2026_01/deeplearning/` (v1_grouped, `split_manifest.csv`, 수업 노트북 `00_FINAL_RELEASE/class model/`, `06_datasets/`)
- 외부: YOLO26 사양 [Ultralytics docs](https://docs.ultralytics.com/models/yolo26/), [YOLO26 vs YOLO11](https://docs.ultralytics.com/compare/yolo26-vs-yolo11); Colab CU 소모율 [McCormick 2026](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/), [flaviocopes](https://flaviocopes.com/google-colab.md); NanoDet-Plus 사양 [RangiLyu/nanodet](https://fr.github.com/RangiLyu/nanodet)
