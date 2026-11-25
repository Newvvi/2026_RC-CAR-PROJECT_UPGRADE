# 전시회 설명 자료와 인공지능 수업 연결 (2026-11-25)

2026-11-25 동아리 전시회에서 AI 파트를 설명하기 위해 만든 자료와, 같은 학기 인공지능 수업의 개념을 rc_detector 코드에 연결해 다시 공부한 내용을 정리한다.

## 1. 전시회 자료

원본은 claude.ai에서 만든 비공개 자료라 저장소에는 PDF로 내보내 보관한다.

| 파일 (이 폴더에 넣을 이름) | 내용 | 용도 |
|---|---|---|
| `exhibition_one_page.pdf` | 한 장 요약: 데이터 → 구조 → 실험 → 경량화 → 배포 → 성능·한계 6칸 | 관람객에게 보여주며 설명 |
| `exhibition_qna_deck.pdf` | 현장 Q&A 정리집 18장 (질문 16개, 슬라이드마다 표·그림) | 질문 번호로 바로 펼치기 |
| `exhibition_explainer_deck.pdf` | 일반인용(1~6) + 전공자용(7~20) 설명 슬라이드 | 깊은 질문 대응 |
| `course_one_page.pdf` | 인공지능 수업 0~6단계 한 장 요약 | 수업 개념 복습 |
| `course_lecture_notes.pdf` | 수업 × 모델 강의 노트 전체판 | 개념 학습 기록 |

전시회에서 설명 대상은 두 부류였다.

- **일반 관람객(교무처 등):** "카메라 화면에서 사람을 찾아 박스를 치는 작은 AI", 영상은 저장하지 않고 숫자만 기록, 얼굴을 알아보지 않음.
- **전공자·현업자:** 제약 → 설계 → 데이터 감사 → 실험 → 해상도 선택 → 선택적 INT8 → 한계 순서.

## 2. 인공지능 수업 개념과 코드의 연결

수업의 큰 그림은 **원시 데이터 → 배열 → 전처리·특징 추출 → 모델 → 평가**다.

| 단계 | 수업 | rc_detector에서 | 위치 |
|---|---|---|---|
| 0 전체 지도 | 1장 Min-Max, 2장 RGB 배열·채널 분해 | `/255`는 min 0·max 255인 Min-Max, `(H,W,3)` → `(3,336,448)`, 반전 시 박스도 함께 | `dataset.py` 111~128 |
| 1 AI·ML·DL | 2장 그레이스케일·threshold = 사람이 만든 특징 | 지도학습 객체 탐지, 학습되는 건 약 32만 개, threshold·NMS·letterbox는 규칙 | `backbone.py` 21~33 |
| 2 군집화·회귀·분류 | 후반부 세 문제 유형 | 칸마다 분류 1 + 품질 1 + 회귀(LTRB) 4, 12,502칸. k-means는 선생님 계열 v2 anchor에만 | `head.py` 42~44, 82 |
| 3 신경망 기초 | 회귀 ↔ MSE, 분류 ↔ Cross-Entropy | 1×1 합성곱 = 칸마다 퍼셉트론, SiLU/Sigmoid/Softplus, Focal + GIoU, AdamW·cosine, best.pt | `losses.py`, `training.py` 128~143 |
| 4 CNN 구조 | 2장 채널 = 입력 채널 | 출력 = ⌊(n+2p−k)/s⌋+1, (3,336,448) → (160,11,14), DS 블록 38,592 vs 일반 82,944, 풀링 대신 stride 2 | `backbone.py` 111~115, `fpn.py` 74 |
| 5 CNN 계보 | 분류 → 탐지 (수업 외) | MobileNetV2 블록 + ResNet + FPN + FCOS + Focal, 처음부터 학습 vs 전이학습 | — |
| 6 평가 | 1장 read_csv·groupby, 분류 지표 | TN이 없어 정확도 미사용, mAP, 과적합 진단 | [`../2026-11-25_r46-error-analysis`](../2026-11-25_r46-error-analysis/) |

명암 증강은 낮 운동장 환경을 가정해 제외했다. 추가한다면 uint8 오버플로를 피해 `np.clip(arr.astype(np.int16) + c, 0, 255).astype(np.uint8)`로 쓴다.
