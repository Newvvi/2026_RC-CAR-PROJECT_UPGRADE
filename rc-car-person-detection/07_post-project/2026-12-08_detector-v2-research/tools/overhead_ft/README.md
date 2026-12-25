# overhead_ft: 전시용 시야 채점과 추가 학습

현행 모델 `p3_kd_B_s1`을 전시 카메라 영상으로 채점하고, Recall이나 Precision이 0.95보다 낮을 때만 이어 학습합니다.
카메라 높이는 정해 두지 않았습니다. `--height`는 메모일 뿐이고, 어떤 계산에도 쓰지 않습니다.

```mermaid
flowchart LR
  V[시험 영상] --> F[extract_frames] --> D[draft_labels] --> L[review_labels] --> S{score_overhead}
  S -- 둘 다 0.95 이상 --> OK[그대로 사용 · 단위 0]
  S -- 임계값만 바꾸면 통과 --> T[임계값 변경 · 단위 0]
  S -- 미달 --> P[make_ft_data] --> C[코랩 노트북 run_ft] --> S2[score_overhead · 안 쓴 영상] --> B[compare_to_baseline]
```

## 사람 영상은 저장소 밖에만
- 데이터 폴더 기본값은 `~/rc_overhead_data`입니다. Git 저장소 안의 경로를 넣으면 모든 도구가 멈춥니다. 이 검사를 끄는 옵션은 없습니다.
- `python -s tools/overhead_ft/guard.py`는 `.gitignore`가 막는지, 커밋될 수 있는 사진·영상·라벨·가중치가 있는지 확인합니다. `--install-hook`을 붙이면 커밋할 때마다 자동으로 검사합니다.

## 1. 채점 (PC, 단위 0)
```
python -s tools/overhead_ft/extract_frames.py D:/cam/clip1.mp4 D:/cam/clip2.mp4 D:/cam/clip3.mp4
python -s tools/overhead_ft/draft_labels.py          # yolo26x가 초안을 만듦 (ultralytics 필요, 처음 한 번 내려받음)
python -s tools/overhead_ft/review_labels.py         # 브라우저에서 확인 · 수정 (Space = 확인하고 다음)
python -s tools/overhead_ft/score_overhead.py        # 판정: 종료 코드 0 통과 / 1 미달 / 2 판정 불가
```
- 라벨을 만들기 전에 빨리 보려면 `extract_frames.py ... --persons 2`처럼 화면 속 사람 수를 적습니다. 이때는 임시 점수만 나오고 통과 판정은 하지 않습니다.
- 채점하는 세션의 모든 사진을 확인해야 통과·미달이 나옵니다. 한 장이라도 남으면 점수는 참고로 보여 주고 판정은 보류합니다. 다 확인한 세션만 채점하려면 `--sessions clip1 clip2`를 씁니다.
- 채점 전처리는 클린룸 파이(`pi/vision/detector.py`)와 같습니다(448×336 축소 → 320×240, 임계값 0.25, NMS 0.5).
- `p3_kd_C/model.onnx`(384×288)처럼 이미 있는 모델도 `--model`로 함께 채점할 수 있습니다. 추가 학습 전에 먼저 해 보세요.
- 영상은 따로 찍은 것으로 3개 이상 필요합니다. 같은 영상을 학습과 최종 채점에 함께 쓰지 않기 위해서입니다.

## 2. 추가 학습 (코랩, 미달일 때만)
```
python -s tools/overhead_ft/make_ft_data.py          # 영상 단위로 학습 / 선택 / 최종 채점으로 나눔
python -s tools/pack_code.py                         # 코드 zip 다시 만들기
```
1. Drive `MyDrive/rc_v2/`에 `rc_v2_overhead.zip`, `rc_v2_code.zip`, `rc_v2_data.zip`, `init/rc_v2_p3_kd_B_s1_best.pt`를 둡니다.
2. `train_overhead_colab.ipynb`를 T4로 열고 `CU_LEFT`에 화면의 남은 단위를 적은 뒤 Ctrl+F9를 누릅니다.
3. `runs_oh/oh_ft_B/model.onnx`를 받아 `score_overhead.py --model`로 최종 채점합니다. 학습에 쓴 영상은 자동으로 빠집니다.

- 한 번 학습 묶음에 넣은 영상은 다시 만들어도 최종 채점용이 되지 않습니다. 기록은 데이터 폴더의 `ft_history.json`에 남고, 앞에서 정한 최종 채점용 영상은 그대로 유지됩니다. 묶음만 만들고 학습은 하지 않았다면 `--last-unused`로 그 기록을 뺍니다.
- 학습 사진이 바뀌면 `runs_oh/oh_ft_B` 폴더의 이름을 바꾼 뒤 실행합니다. 그대로 두면 옛 결과와 섞이지 않도록 시작하지 않습니다.

| 설정 | 입력 | 예상 단위 (여유 30% 포함) |
|---|---|---:|
| `oh_ft_B` (기본) | 320×240 | 1.3 |
| `oh_ft_B_384` | 384×288 | 1.7 |
| `oh_ft_B_448` | 448×336 | 2.0 |

예상값은 Phase 3 실측(T4 1.36 CU/h, 샘플당 8.0 ms)에 CPU에서 잰 데이터 읽기 시간 비율을 곱한 추정이고, 이 설정으로 GPU에서 재 본 적은 없습니다.

- **예산**: 단위를 더 사지 않는 것이 전제입니다. `CU_LEFT - CU_RESERVE` 안에서 끝나지 않는 학습은 시작하지 않습니다. 중간에 멈춰도 가장 좋은 epoch을 ONNX로 남깁니다.
- **메모리**: `cache=False`, `workers=1`이고, run 사이에 `gc.collect()`와 `torch.cuda.empty_cache()`를 부릅니다. 이어받을 때 `last.pt`에 남은 옛 cache·workers 값은 무시하고, 학습률 같은 학습 설정이 다르면 멈춥니다.
- **잊어버림 방지**: 예전 사진(v1, COCO)을 45% 섞고, 예전 검증셋 mAP가 0.02 넘게 떨어진 epoch은 고르지 않습니다. 그런 epoch이 더 좋았다면 `model_any.onnx`로 따로 남깁니다.
- `data.cache=jpeg`(디스크 캐시, RAM 아님)를 `EXTRA_SET`에 넣으면 데이터 읽기가 2배쯤 빨라지지만, 기본은 끕니다.

## 3. 진단과 비교
```
python -s tools/diagnose_errors.py --set e1 e2dev                          # E1 · E2dev 원인 분해 (사진이 있는 PC에서)
python -s tools/compare_to_baseline.py runs_oh/oh_ft_B/model.onnx --overhead %USERPROFILE%/rc_overhead_data
python -s tools/smoke_overhead.py --best C:/.../rc_v2_p3_kd_B_s1_best.pt   # 전체 흐름 스모크 (CPU, 그린 그림만 사용)
```
