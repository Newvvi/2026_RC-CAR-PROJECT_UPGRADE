# 학습 가이드 (Phase 0-4 산출물)

## 1. 데이터 패키지 만들기 (로컬, 한 번)

```powershell
cd C:\Users\Parkj\2026_RC-CAR-PROJECT_UPGRADE\rc-car-person-detection\07_post-project\2026-12-08_detector-v2-research
C:\Users\Parkj\.venvs\rc-v2\Scripts\python.exe -s tools\prepare_coco_person.py
C:\Users\Parkj\.venvs\rc-v2\Scripts\python.exe -s tools\pack_code.py
```

**prepare_coco_person.py**
- 걸리는 시간: 약 20~30분(인터넷 속도에 따라 다름).
- 작업 폴더: `C:\Users\Parkj\Desktop\folder\2026_01\deeplearning\01_model\data\processed\rc_v2_build\`
- 동작:
  - COCO annotations(241 MB)를 받습니다.
  - 근접 30%, 상반신·잘림 25%, 실내 20%, 일반 25% 비율로 person 이미지 15,000장을 고릅니다.
  - 사람이 없는 장면 1,500장을 hard negative로 받습니다.
  - valid/test와 겹치는 이미지를 걸러냅니다(16×16 signature).
  - v1_grouped train/valid를 긴 변 640으로 줄입니다(Pi 카메라와 같은 스케일).
  - 결과를 zip으로 묶습니다.
- 결과물
  - `rc_v2_build\rc_v2_data.zip`: 약 3.5 GB, Drive 업로드용.
  - `rc_v2_build\coco_val_person\`: E3 평가용, 로컬 전용. 2,686장.
  - v1_grouped/test는 zip에 넣지 않습니다. 최종 평가 때 로컬에서 한 번만 씁니다.
- 끊겨도 다시 실행하면 이미 받은 파일은 건너뜁니다.
- 옵션은 `--help`로 봅니다. 예: `--positives 12000 --negatives 1200`

**pack_code.py**: `dist\rc_v2_code.zip`(약 55 KB)을 만듭니다.

**업로드**: Google Drive `MyDrive/rc_v2/` 폴더에 `rc_v2_data.zip`과 `rc_v2_code.zip` 두 파일을 올립니다.

## 2. Colab 실행
1. `train_colab.ipynb`를 Colab에서 엽니다. Drive에 올린 뒤 더블클릭하거나 파일 업로드로 엽니다.
2. `런타임 > 런타임 유형 변경 > T4 GPU`를 선택합니다.
3. **Ctrl+F9**를 누르고 Drive 접근 팝업을 승인합니다.

이후는 자동입니다.
- 데이터를 `/content`로 복사합니다.
- run마다 첫 epoch 전에 JPEG 캐시를 만듭니다(해상도당 약 1분, 같은 해상도는 재사용).
- 기본 8개 run을 순서대로 학습합니다.
- run마다 `MyDrive/rc_v2/runs/<run>/`에 `last.pt`(매 epoch), `best.pt`, `log.jsonl`, `train.log`, `model.onnx`, `done.json`을 남깁니다.
- `runs/summary.csv`에 요약을 씁니다.
- 마지막에 런타임을 자동 반납합니다.

**끊겼을 때**: 같은 노트북에서 다시 Ctrl+F9를 누르면 됩니다. 끝난 run은 건너뛰고, 진행 중이던 run은 다음 epoch부터 이어갑니다.

**CU 확인**: 각 epoch 로그에 `projected: X h left (~Y CU on T4)`가 찍힙니다. 첫 run의 1~2 epoch에서 예상보다 크면 `EXTRA_SET = ["data.samples_per_epoch=12000"]`처럼 줄이고 다시 실행합니다.

## 3. Phase 1 스크리닝 (확정, 목표 ≤ 12 CU)

| run | 모델 | 입력 | Pi 4 p50 | 설정 파일 |
|---|---|---|---:|---|
| A | d_n_dw_p2 | 320×240 | 53.1 ms | `configs/p1_A.json` |
| B | d_n | 320×240 | 59.5 ms | `configs/p1_B.json` |
| C | d_t_p2 | 384×288 | 59.3 ms | `configs/p1_C.json` |
| D | d_n_dw | 384×288 | 60.4 ms | `configs/p1_D.json` |
| E | d_t_dw | 448×336 | 48.6 ms | `configs/p1_E.json` |
| ref | v1_relu (v1 구조 + 새 레시피) | 320×240 | 46.8 ms | `configs/p1_ref.json` |
| YOLO | yolo26n (COCO 사전학습, SiLU) | 320 (export 320×256) | 84.0 ms | `configs/p1_yolo26n.json` |
| YOLO | yolo26n ReLU (사전학습 가중치로 시작) | 320 (export 320×256) | 68.5 ms | `configs/p1_yolo26n_relu.json` |
| (선택) | yolo11n SiLU | 320 | 95.4 ms | `configs/p1_yolo11n.json` |

**공통 조건**: 36 epoch.
- **epoch 구성**: v1 train 12,322장 전부 + COCO 30%(그중 10%는 사람 없는 장면) = epoch당 17,603 샘플, batch 64.
- **증강**: mosaic 0.8(마지막 5 epoch는 끔), scale 0.5~1.5, 근접 확대 crop 0.3, HSV/명암, blur·노이즈·JPEG 열화, CoarseDropout 0.25.
- **최적화**: SGD 0.01, warmup 2 epoch 후 cosine, EMA, AMP.
- **손실**: TAL 할당(중심 반경 2.5 stride) + QFL + CIoU.

**예상 비용**: 로컬에서 잰 데이터 처리 속도(캐시 적용 후 320 기준 2.5 ms/샘플, 448 기준 4.9 ms/샘플)와 T4 연산량을 바탕으로, run당 약 40~60분(0.8~1.2 CU), 8개 합계 약 7~10 CU로 추정합니다. 실측은 첫 세션 로그로 확인합니다.

**선정 방법**: E1 mAP50:95 / best-F1 / small R, 그리고 Pi 지연을 함께 봅니다. 상위 2~3개를 본학습(100+ epoch)과 KD로 넘깁니다.

## 4. 설정 파일 (`configs/*.json`)

설정 파일은 `"base": "base.json"`을 상속하고, 바꿀 키만 적습니다. 노트북의 `EXTRA_SET`이나 CLI `--set a.b=값`으로도 덮어쓸 수 있습니다.

| 블록 | 키 | 뜻 |
|---|---|---|
| (최상위) | `backend` | `rc`(자체 모델) 또는 `yolo`(Ultralytics 기준선·교사) |
| `model` | `preset`, `overrides` | `config.py`의 PRESETS 이름과 부분 수정. 예: `{"neck": {"channels": 56}}` |
| `yolo` | `arch`, `act`, `pretrained`, `cache` | `yolo26n`/`yolo11n`…, `silu`/`relu`, COCO 사전학습 가중치 사용 여부, `"ram"` 캐시 |
| `input` | `w`, `h` | 학습 = export 해상도(4:3). YOLO는 32의 배수로 올림 |
| `data` | `coco_ratio`, `neg_ratio`, `samples_per_epoch`, `workers`, `cache`, `cache_dir`, `limit` | COCO 혼합 비율, COCO 중 negative 비율, epoch 크기(0 = v1 전부 + 비율), JPEG 캐시(`"jpeg"`/`"none"`), 스모크용 장수 제한 |
| `aug` | `mosaic`, `close_mosaic`, `scale`, `translate`, `flip`, `zoom_crop`, `zoom_ratio`, `hsv`, `contrast`, `blur`, `noise`, `jpeg`, `jpeg_q`, `dropout`, `dropout_holes`, `dropout_size` | mosaic 확률과 끄는 시점, 크기 변화, 근접 확대(사람 키 / 화면 높이), 밝기(`hsv`의 V)·명암, 열화, 가림 |
| `train` | `epochs`, `batch`, `optimizer`, `lr`, `momentum`, `weight_decay`, `warmup_epochs`, `warmup_bias_lr`, `lr_final`, `ema`, `ema_tau`, `amp`, `grad_clip`, `seed`, `eval_every`, `eval_last` | warmup 후 cosine(`lr_final` = 마지막 lr 비율), EMA 감쇠와 램프 |
| `loss` | `w_cls`, `w_box`, `qfl_beta`, `assigner.{topk, alpha, beta, center_radius}` | QFL·CIoU 가중치, TAL 파라미터 |
| `kd` | `enabled`, `labels`, `weight`, `min_score` | 교사 박스 기반 KD. `tools/kd_labels.py`가 만든 `kd_labels.json` 사용 |
| `export` | `opset` | ONNX opset(17) |

## 5. Phase 3 KD 흐름 (미리 준비됨)
1. 교사를 학습합니다. 예: `configs/`에 `{"backend": "yolo", "yolo": {"arch": "yolo11s"}, "input": {"w": 640, "h": 480}}` 형태로 설정을 추가하고 노트북으로 돌립니다.
2. 노트북 설정에서 `KD_TEACHER = "/content/drive/MyDrive/rc_v2/runs/<teacher>/weights/best.pt"`를 지정합니다. `kd_labels.json`이 한 번 만들어져 Drive에 보관됩니다.
3. 학생 설정에 `"kd": {"enabled": true}`를 넣어 학습합니다.

수업 모델(teacher_*)은 교사로 쓸 수 없습니다. `kd_labels.py`가 거부합니다.

## 6. 로컬 검증
```powershell
python -s tools\contract_tests.py                              # 계약 테스트 (전처리 = rc_car_v2, 디코딩 왕복, PyTorch = ONNX)
python -s tools\smoke_pipeline.py --data <rc_v2_data가 있는 폴더> --work <임시 폴더>   # Colab 흐름 전체 스모크
python -s tools\eval_v2.py --set e1 runs\p1_A\model.onnx ...   # 학습 결과를 같은 방식으로 평가
```
