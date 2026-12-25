# detector v2 연구 (2026-12-08 ~ 12-13, 완료)

> **이어지는 곳:** 이 연구의 코드와 결과를 [클린룸 저장소의 `ai-model/`](https://github.com/Newvvi/2026_27_CLEANROOM-ENV-CONTROL/tree/main/ai-model)로 옮겨 이어서 개발합니다. 여기 수치는 연구가 끝난 시점 그대로입니다.

Raspberry Pi 4에서 **p50 ≤ 70 ms**로 도는 자체 설계 사람 검출기 rc_detector v2를 만드는 연구입니다. 목표는 차 배포 모델 S1_HN2(75.3 ms)를 대체하는 것입니다. YOLO는 비교군과 KD 교사로만 씁니다(RESEARCH_SPEC §0).

> **결론:** 직접 설계한 B 모델(`p3_kd_B_s1`)이 차의 S1_HN2보다 모든 평가셋에서 정확하고(E1 mAP 0.254 → 0.325, test 0.245 → 0.317) 약 15 ms 빠릅니다(73.7 → 58.6 ms). 결과만 보려면 [FINAL_REPORT.md](FINAL_REPORT.md) §1~2를 읽으면 됩니다. 차 설정에 등록해 집에서 차로 동작을 확인했고, 기본 모델은 바꾸지 않았습니다.

**평가셋 이름:** E1 = 검증셋 1,531장, E2dev / E2final = 선생님 모델도 학습하지 않은 사진 235장 / 509장, E3 = COCO 일반 사진 2,686장, T = test 1,531장(1회만 사용).

## 단계별 결과

| 단계 | 상태 | 핵심 결과 | 문서 |
|---|---|---|---|
| Phase 0 기준선·지연 지도 | ✅ | S1_HN2 E1 0.254 / E3 0.148, Pi 4 지연 지도 | BASELINES.md, LATENCY_MAP.md |
| Phase 1 스크리닝 (36 ep) | ✅ | 후보 B·D·C, YOLO와 큰 격차 → 원인은 옵티마이저 | PHASE1_REPORT.md |
| Phase 2a 옵티마이저 점검 | ✅ | AdamW로 +0.072, **차 모델을 E1·E2dev·E3 모두에서 넘음** | PHASE2A_REPORT.md |
| E3 KPI 확정 | ✅ | mAP ≥ 0.25, 상반신·잘림 ≥ 0.45, 실내 ≥ 0.52 | PHASE2A_REPORT.md §6 |
| Phase 2b 본학습 (100 ep) | ✅ | 공식 E1 C 0.323(KPI 첫 충족) · D 0.318 · B 0.301, 차 모델보다 E3 +0.08~0.10. 100 ep 유지, 과적합 없음 | PHASE2B_REPORT.md |
| Phase 3 KD + seed 2 | ✅ | **최종 B (`p3_kd_B_s1`)**. seed 평균 E1 0.325, E3 0.257, T(test) 0.317, KPI 10/12(small R 목표 조정 후, 원래 기준 9/12). KD 효과 +0.023, 25.23 CU 사용 | PHASE3_REPORT.md |
| Pi 4 / Pi 5 최종 벤치·배포 | ✅ Pi 4 벤치 · ⏹ 전환·Pi 5는 하지 않음 | Pi 4: B_s1 58.6 ms, S1_HN2 73.7 ms(같은 날). 운영 임계값 기본 0.25. 차 등록 완료(12-13 `93d7033`), 기본 모델 전환은 하지 않음 | PI_DEPLOY_GUIDE.md §5, PHASE3_REPORT.md §5–6 |

## 문서

| 문서 | 내용 |
|---|---|
| [RESEARCH_SPEC.md](RESEARCH_SPEC.md) | 계획, 사용자 결정(§0, §12), KPI(§9), 단계별 CU 예산(§11) |
| [BASELINES.md](BASELINES.md) | 평가 방식(E1, E2, E3, bootstrap CI), 기준선(S1_HN2, 수업 모델) |
| [LATENCY_MAP.md](LATENCY_MAP.md) | Pi 4 지연 지도(구조·입력별 p50), 측정 조건 |
| [TRAINING_GUIDE.md](TRAINING_GUIDE.md) | Colab 학습 방법 |
| [PHASE1_REPORT.md](PHASE1_REPORT.md) | Phase 1 결과와 판정 |
| [PHASE2A_REPORT.md](PHASE2A_REPORT.md) | Phase 2a, 로컬 평가(CI), 학습 곡선, E3 KPI, 2b 판정 규칙 |
| [PHASE2B_REPORT.md](PHASE2B_REPORT.md) | Phase 2b 결과, 규칙 적용(Phase 3 후보), CU 실측·재추정, Phase 3 설정 |
| [PHASE3_REPORT.md](PHASE3_REPORT.md) | Phase 3 결과: KD 효과, seed 평균 판정(최종 B), E2final·T(1회), 운영 임계값, Pi 4 최종 벤치 |
| [PI_DEPLOY_GUIDE.md](PI_DEPLOY_GUIDE.md) | Pi 4/5 벤치마크 절차, rc_car_v2 등록·롤백 |
| [FINAL_REPORT.md](FINAL_REPORT.md) | **최종 보고서** (먼저 읽을 문서) |

## 폴더

```
configs/        학습 설정 (base.json + p1_*, p2a_*, p2b_*, p3_kd_*, smoke_*)
src/rc_detector_v2/   모델·데이터·손실·학습·평가 코드
tools/          eval_v2.py (단일 평가), eval_runs.py (runs/ 일괄 + 짝지은 CI), seed_mean.py (seed 평균 + 평균끼리 짝지은 CI),
                kd_labels.py (KD 라벨),
                pack_code.py (Colab 코드 zip), smoke_pipeline.py / contract_tests.py (로컬 검증),
                pi_bench.sh (Pi 벤치), prepare_coco_person.py (데이터 패키지), latency_map/ (지연 지도),
                dataset_stats.py / video_leak.py (데이터 통계·장면 누수 점검), smoke_model.py (프리셋별 모델 스모크)
results/        eval/*.jsonl (평가 원본), phase*_summary.csv, latency_*, pi/ (Pi 벤치 결과)
train_colab.ipynb     Colab 원클릭 학습 (RUNS, KD_TEACHER 설정)
dist/           rc_v2_code.zip (git 제외, pack_code.py로 재생성)
```

학습 산출물(`runs/`, `*.pt`, `*.onnx`, `*.npz`, `kd_labels*.json`)과 데이터 zip은 git에서 제외합니다. Drive와 Desktop에만 둡니다. 최종 배포 ONNX는 zoo 폴더(`../2026-12-06_pi4-model-zoo/models/`)에 넣어 추적합니다.

## 실행 순서

1. **Colab 학습**
   - PC에서 `python -s tools/pack_code.py`로 코드 zip을 만듭니다.
   - `rc_v2_code.zip`을 `MyDrive/rc_v2/`에 올립니다.
   - `train_colab.ipynb`에서 `RUNS`를 정하고 Ctrl+F9로 실행합니다. Phase 3에서는 `KD_TEACHER`도 설정합니다.
2. **로컬 평가**
   - Drive의 `runs/`를 내려받습니다.
   - 다음 명령을 `--set`을 e1, e2dev, coco로 바꿔 세 번 돌립니다.
     ```
     python -s tools/eval_runs.py RUNS_DIR --set e1 --out results/eval/<이름>_e1 --pairs a:b
     ```
3. **로컬 검증** (코드를 바꿨을 때)
   ```
   python -s tools/smoke_pipeline.py --data <rc_v2_build> --work <임시폴더>
   ```
   이 명령은 계약 테스트, 학습, KD, export, 평가, 이어하기를 모두 확인합니다.
4. **Pi 벤치·배포**: PI_DEPLOY_GUIDE.md를 따릅니다.

환경은 venv `~/.venvs/rc-v2`(Windows는 `%USERPROFILE%\.venvs\rc-v2`)이고, `python -s`로 실행합니다. `-I`는 PYTHONPATH를 무시하므로 쓰지 않습니다. Ultralytics 8.4.230을 씁니다.
