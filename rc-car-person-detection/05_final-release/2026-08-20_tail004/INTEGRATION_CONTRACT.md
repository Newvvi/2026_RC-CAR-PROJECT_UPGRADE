# C++ OpenCV + ONNX Runtime 통합 계약

## 역할 분리

- OpenCV C++: 카메라 열기, 320×240 BGR 프레임 획득
- AI 전처리: BGR→RGB, letterbox, float32 NCHW
- ONNX Runtime C++: TAIL004 추론
- AI 후처리: threshold, NMS, 원본 좌표 복원

OpenCV DNN으로 모델을 실행하지 않는다. 최종 runtime은 ONNX Runtime C++ CPU provider다.

## 입력

```text
name  : images
type  : float32
shape : [1, 3, 336, 448]
order : RGB / NCHW
range : 0.0~1.0
pad   : RGB(114,114,114)
```

OpenCV 입력 프레임은 `320×240`, `CV_8UC3`, BGR인지 매 프레임 경로 초기화 시 확인한다. 320×240과 448×336은 모두 4:3이므로 정상 입력에서는 padding이 없고 scale은 1.4지만, 구현은 일반 letterbox metadata(`scale`, `pad_x`, `pad_y`)를 보존해야 한다.

## 출력

```text
boxes  : float32 [1, 12502, 4], model-input 좌표의 x1,y1,x2,y2
scores : float32 [1, 12502], class sigmoid × quality sigmoid
```

박스 decode는 ONNX 그래프 안에 포함되어 있다. 출력에 anchor decode를 다시 적용하지 않는다.

후처리 시작값:

```text
confidence threshold : 0.25
NMS IoU threshold    : 0.5
max detections       : 100
```

NMS 후 좌표를 letterbox 역변환하고 `0≤x≤320`, `0≤y≤240`으로 clamp한다.

## 스레드와 최신 프레임 정책

- camera thread는 `camera.read(frame)` 성공 직후 `steady_clock` timestamp와 `frame_id`를 기록한다.
- AI queue를 누적하지 않고 최신 프레임 한 장만 유지한다.
- inference thread는 처리 완료 후 가장 최신 프레임을 가져온다.
- ONNX Runtime 시작 설정은 intra-op 2 threads, inter-op 1 thread를 권장한다.
- 발열·전체 시스템 FPS를 측정한 뒤 intra-op thread 수만 조정한다.

## 결과 구조

```cpp
struct PersonDetection {
    int x1;
    int y1;
    int x2;
    int y2;
    float confidence;
};

struct DetectionResult {
    uint64_t frame_id;
    int64_t capture_timestamp_us;
    std::vector<PersonDetection> persons;
};
```

`capture_timestamp_us`는 카메라/GPS/IMU가 공유하는 `std::chrono::steady_clock` 기준 microseconds를 사용한다.

## 시작 시 필수 검증

1. 모델 SHA-256 확인
2. ONNX 입력 이름·shape·type 확인
3. 카메라 `cols=320`, `rows=240`, `type=CV_8UC3` 확인
4. 빈 장면과 한 사람 장면으로 BGR/RGB 확인
5. model 좌표를 원본 320×240으로 복원했는지 확인
6. 최신 프레임 정책에서 queue 지연이 누적되지 않는지 확인

## 릴리스 이후 확인 노트

**2026-11-25**

- 팀 프로젝트의 최종 모델은 **TAIL004**로 확정했다. 팀원들의 사용 체감 의견을 들은 뒤 AI 담당이 최종 판단했다.
- 모델 적용과 코드 통합은 캘리브레이션 팀이 맡았다. 팀 통합 저장소(`GGulBe/rc-car-project`, develop 계열)의 `main.cpp`를 확인했을 때 카메라를 **448×336**으로 읽고 있었고, hard-negative 비교 후보(`S1_HN2`, 320 입력) 모델 경로가 남아 있었다. 이 계약의 320×240 기준과 다르므로, 통합 코드를 다시 쓸 때는 실제 로드하는 모델 파일의 SHA-256(`SHA256SUMS.txt`)과 카메라 해상도를 먼저 확인한다.
- 320×240과 448×336은 모두 4:3이라 letterbox metadata(scale, pad)를 올바르게 쓰면 출력 좌표는 원본 프레임 기준으로 복원된다. 좌표를 다른 파트에 넘길 때는 "원본 카메라 프레임 픽셀"이라는 기준만 지키면 된다.

**2026-12-06**

- Pi 4에서 `rc_bench`로 잰 TAIL004 지연은 155 ms(6.5 FPS, 3 threads)다. 카메라부터 결과까지의 통합 지연과 장시간 온도는 따로 재지 않았다.
- 이 문서의 권장값 중 두 개는 실측 뒤 바꿨다. 스레드는 2 → **3**(방열판 장착 기준, 약 12% 빠름), 기준 점수는 0.25 → **0.20**이다.
