# rc_car_v2 하드웨어 연결 가이드

2026-12-13 기준. V3 런타임은 모터·GPS를 연결하지 않은 상태에서 `--drive simulated`로 검증을 마쳤다.
이 문서는 하드웨어를 붙일 때 쓸 절차를 모은다.

> **종료 시점 상태 (2026-12-24):** 3장의 OS 변경은 적용했다. 1장(바닥 캘리브레이션)과 2장(GNSS 모듈의 측위 확인)은 **절차만 정리했고 완료 기록이 없다.** 이어서 할 때는 0장부터 순서대로 진행한다.

1. 카메라 바닥 캘리브레이션 (1·2·3·5 m)
2. GNSS 모듈 (M5Stack Module GNSS, u-blox NEO-M9N) 연결과 확인
3. 차량 Pi에 적용된 OS 변경 (S1–S3)과 되돌리는 방법

설계 배경은 [`ARCHITECTURE_V3.md`](ARCHITECTURE_V3.md)에 있다.

## 0. 시작 전에

- 책상에서 확인할 때는 항상 `--drive simulated`로 실행한다. 이 모드는 모터 보드(Robot HAT)를 열지 않는다.
- `--drive hardware`는 처음에 바퀴를 띄운 상태(스탠드)에서 실행한다. Pi 설정은 `ui.drive_mode: "latch"`라서 `W`(전진)를 한 번 누르면 `Space`(정지)를 누를 때까지 계속 달린다. 입력이 `ui.idle_stop_s`(15 s) 동안 없으면 멈춘다.
- 바닥에서 AEB를 시험하기 전에 1장의 캘리브레이션을 먼저 끝낸다. 지금 값은 카메라 높이 약 0.96 m에 해당해서 실제 차와 맞지 않는다.
- 앱은 VNC 터미널에서 실행한다: `cd ~/rc_car_v2_dev/rc_car_v2 && ./build/apps/qt/rc_qt --drive simulated`.
  - Pi의 Qt에는 Wayland 플러그인이 없어서 창은 XWayland로 뜬다.
  - SSH에서 띄우려면 앞에 `DISPLAY=:0 XAUTHORITY=~/.Xauthority`를 붙인다.

## 1. 카메라 바닥 캘리브레이션 (1·2·3·5 m)

### 1.1 규약

- `GroundProjector`(`src/ai/GroundProjector.*`)는 픽셀을 바닥 좌표 [m]로 바꾼다. **x는 전방, y는 오른쪽이 +**이다.
- 기준 해상도는 448×336(`calibration.base_width/height`)이다. 실제 프레임 크기가 다르면 그에 맞춰 스케일한다.
- 점은 **정확히 4개**를 받는다(`cv::getPerspectiveTransform`).
- 원점은 **앞 범퍼 중앙 바로 아래 바닥**으로 잡는다. 그래야 AEB 정지거리, 추종 거리 1.5 m, 정지 거리 0.8 m가 모두 차 앞면을 기준으로 맞는다.

### 1.2 준비

- 평평한 바닥, 줄자, 바닥에 닿는 점이 분명한 마커 8개(테이프 X, 종이컵 등)를 준비한다.
- 카메라 마운트를 주행 자세로 둔다. 앱에서 `C`(Cam centre)로 중앙을 맞춘 뒤에는 손대지 않는다.
- 촬영하기 전에 앱을 끈다. 앱이 카메라를 독점하기 때문이다.
- 함께 기록할 값:
  - 렌즈 높이(바닥에서 렌즈 중심까지)
  - 렌즈와 앞 범퍼 사이의 수평 거리

### 1.3 마커 배치

| x (전방) | y = −0.5 m | y = +0.5 m | 용도 |
|---|---|---|---|
| 1 m | ● | ● | 맞춤 |
| 2 m | ● | ● | 검증 |
| 3 m | ● | ● | 맞춤 |
| 5 m | ● | ● | 검증 (옆 점이 화면 밖이면 y = 0에 한 점) |

### 1.4 촬영 (앱과 같은 파이프라인)

```bash
cd ~ && python3 -c "import cv2; c=cv2.VideoCapture('libcamerasrc ! video/x-raw,width=448,height=336,framerate=30/1,format=BGR ! appsink drop=true max-buffers=1 sync=false', cv2.CAP_GSTREAMER); [c.read() for _ in range(45)]; ok,f=c.read(); print(ok, cv2.imwrite('calib_448x336.png', f))"
```

- 앱(`CameraService::libcameraBgrPipeline`)과 caps가 같아서 화각과 크롭도 같다.
- `rpicam-still`은 센서 모드와 크롭이 달라질 수 있으므로 쓰지 않는다.
- 처음 45프레임은 노출과 화이트밸런스가 안정될 때까지 버리는 프레임이다.

### 1.5 config 입력

1. 마커 8개 각각이 바닥에 닿는 점의 픽셀 좌표(448×336 기준)를 읽는다. PNG를 PC로 복사해서(`scp <user>@<pi>:calib_448x336.png .`) 그림판(상태 표시줄에 좌표가 나옴)이나 GIMP로 보면 된다.
2. `config/config.json`의 `calibration` 항목에 1 m와 3 m 좌우 4점을 넣는다.

   ```json
   "ground_pixels": [[u_1L, v_1L], [u_1R, v_1R], [u_3L, v_3L], [u_3R, v_3R]],
   "ground_meters": [[1.0, -0.5], [1.0, 0.5], [3.0, -0.5], [3.0, 0.5]]
   ```

3. 저장소와 Pi(`~/rc_car_v2_dev/rc_car_v2/config/config.json`) 두 곳에 같은 값을 넣는다.

8점을 모두 쓰려면 미터→픽셀 최소제곱 호모그래피(`cv::findHomography`)를 먼저 구한다. 그 다음 위 4개 미터 좌표를 이 호모그래피로 바꾼 픽셀 값을 `ground_pixels`에 넣는다.

### 1.6 검증

1. 앱을 `--drive simulated`로 실행한다.
2. 사람이 2 m와 5 m 마커 위에 서고, 영상의 사람 박스 라벨 `#id x.x±y.y m`를 읽는다. `T`로 잠근 대상은 `TGT` 줄에도 거리가 나온다.

허용 오차는 3 m 이내에서 ±5 %, 5 m에서 ±10 %이다.
- 벗어나면 바닥 접점 픽셀과 마운트 위치를 다시 확인한다.
- 맞춘 결과에서 역산한 카메라 높이를 렌즈 높이 실측값과 비교한다. 크게 다르면(지금 값은 약 0.96 m) 마커 픽셀을 다시 읽는다.

### 1.7 거리를 믿을 수 없을 때의 동작과 PERSON_FOLLOW 보정

- 바닥 캘리브레이션이 없거나 카메라 마운트가 중앙이 아니면 거리를 믿을 수 없는 상태로 본다.
  - SAFETY_STOP은 전진을 `control.uncalibrated_cap_pct`(30 %)로 제한한다.
  - 마운트가 중앙이 아니면 HUD에 거리가 나오지 않는다.
- `control.steer.wheelbase_m`와 `fusion.speed_model.mps_per_pct`가 0이면 차량이 미보정 상태이고, PERSON_FOLLOW는 시작을 거부한다. 이 두 값은 바닥 주행 시험 때 측정한다.

## 2. GNSS 모듈: M5Stack Module GNSS (SKU M135, u-blox NEO-M9N)

### 2.1 요약 (M5Stack 공식 문서와 u-blox 자료 기준)

| 항목 | 값 |
|---|---|
| GNSS 칩 | u-blox NEO-M9N-00B. GPS/QZSS, GLONASS, Galileo, BeiDou 동시 수신, 92채널 |
| 정확도 | 1.5 m CEP(SBAS 사용), 2.0 m(미사용). 갱신 최대 25 Hz |
| TTFF | 콜드 스타트 24 s(트인 하늘), 핫·보조 2 s. 백업 배터리와 EEPROM이 있어 한 번 측위한 뒤에는 핫 스타트 |
| 감도 | 추적 −167 dBm, 콜드 스타트 −148 dBm |
| 전원 | 칩 2.7–3.6 V, 36 mA @3.0 V(4종 동시). 모듈 전체 공식 값은 없음(추정 5 V 입력에 50–60 mA) |
| UART | **38400 bps 8N1이 기본**(115200 아님) |
| 내장 I2C 센서 | BMI270 6축 IMU 0x68/0x69(SW4로 선택), BMM150 지자기 0x10, BMP280 기압 0x76 |
| 구성품 | 1 m 외장 액티브 안테나, 피더 케이블 |
| 공식 주의 | 실외 사용 권장. 자석 근처에서는 BMM150 값이 이상해짐 |

BMM150은 BMI270 뒤쪽 보조 버스에 붙어 있어서 호스트에서 스캔하면 보이지 않는 것이 정상이다.

### 2.2 M-Bus 핀

2×15핀, 2.54 mm 간격이다.

> **핀 번호는 바닥면을 기준으로, 왼쪽 위 GND가 1번이다.** 위쪽 소켓에서 보면 좌우가 반대로 보이므로 바닥면 번호로 짝을 찾는다.

| M-Bus | 신호 |
|---|---|
| 1 | GND |
| 12 | 3V3 |
| 28 | 5V |
| 15 | NEO_TXD (DIP 스위치로 선택) |
| 16 | NEO_RXD (DIP 스위치로 선택) |
| 17 | I2C_SDA |
| 18 | I2C_SCL |

- 옛 문서에는 SDA와 SCL이 반대로 적힌 곳이 있다. 현재 영문 페이지(17 SDA / 18 SCL)가 맞으며, 이 배선으로 I2C 인식을 확인했다.
- NEO_TXD 출력 핀은 DIP 스위치로 2, 15, 22, 26번 등으로 바뀐다.
  - 대응표는 공식 페이지에 이미지로만 있으므로 회로도 PDF로 확인한다.
  - 지금까지 확인한 DIP 상태: RX→G16/M-Bus 15, TX→G17/16, PPS→G34/26.
  - DIP 스위치 1번은 맨 아래쪽이다.

### 2.3 배선 (Pi 4 → M-Bus)

**반드시 전원을 끈 상태에서** 연결한다.

| Pi 핀 | M-Bus | 역할 |
|---|---|---|
| 2 (5V) | 28 | 전원 5 V |
| 6 (GND) | 1 | GND |
| 3 (SDA1) | 17 | I2C SDA (전원·접촉 확인용) |
| 5 (SCL1) | 18 | I2C SCL |
| 10 (RXD, GPIO15) | 15 | NEO_TXD → Pi 수신 |
| (선택) 8 (TXD, GPIO14) | 16 | NEO_RXD. UBX로 모듈 설정을 바꿀 때만 필요 |

- **신호 레벨:** NEO-M9N I/O는 3.3 V라서 Pi GPIO에 바로 연결할 수 있다. 5 V는 M-Bus 28번 전원 핀에만 넣는다.
- **I2C 주소:** 버스 1에는 BNO055(0x28, 앱이 쓰는 IMU)와 Robot HAT MCU(0x14)가 이미 있다.
  - 모듈 센서(0x68/0x69, 0x76)와 주소가 겹치지 않는다.
  - 앱은 모듈의 IMU와 기압계를 쓰지 않는다.
- **접촉 주의:** 일반 암-수 점퍼 단자는 M-Bus의 짧은 핀과 소켓에 헐겁게 물려서 전원·접촉 불량이 생긴다. 이전 진단에서 가장 유력했던 원인이다.
  - 2.54 mm 헤더나 어댑터로 고정한다.
  - 연결 후 멀티미터로 먼저 확인한다: M-Bus 28↔1 사이 5 V, 12↔1 사이 3.3 V.

### 2.4 차량 Pi의 UART

- S2를 적용한 뒤의 상태(3장 참고):
  - 커널 콘솔과 로그인(getty)이 없다.
  - `/dev/serial0 → ttyS0`(mini UART)이고 `enable_uart=1`이다.
  - PL011(`ttyAMA0`)은 기본값대로 블루투스용이다.
  - 사용자는 `dialout` 그룹에 있다.
- 별도의 시험용 Pi 4는 `dtoverlay=miniuart-bt`를 써서 `/dev/serial0 → ttyAMA0`(PL011)으로 구성했고, 이 구성에서 루프백이 정상이었다.
- 차량 Pi는 먼저 ttyS0로 시도한다. 바이트가 빠지거나 깨지면 같은 overlay로 PL011을 GPIO14/15에 붙이는 방안을 검토한다. OS 변경이므로 적용 전에 승인을 받고, 재부팅이 필요하다.

### 2.5 연결 확인 순서

수동으로 시험하기 전에 앱(`rc_qt`, `rc_headless`)을 끈다. 앱이 켜져 있으면 GPS 서비스가 포트를 잡는다.

**1. Pi UART 루프백** (모듈 없이 8번과 10번을 직결)

```bash
P=/dev/serial0
stty -F $P 38400 raw -echo min 0 time 20     # 2 s 동안 아무것도 오지 않으면 read가 끝난다
( sleep 0.3; printf 'hello\n' > $P ) &        # 쓰는 쪽은 스스로 끝난다
head -c 6 $P; echo                            # hello가 보이면 Pi 쪽 UART는 정상
```

**2. 모듈 출력 바이트 수** (38400 bps, 읽기마다 최대 5 s 대기)

```bash
stty -F /dev/serial0 38400 raw -echo min 0 time 50; head -c 300 /dev/serial0 | wc -c
```

300이 나오면 NMEA 출력이 정상이다. 0이면 TX 문제를 보기 전에 전원·접촉 문제를 먼저 의심한다.

**3. NMEA 문장 확인**

```bash
stty -F /dev/serial0 38400 raw -echo min 0 time 50; head -c 800 /dev/serial0 | tr -d '\r' | grep -a '^\$G' | head -5
```

`$GNRMC`, `$GNGGA`, `$GNGSA` 같은 줄이 보이면 된다.

**4. I2C** (SDA/SCL을 연결했을 때)

`i2cdetect -y 1`을 실행한다.
- 0x68(또는 0x69)과 0x76이 보이면 모듈 전원과 접촉이 정상이다.
- 0x28(BNO055)과 0x14(Robot HAT)는 원래 있는 장치이다.

**5. 앱에서 확인**

- `./build/rc_headless --drive simulated` 상태줄의 `GPS[...]`, 또는 Qt의 GPS 램프와 정보 줄 `GPS <장치> @<보레이트> <상태> sats N/M hdop H`를 본다.
- 탐색 순서:
  - USB(`/dev/ttyACM*`, `/dev/ttyUSB*`)를 먼저, `/dev/serial0`을 나중에 찾는다.
  - 보레이트는 `gps.bauds`의 `[9600, 38400, 115200]` 순서로 시도한다.
  - UART 탐색은 느리므로, 이 모듈만 쓴다면 38400을 맨 앞으로 옮겨도 된다.
- 상태는 `NO_GPS`(장치 없음) → `NO_FIX`(NMEA 수신, 측위 전) → `FIX`(측위됨, 미니맵에 반영) 순서로 바뀐다.
- 실외 콜드 스타트는 약 24 s, 그다음부터는 핫 스타트(약 2 s)이다. 실내에서는 보통 FIX가 잡히지 않는다.
- FIX 후 0.5 m/s(`fusion.gps_speed_min_mps`) 이상 움직이면 속도 추정에 GPS가 반영되어 `PFC` 줄 `v x±σ m/s`의 σ가 줄어든다. `G`로 CSV를 켜면 `gps_label, lat, lon, gps_speed` 열이 `~/rc_logs`에 기록된다.

### 2.6 이미 겪은 함정 (반복 금지)

- `timeout 5 cat … | wc -c`는 timeout이 파이프 전체를 끊어서 숫자가 나오지 않는다. 대신 `stty … min 0 time N`과 `head -c`를 함께 쓴다.
- `(cat … &)` 다음 `kill %1`은 실패하고, 남은 `cat`이 데이터를 가로챈다. 시작 전에 `pkill -x cat`으로 정리한다.
- `pgrep -a cat`에 보이는 `kworker … Notification`은 관계없다.
- RX 선을 3.3 V에 대는 시험은 의미가 없다. UART는 idle일 때 high라서 0이 나온다.
- Pi 5는 기본적으로 `serial0`이 디버그 포트를 가리킨다. Pi 5에서는 `dtparam=uart0=on`을 켜고 `/dev/ttyAMA0`를 직접 쓴다.

### 2.7 공식 자료

- 문서: https://docs.m5stack.com/en/module/Module_GNSS
- 회로도: https://m5stack-doc.oss-cn-shenzhen.aliyuncs.com/561/SCH_Module_GNSS_V1.0.pdf
- 예제: https://github.com/m5stack/M5Module-GNSS
- 칩 요약: https://content.u-blox.com/sites/default/files/NEO-M9N_ProductSummary_UBX-19027207.pdf

## 3. 차량 Pi에 적용된 OS 변경 (2026-12-13)

[`ARCHITECTURE_V3.md`](ARCHITECTURE_V3.md) §4.3의 S0–S6 중 S1–S3만 적용했다.

| 항목 | 변경 | 확인 결과 | 되돌리기 |
|---|---|---|---|
| S1 | `/etc/security/limits.d/90-rc.conf`: `h2au1 - rtprio 60` | SSH `ulimit -r` 60. VNC 세션(`labwc`·`wf-panel-pi`·`pcmanfm`) 한도 60/60이라 VNC 터미널도 60. `rc-veh-wd`/`rc-pfc`/`rc-imu`/`rc-cap`이 FIFO 60/50/45/40. 카메라 라이브러리 스레드는 OTHER | 파일을 지우고 다시 로그인 |
| S2 | `cmdline.txt`에서 `console=serial0,115200` 제거 | 콘솔은 `tty1`만. `serial-getty@ttyS0` disabled/inactive. ttyS0를 점유한 프로세스 없음 | `/boot/firmware/cmdline.txt.bak_s2`를 복원하고 재부팅 |
| S3 | `config.txt`: `#dtoverlay=w1-gpio` | w1 모듈과 커널 스레드 없음. 앱이 꺼진 상태의 CPU 1.6 % → 0.0 %(CPU1 6.0 % → 0.0 %) | 주석을 해제하거나 `/boot/firmware/config.txt.bak_s3`를 복원하고 재부팅 |

S0와 S4–S6은 적용하지 않았다.
