# RC Car v2 (optimize 브랜치)

방학 때 최종 데모(`0820_last`)를 바탕으로, **원본은 건드리지 않고** 복사본(`~/rc_work/opt`)에서 정리한 버전입니다.

## 원본 대비 바뀐 점
| 영역 | 원본 | v2 |
|---|---|---|
| 종료/오류 | GPS 스레드 예외 시 프로세스 사망(모터 유지), 메인 루프 예외 시 스레드 join에서 멈춤 | 어떤 경로로 끝나도 모터 정지, Ctrl+C·SSH 끊김·SIGTERM 안전 종료 |
| 주행 입력 | W를 한 번 누르면 계속 달림 | 누르는 동안만 주행(리스 600ms), 입력이 끊기면 자동 정지. `--lease-ms 0`이면 원본 토글 |
| 워치독 | 없음 | 메인 루프가 700ms 멈추면 정지, 카메라 1초 끊기면 주행 차단 |
| GPS | 휴대폰 고정(시작 시 접속 실패하면 종료, 재연결 불가) | `--gps none/phone/serial`, 자동 재연결, 체크섬 검증, 튀는 값 제거, RMC 속도 사용 |
| AI 스레드 | 같은 프레임 반복 추론, 프레임 복사 | 새 프레임이 올 때만 추론, 복사 없음, 결과에 촬영 시점 자세 포함 |
| 화면 | 창 2개, 매 프레임 지도 복사 | 한 창(카메라+상태+지도), 지도 초당 10회, 진행방향 화살표 |
| 설정 | 코드 수정 후 재빌드 | 명령행 옵션 |
| 빌드 | 수동 g++ (`-O` 없음) | Makefile (`-O2`) |
| 기타 | IMU 보정 상태 모름 | HUD에 보정 상태, 편각 보정 옵션, 사진(P)·녹화(V) 저장 |

## 빌드
```bash
cd ~/rc_work/opt/rc_car_cpp
make -j3          # rc_app
make tools        # gps_check, bench
make test         # 하드웨어 없이 도는 논리 테스트 (NMEA, 리스/워치독, 직렬/TCP GPS 재연결)
```

## 실행 예
```bash
./rc_app --no-vehicle --no-imu                    # 책상 위 점검: 모터/IMU 없이 카메라+AI+화면
./rc_app --no-vehicle --no-imu --no-gui           # SSH만 있을 때(터미널 한 줄 상태). DISPLAY가 없으면 자동 전환
DISPLAY=:0 ./rc_app --no-vehicle --no-imu         # SSH에서 실행하되 HDMI(또는 VNC) 화면에 창 띄우기
./rc_app --video 영상.avi --no-vehicle --no-imu   # 카메라 대신 영상 파일
./rc_app --gps phone:10.40.202.172:5000           # 방학 때처럼 휴대폰 GPS
./rc_app --gps serial:/dev/ttyACM0:38400          # GPS 모듈(USB-C)
./rc_app --help
```
키: `W/S` 주행(누르는 동안, 방향키 가능) · `A/D` 조향 · `X` 중앙 · `Space` 정지 · `+/-` 속도 · `R` 정지+중앙 · `P` 사진 · `V` 녹화 · `ESC` 비상정지 · `Q` 종료

## GPS 모듈이 도착하면
1. 연결: USB-C 케이블로 Pi에 꽂으면 보통 `/dev/ttyACM0`. (UART 핀 연결이면 `/dev/serial0`, 기본 38400)
2. 모듈과 안테나 확인: 안테나를 하늘이 트인 곳(창가/야외)에 둔다.
3. `ls /dev/ttyACM* /dev/serial0` 로 포트 확인 → `./gps_check serial:/dev/ttyACM0:38400 60 --raw 10 --csv gps_new.csv`
   - 데이터가 없으면 포트/속도 확인, `bad`가 많으면 baud가 틀림, `NO-FIX`면 안테나/하늘.
   - 정지 상태 60초 측정의 `CEP50/R95`, `평균 C/N0`가 성능 지표.
4. 폰과 비교: 같은 자리에서 `./gps_check phone:IP:5000 60 --csv gps_phone.csv` → 두 CSV 비교.
5. 본 프로그램: `./rc_app --gps serial:/dev/ttyACM0:38400` (먼저 `--no-vehicle`로)

GPS 없이 경로만 시험하려면: `python3 tools/fake_gps.py --pty` 가 출력하는 경로를 `--gps serial:<경로>` 로 쓴다.

## 성능 측정
```bash
./run_bench.sh 영상.avi 30      # -O0(방학 조건) vs -O2, 스레드/스핀 비교. 결과: bench_results.csv
```
측정 영상은 `V` 키로 직접 녹화(`captures/run_*.avi`)한 것을 쓰면 가장 좋다.

## 알려진 한계 / 다음 단계
- 카메라가 끊기면 재접속을 시도하지 않는다(주행은 차단됨, 재시작 필요).
- 지도 오프셋(-7,+28)과 호모그래피 4점은 방학 때 값 그대로다. 줄자로 1m/3m 지점을 다시 확인해야 한다.
- IMU heading은 자북 기준이다. 서울의 2026년 편각은 약 8°W(±0.5°)라 기본값을 `--mag-decl -8.0`으로 두었다(원본은 보정 없음). 움직일 때 GPS 진행방향(crs)과 heading이 맞는지 확인하고, HUD의 `cal ... M3`(자기 보정 완료)일 때만 heading을 믿는다.
