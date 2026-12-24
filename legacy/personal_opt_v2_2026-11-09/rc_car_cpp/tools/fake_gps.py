#!/usr/bin/env python3
"""가짜 GPS: 실제 GPS가 없어도 직렬/TCP 경로를 시험하기 위한 NMEA 송신기.

  python3 tools/fake_gps.py --pty            # 가상 직렬 포트를 만들고 경로를 출력 (예: /dev/pts/3)
      ./rc_app --gps serial:/dev/pts/3 ...   /  ./gps_check serial:/dev/pts/3 20
  python3 tools/fake_gps.py --tcp 5000       # 휴대폰 역할의 TCP 서버 (Pi가 클라이언트로 접속)
      ./rc_app --gps phone:127.0.0.1:5000 ...
옵션: --hz 1  --noise 1.2(m, 정지 상태 흔들림)  --walk(북쪽으로 1m/s 이동)  --lat/--lon 시작 위치
"""
import argparse, math, os, random, select, socket, sys, time, tty


def checksum(body):
    c = 0
    for ch in body:
        c ^= ord(ch)
    return "$%s*%02X\r\n" % (body, c)


def to_nmea(value, pos, neg):
    hemi = pos if value >= 0 else neg
    value = abs(value)
    deg = int(value)
    minutes = (value - deg) * 60.0
    width = 2 if pos == "N" else 3
    return "%0*d%07.4f" % (width, deg, minutes), hemi


def sentences(lat, lon, speed_mps, course, t, sats=10):
    hhmmss = time.strftime("%H%M%S", time.gmtime(t)) + ".00"
    date = time.strftime("%d%m%y", time.gmtime(t))
    la, ns = to_nmea(lat, "N", "S")
    lo, ew = to_nmea(lon, "E", "W")
    knots = speed_mps / 0.514444
    out = [
        checksum("GNGGA,%s,%s,%s,%s,%s,1,%02d,0.90,35.2,M,20.0,M,," % (hhmmss, la, ns, lo, ew, sats)),
        checksum("GNRMC,%s,A,%s,%s,%s,%s,%.2f,%.1f,%s,,,A" % (hhmmss, la, ns, lo, ew, knots, course, date)),
    ]
    # GSV: 위성 8개를 두 문장으로
    sv = [(2, 45, 120, 40), (5, 30, 200, 36), (7, 60, 10, 43), (9, 10, 300, 28),
          (13, 50, 50, 38), (20, 25, 150, 33), (21, 70, 250, 41), (30, 15, 330, 30)]
    for i in range(0, 8, 4):
        body = "GPGSV,2,%d,08," % (i // 4 + 1) + ",".join("%02d,%02d,%03d,%02d" % s for s in sv[i:i + 4])
        out.append(checksum(body))
    return out


def stream(write, args):
    lat, lon = args.lat, args.lon
    t0 = time.time()
    step = 1.0 / args.hz
    while True:
        now = time.time()
        d = (now - t0) * 1.0 if args.walk else 0.0           # 북쪽으로 1 m/s
        nlat = lat + d / 111139.0 + random.gauss(0, args.noise) / 111139.0
        nlon = lon + random.gauss(0, args.noise) / (111139.0 * math.cos(math.radians(lat)))
        for s in sentences(nlat, nlon, 1.0 if args.walk else 0.0, 0.0, now):
            write(s.encode())
        time.sleep(step)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pty", action="store_true")
    g.add_argument("--tcp", type=int)
    ap.add_argument("--hz", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=1.2)
    ap.add_argument("--walk", action="store_true")
    ap.add_argument("--lat", type=float, default=37.5868)
    ap.add_argument("--lon", type=float, default=127.0979)
    args = ap.parse_args()

    if args.pty:
        master, slave = os.openpty()
        tty.setraw(slave)
        print(os.ttyname(slave), flush=True)
        try:
            stream(lambda b: os.write(master, b), args)
        except KeyboardInterrupt:
            pass
    else:
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", args.tcp))
        srv.listen(1)
        print("listening on %d" % args.tcp, flush=True)
        while True:
            conn, addr = srv.accept()
            print("client", addr, flush=True)
            try:
                stream(conn.sendall, args)
            except (BrokenPipeError, ConnectionResetError):
                print("client left", flush=True)
            except KeyboardInterrupt:
                break


if __name__ == "__main__":
    main()
