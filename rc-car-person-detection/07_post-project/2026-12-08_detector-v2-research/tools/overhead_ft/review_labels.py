"""Confirm / fix the draft boxes in the browser.   python -s tools/overhead_ft/review_labels.py   -> http://127.0.0.1:8765

Local page only (127.0.0.1, nothing is uploaded).  Space = save as confirmed and next (one
press = one frame, holding it down does nothing), drag = new box, drag inside a box =
move, corner = resize, Del = delete the selected box, A / D = previous / next, Z = back to the draft.
Saving writes <data>/labels/<stem>.txt; an empty file means "nobody in this frame" and counts as confirmed.
Box rule: the visible part of the person, bottom edge at the feet when the feet are visible.
"""
from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from common import data_root, load_frames, utf8

PAGE = """<!doctype html><html lang=ko><meta charset=utf-8><title>라벨 확인</title>
<style>body{margin:0;background:#16181c;color:#e8eaed;font:15px system-ui,sans-serif}
#bar{display:flex;gap:16px;align-items:center;padding:8px 14px;flex-wrap:wrap}#bar b{font-variant-numeric:tabular-nums}
#st.ok{color:#6ee7a0}#st.no{color:#ffc46b}canvas{display:block;margin:0 auto;cursor:crosshair}
button{font:inherit;padding:4px 12px;background:#2b2f36;color:inherit;border:1px solid #4a4f58;border-radius:6px}</style>
<div id=bar><b id=pos></b><span id=st></span><span id=name></span><button id=save>확인하고 다음 (Space)</button>
<button id=del>상자 지우기 (Del)</button><button id=reset>초안으로 (Z)</button><button id=todo>안 본 장으로</button>
<span>끌기 = 새 상자, 상자 안 = 옮기기, 모서리 = 크기, A/D = 앞/뒤</span></div><canvas id=c></canvas>
<script>
const c=document.getElementById('c'),g=c.getContext('2d'),$=i=>document.getElementById(i);
let L=[],i=0,im=new Image(),B=[],sel=-1,k=1,drag=null,ready=false,tk=0;
const J=u=>fetch(u).then(r=>r.json());
async function go(n){if(n<0||n>=L.length)return;ready=false;drag=null;const t=++tk;i=n;const d=await J('/api/item?s='+encodeURIComponent(L[n].s));
 if(t!=tk)return;B=d.boxes;L[i].done=d.done;sel=-1;im=new Image();im.onload=()=>{if(t==tk){ready=true;fit()}};im.src='/img/'+encodeURIComponent(L[i].s);info()}
function info(){const n=L.filter(x=>x.done).length;$('pos').textContent=(i+1)+' / '+L.length+' (확인 '+n+')';
 $('st').textContent=L[i].done?'확인함':'안 봄';$('st').className=L[i].done?'ok':'no';$('name').textContent=L[i].s+' · 상자 '+B.length+'개'}
function fit(){k=Math.min((innerWidth-20)/im.width,(innerHeight-70)/im.height);c.width=im.width*k;c.height=im.height*k;draw()}
function draw(){g.drawImage(im,0,0,c.width,c.height);B.forEach((b,j)=>{const x=b[0]*c.width,y=b[1]*c.height,w=(b[2]-b[0])*c.width,h=(b[3]-b[1])*c.height;
 g.lineWidth=j==sel?3:2;g.strokeStyle=j==sel?'#ffd166':'#4cc9f0';g.strokeRect(x,y,w,h);
 if(j==sel){g.fillStyle='#ffd166';for(const[p,q]of[[x,y],[x+w,y],[x,y+h],[x+w,y+h]])g.fillRect(p-5,q-5,10,10)}});info()}
const at=e=>{const r=c.getBoundingClientRect();return[Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),Math.min(1,Math.max(0,(e.clientY-r.top)/r.height))]};
c.onpointerdown=e=>{if(!ready)return;c.setPointerCapture(e.pointerId);const[x,y]=at(e),tx=9/c.width,ty=9/c.height;
 if(sel>=0){const b=B[sel];for(const[p,q]of[[0,1],[2,1],[0,3],[2,3]])if(Math.abs(b[p]-x)<tx&&Math.abs(b[q]-y)<ty){drag={m:'r',p,q};return}}
 let hit=-1,a=9;B.forEach((b,j)=>{const s=(b[2]-b[0])*(b[3]-b[1]);if(x>b[0]&&x<b[2]&&y>b[1]&&y<b[3]&&s<a){a=s;hit=j}});
 if(hit>=0&&!e.shiftKey){sel=hit;drag={m:'m',x,y,o:[...B[hit]]}}else{B.push([x,y,x,y]);sel=B.length-1;drag={m:'n',x,y}}draw()};
c.onpointermove=e=>{if(!drag)return;const[x,y]=at(e),b=B[sel];
 if(drag.m=='n')B[sel]=[Math.min(x,drag.x),Math.min(y,drag.y),Math.max(x,drag.x),Math.max(y,drag.y)];
 else if(drag.m=='r'){b[drag.p]=x;b[drag.q]=y}else{const o=drag.o,w=o[2]-o[0],h=o[3]-o[1],nx=Math.min(1-w,Math.max(0,o[0]+x-drag.x)),ny=Math.min(1-h,Math.max(0,o[1]+y-drag.y));B[sel]=[nx,ny,nx+w,ny+h]}draw()};
c.onpointerup=()=>{if(!drag)return;const b=B[sel];B[sel]=[Math.min(b[0],b[2]),Math.min(b[1],b[3]),Math.max(b[0],b[2]),Math.max(b[1],b[3])];
 if((B[sel][2]-B[sel][0])*im.width<4||(B[sel][3]-B[sel][1])*im.height<4){B.splice(sel,1);sel=-1}drag=null;draw()};
async function save(){if(!ready||drag)return;ready=false;const r=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({s:L[i].s,boxes:B})});
 if(!r.ok){alert('저장 실패');ready=true;return}L[i].done=true;if(i+1<L.length)go(i+1);else{ready=true;info();alert('마지막 장까지 봤어요')}}
const del=()=>{if(sel>=0){B.splice(sel,1);sel=-1;draw()}},reset=async()=>{const t=tk,d=await J('/api/item?draft=1&s='+encodeURIComponent(L[i].s));if(t!=tk)return;B=d.boxes;sel=-1;draw()};
$('save').onclick=save;$('del').onclick=del;$('reset').onclick=reset;$('todo').onclick=()=>{const n=L.findIndex(x=>!x.done);if(n>=0)go(n)};
document.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>b.blur()));
onkeydown=e=>{const q=e.key.toLowerCase();if(e.code=='Space'){e.preventDefault();if(!e.repeat)save()}else if(q=='delete'||q=='backspace')del();else if(e.code=='KeyA'||q=='arrowleft')go(i-1);else if(e.code=='KeyD'||q=='arrowright')go(i+1);else if(e.code=='KeyZ')reset()};
onresize=()=>ready&&fit();J('/api/list').then(l=>{L=l;const n=L.findIndex(x=>!x.done);go(n<0?0:n)});
</script></html>"""


def load_boxes(p: Path) -> list[list[float]]:
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        v = [float(x) for x in ln.split()[1:5]]
        if len(v) == 4:
            out.append([v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2])
    return out


def make_handler(root: Path, stems: list[str], port: int):
    known, hosts = set(stems), {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: object) -> None:
            pass

        def send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def js(self, o: object) -> None:
            self.send(200, json.dumps(o).encode(), "application/json")

        def do_GET(self) -> None:
            if self.headers.get("Host") not in hosts:            # other web pages must not reach the pictures
                return self.send(403, b"", "text/plain")
            u = urlparse(self.path)
            q = dict(kv.partition("=")[::2] for kv in u.query.split("&") if kv)
            s = unquote(q.get("s", "") or u.path.removeprefix("/img/"))
            if u.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/api/list":
                return self.js([{"s": x, "done": (root / "labels" / f"{x}.txt").exists()} for x in stems])
            if s not in known:
                return self.send(404, b"", "text/plain")
            if u.path == "/api/item":
                lab = root / "labels" / f"{s}.txt"
                done = lab.exists()
                return self.js({"done": done, "boxes": load_boxes(lab if done and "draft" not in q else root / "draft" / f"{s}.txt")})
            return self.send(200, (root / "images" / f"{s}.jpg").read_bytes(), "image/jpeg")

        def do_POST(self) -> None:
            if self.headers.get("Host") not in hosts or self.headers.get("Content-Type") != "application/json":
                return self.send(403, b"", "text/plain")
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/api/save" or d["s"] not in known:
                return self.send(404, b"", "text/plain")
            (root / "labels").mkdir(exist_ok=True)
            (root / "labels" / f"{d['s']}.txt").write_text("".join(
                f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n" for x1, y1, x2, y2 in d["boxes"]), encoding="utf-8")
            self.js({"ok": True})

    return H


def main() -> int:
    utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    root = data_root(a.data)
    stems = sorted(load_frames(root))
    if not stems:
        raise SystemExit(f"{root}에 프레임이 없어요. extract_frames.py를 먼저 돌리세요.")
    url = f"http://127.0.0.1:{a.port}"
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(root, stems, a.port))
    print(f"{len(stems)}장 · {url} · 끝내려면 Ctrl+C", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    print(f"확인한 장: {sum((root / 'labels' / f'{s}.txt').exists() for s in stems)} / {len(stems)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
