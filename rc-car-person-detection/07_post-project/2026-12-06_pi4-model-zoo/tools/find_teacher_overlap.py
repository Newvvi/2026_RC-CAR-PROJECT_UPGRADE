"""Find which eval images (my valid+test) also appear in the teacher's train split, by 16x16 gray signature (incl. h-flip)."""
import sys, numpy as np
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
K, D, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
def sig(p):
    a = np.asarray(Image.open(p).convert('L').resize((16, 16), Image.BILINEAR), np.float32)
    return a.ravel()
with ThreadPoolExecutor(8) as ex:
    kp = sorted(K.glob('*.jpg')); ks = np.stack(list(ex.map(sig, kp)))            # [Nk,256]
    ev = sorted((D/'valid'/'images').glob('*.jpg')) + sorted((D/'test'/'images').glob('*.jpg'))
    es = np.stack(list(ex.map(sig, ev)))                                          # [Ne,256]
esf = es.reshape(-1, 16, 16)[:, :, ::-1].reshape(len(ev), -1)                     # h-flip
best = np.full(len(ev), 1e9, np.float32)
for i in range(0, len(ks), 512):
    c = ks[i:i+512]
    for e in (es, esf):
        d = np.abs(e[:, None, :] - c[None]).mean(-1)                             # [Ne,512]
        best = np.minimum(best, d.min(1))
seen = best < 8.0
print(f"eval images {len(ev)}: in teacher train {seen.sum()}, unseen {(~seen).sum()}")
print("distance histogram:", np.histogram(best, bins=[0,2,4,8,12,16,24,999])[0].tolist())
for split in ('valid', 'test'):
    m = np.array([p.parent.parent.name == split for p in ev])
    print(split, 'unseen', int((~seen & m).sum()), 'of', int(m.sum()))
out.write_text('\n'.join(p.as_posix() for p, s in zip(ev, seen) if not s) + '\n')
