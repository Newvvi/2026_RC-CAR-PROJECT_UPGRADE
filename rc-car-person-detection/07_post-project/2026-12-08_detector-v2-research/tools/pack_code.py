"""Zip the training code for Colab -> dist/rc_v2_code.zip (upload to MyDrive/rc_v2/ next to rc_v2_data.zip).
usage: python -s tools/pack_code.py"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "configs", "tools/eval_v2.py", "tools/kd_labels.py", "tools/contract_tests.py", "tools/smoke_pipeline.py", "train_colab.ipynb",
           "tools/overhead_ft", "train_overhead_colab.ipynb"]


def main() -> None:
    out = ROOT / "dist" / "rc_v2_code.zip"
    out.parent.mkdir(exist_ok=True)
    files: list[Path] = []
    for inc in INCLUDE:
        p = ROOT / inc
        files += [f for f in p.rglob("*") if f.is_file()] if p.is_dir() else [p]
    files = [f for f in files if "__pycache__" not in f.parts and f.suffix != ".pyc"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(files):
            zf.write(f, f.relative_to(ROOT).as_posix())
    print(f"{out}  ({len(files)} files, {out.stat().st_size / 1024:.0f} KB)")
    print("upload to Google Drive:  MyDrive/rc_v2/rc_v2_code.zip")


if __name__ == "__main__":
    main()
