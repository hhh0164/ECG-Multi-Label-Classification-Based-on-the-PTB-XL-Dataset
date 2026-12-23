#!/usr/bin/env python
"""打包最终提交 zip（成员 C）。

生成 ``deliverables/班级_学号_姓名_PTBXL_ECG多标签分类.zip``，结构::

    ├── 01_实验报告.docx
    ├── 02_汇报PPT.pptx
    └── 03_项目代码/
        ├── README.md
        ├── requirements.txt
        ├── src/ scripts/ outputs/ docs/ project/

不包含原始 PTB-XL 数据（data/、datasets/）、模型权重（*.pt/*.pth）、缓存与虚拟环境。

用法::

    python scripts/package_submission.py
    python scripts/package_submission.py --name 2023001_张三_PTBXL_ECG多标签分类.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIRS = {
    ".git", ".venv", "datasets", "data", "__pycache__", ".mplconfig",
    ".pytest_cache", "checkpoints", "cache",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".pt", ".pth", ".npy"}
EXCLUDE_NAMES = {".DS_Store", "Thumbs.db"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="打包最终提交 zip")
    ap.add_argument("--name", default="班级_学号_姓名_PTBXL_ECG多标签分类.zip",
                    help="zip 文件名（默认按任务书命名模板）")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "deliverables"))
    return ap.parse_args()


def should_skip(rel_parts: tuple[str, ...], name: str) -> bool:
    if any(part in EXCLUDE_DIRS for part in rel_parts):
        return True
    if Path(name).suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    return name in EXCLUDE_NAMES


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / args.name
    if zip_path.exists():
        zip_path.unlink()

    top_files = [
        (REPO_ROOT / "report" / "01_实验报告.docx", "01_实验报告.docx"),
        (REPO_ROOT / "report" / "02_汇报PPT.pptx", "02_汇报PPT.pptx"),
    ]
    for src, _ in top_files:
        if not src.is_file():
            raise FileNotFoundError(f"缺少 {src}，请先运行 build_report.py / build_ppt.py")

    include_roots = ["README.md", "requirements.txt", "src", "scripts", "outputs", "docs", "project"]
    count = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in top_files:
            zf.write(src, arc)
            count += 1
        for item in include_roots:
            src = REPO_ROOT / item
            if not src.exists():
                print(f"[warn] 跳过不存在的路径: {item}")
                continue
            if src.is_file():
                zf.write(src, f"03_项目代码/{item}")
                count += 1
                continue
            for path in sorted(src.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(REPO_ROOT)
                if should_skip(rel.parts, path.name):
                    continue
                zf.write(path, "03_项目代码/" + rel.as_posix())
                count += 1

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    bad = [
        n for n in names
        if n.startswith("03_项目代码/datasets") or n.startswith("03_项目代码/data/")
        or n.lower().endswith((".pt", ".pth", ".npy"))
    ]
    print(f"written: {zip_path}  ({zip_path.stat().st_size / 1024 / 1024:.2f} MB, {count} files)")
    print("top-level:", [n for n in names if "/" not in n])
    print("raw data / weight entries:", bad[:5] if bad else "none")


if __name__ == "__main__":
    main()
