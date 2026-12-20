"""Render sơ đồ TikZ trong docs/diagrams/*.tex thành docs/images/<tên>.png (``make docs-diagrams``).

Mỗi file .tex là một ``tikzpicture`` lấy từ luận văn (bọc trong ``\\resizebox{\\linewidth}``). Script bọc nó vào một
tài liệu ``standalone``, biên dịch bằng ``lualatex`` rồi chuyển bằng ``pdftocairo``. Cần TeX Live (hoặc MiKTeX) có
lualatex, pdftocairo (poppler) trên PATH.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "diagrams"
OUT = ROOT / "docs" / "images"
WIDTH = "26cm"  # bề rộng giả lập \linewidth: chữ trong sơ đồ có cỡ như trong luận văn
PNG_DPI = 200

WRAPPER = r"""\documentclass[border=6pt]{standalone}
\usepackage{fontspec}
\usepackage{amsmath,amssymb,graphicx}
\usepackage{tikz}
\usetikzlibrary{positioning, arrows.meta, fit, backgrounds, shapes.geometric, calc}
\graphicspath{{%(src)s/}}
\begin{document}
\begin{minipage}{%(width)s}
\input{%(src)s/%(name)s}
\end{minipage}
\end{document}
"""


def render(tex: Path, tmp: Path) -> None:
    name = tex.stem
    doc = tmp / f"{name}.tex"
    doc.write_text(WRAPPER % {"src": SRC.as_posix(), "name": tex.name, "width": WIDTH}, encoding="utf-8")
    r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", doc.name], cwd=tmp,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    pdf = tmp / f"{name}.pdf"
    if r.returncode or not pdf.exists():
        sys.exit(f"lualatex lỗi ở {tex.name}:\n{r.stdout[-2000:]}")
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdftocairo", "-png", "-r", str(PNG_DPI), "-singlefile", str(pdf), str(OUT / name)], check=True)
    print(f"{tex.name} -> docs/images/{name}.png")


def main() -> int:
    for tool in ("lualatex", "pdftocairo"):
        if not shutil.which(tool):
            sys.exit(f"thiếu {tool} trên PATH (cài TeX Live / poppler)")
    files = sorted(SRC.glob("*.tex"))
    if not files:
        sys.exit(f"không có file .tex trong {SRC}")
    with tempfile.TemporaryDirectory() as d:
        for tex in files:
            render(tex, Path(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
