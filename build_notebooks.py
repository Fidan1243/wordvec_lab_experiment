"""Convert notebooks_src/*.py (cells delimited by `# %%`) into notebooks/*.ipynb.

Usage:
    python build_notebooks.py            # convert all
    python build_notebooks.py 01 02      # only files whose name starts with these prefixes
"""
import sys
import json
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
SRC = HERE / "notebooks_src"
DST = HERE / "notebooks"
# Kernel info for the local conda env (ensures notebooks run in the intended environment)
# Registered via `python -m ipykernel install --user --name ml --display-name "Python (ml)"`.
KERNEL = {
    "display_name": "Python (ml)",
    "language": "python",
    "name": "ml",
}


def split_cells(text: str):
    cells, kind, buf = [], "code", []

    def flush():
        body = "\n".join(buf).strip("\n")
        if body:
            cells.append((kind, body))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            buf = []
            kind = "markdown" if "markdown" in line else "code"
            continue
        buf.append(line)
    flush()
    return cells


def build(path: Path):
    cells = []
    for kind, body in split_cells(path.read_text(encoding="utf-8")):
        if kind == "markdown":
            md = "\n".join(
                l[2:] if l.startswith("# ") else (l[1:] if l.startswith("#") else l)
                for l in body.splitlines()
            )
            cells.append(nbf.v4.new_markdown_cell(md.strip("\n")))
        else:
            cells.append(nbf.v4.new_code_cell(body))
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": KERNEL})
    out = DST / (path.stem + ".ipynb")
    nbf.write(nb, out)
    print(f"{path.name} -> {out.relative_to(HERE)}  ({len(cells)} cells)")


def main():
    DST.mkdir(exist_ok=True)
    keys = sys.argv[1:]
    for p in sorted(SRC.glob("*.py")):
        if not keys or any(p.stem.startswith(k) for k in keys):
            build(p)


if __name__ == "__main__":
    main()
