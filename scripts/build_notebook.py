"""Generate and execute notebooks/01_transmission_and_utilisation.ipynb.

    .venv/bin/python scripts/build_notebook.py            # build + execute (uses cached data)
    .venv/bin/python scripts/build_notebook.py --refresh  # re-download data + curve history first
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "01_transmission_and_utilisation.ipynb"
sys.path.insert(0, str(ROOT / "scripts"))
from notebook_cells import CELLS  # noqa: E402


def build(refresh: bool) -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, src in CELLS:
        src = src.strip("\n")
        if kind == "code" and "REFRESH = False" in src:
            src = src.replace("REFRESH = False", f"REFRESH = {refresh}")
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    NotebookClient(nb, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    NB.write_text(nbf.writes(nb))
    print("wrote", NB)


if __name__ == "__main__":
    build("--refresh" in sys.argv)
