"""Execute every notebook top to bottom and fail loudly if any cell errors.

    python scripts/run_notebooks.py              # run all, save outputs in place
    python scripts/run_notebooks.py 03 05        # only notebooks whose names start with these
    python scripts/run_notebooks.py --check      # run without saving (used in CI)

Set SPEECHLM_FAST=1 to train the transformer in notebook 06 for fewer steps.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def main(args: list[str]) -> int:
    check_only = "--check" in args
    prefixes = [a for a in args if not a.startswith("--")]
    paths = sorted(p for p in NOTEBOOKS.glob("[0-9]*.ipynb")
                   if not prefixes or any(p.name.startswith(x) for x in prefixes))
    failed = []
    for path in paths:
        start = time.time()
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                                resources={"metadata": {"path": str(NOTEBOOKS)}})
        try:
            client.execute()
        except Exception as exc:  # report and keep going
            failed.append(path.name)
            print(f"FAIL {path.name}: {str(exc).splitlines()[-1] if str(exc) else exc}")
            continue
        if not check_only:
            if nb.metadata.get("speechlm", {}).get("clear_outputs"):
                # Assignments are stored blank, so students start from a clean notebook
                for cell in nb.cells:
                    if cell.cell_type == "code":
                        cell.outputs, cell.execution_count = [], None
            nbformat.write(nb, path)
        print(f"ok   {path.name}  ({time.time() - start:.0f}s)")
    if failed:
        print("Failed:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
