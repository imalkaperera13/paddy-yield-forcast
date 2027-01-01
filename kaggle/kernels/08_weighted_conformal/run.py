"""Kaggle kernel: paddy-08-weighted-conformal  (Task 18: src.experiments.weighted_conformal)

Thin wrapper. All logic lives in src/ (attached as the private code dataset paddy-yield-code).
Inputs (read-only): the saved prediction files of kernels paddy-06a-masked-models and
paddy-06b-masked-followups. No training. Outputs: /kaggle/working/08_weighted_conformal/ only.
"""

import json
import os
import sys
import zipfile
from pathlib import Path

EXPERIMENT = "08_weighted_conformal"
DATA_SLUG = "paddycast-masked"  # attached for the guard-rail convention; not read here
INPUT = Path("/kaggle/input")


def find_all(name: str) -> list[Path]:
    """os.walk with followlinks: Path.rglob skips symlinked dataset mounts on newer images."""
    return [Path(r) / name for r, _, files in os.walk(INPUT, followlinks=True) if name in files]


for r, _, files in os.walk(INPUT, followlinks=True):
    if len(Path(r).relative_to(INPUT).parts) <= 3:
        print(r, files[:8])

candidates = [p for p in find_all("COMMIT") if (p.parent / "src").is_dir()]
if not candidates:
    for z in find_all("repo.zip"):
        dest = Path("/kaggle/working/_code")
        zipfile.ZipFile(z).extractall(dest)
        candidates = [Path(r) / "COMMIT" for r, _, f in os.walk(dest) if "COMMIT" in f]
        break
if not candidates:
    raise SystemExit("Code dataset not found under /kaggle/input (see the listing above).")
repo = candidates[0].parent
sys.path.insert(0, str(repo))
commit = (repo / "COMMIT").read_text().strip()
if not (repo / "src" / "experiments" / "weighted_conformal.py").exists():
    raise SystemExit("code dataset has no weighted_conformal.py: version paddy-yield-code first")
for need in ("unmasked_L4__random_forest__seed42.parquet",
             "conformal_unmasked_L4__random_forest__seed42.parquet"):
    if not find_all(need):
        raise SystemExit(f"{need} not found: attach the 06a and 06b kernel outputs")

from src.kaggle_env import banner, output_dir  # noqa: E402

info = banner(DATA_SLUG, code_commit=commit, data_dir=INPUT)
out = output_dir(EXPERIMENT)
(out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))

from src.experiments.weighted_conformal import main  # noqa: E402

main(INPUT, out)
