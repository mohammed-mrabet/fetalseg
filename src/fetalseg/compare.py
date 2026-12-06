"""Tableau comparatif des modèles évalués (lit les summary.json de chaque dossier de run).

    python -m fetalseg.compare runs/*_fold0 --out results/comparison.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _cell(m: dict, digits: int = 2) -> str:
    lo, hi = m["ci95"]
    return f"{m['mean']:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})"


def best_run(run_dirs: list[str]) -> str:
    """Dossier du modèle qui a la plus petite ADF moyenne (un modèle sans mesure n'est jamais choisi)."""

    def adf(d):
        v = json.loads((Path(d) / "summary.json").read_text())["adf_mm"]["mean"]
        return v if v == v else float("inf")

    return min((d for d in run_dirs if (Path(d) / "summary.json").is_file()), key=adf)


def compare(run_dirs: list[str]) -> str:
    rows = []
    for d in run_dirs:
        d = Path(d)
        summary, cfg = d / "summary.json", d / "config.json"
        if not summary.is_file():
            continue
        s = json.loads(summary.read_text())
        c = json.loads(cfg.read_text()) if cfg.is_file() else {"name": d.name}
        adf = s["adf_mm"]["mean"]
        rows.append((adf if adf == adf else float("inf"), c.get("name", d.name), s))  # NaN -> dernier
    rows.sort(key=lambda r: r[0])
    lines = [
        "| Modèle | ADF mm (IC 95 %) | DF mm | Dice | HD mm | ±2 mm | Échecs |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, name, s in rows:
        lines.append(
            f"| {name} | {_cell(s['adf_mm'])} | {s['df_mm']['mean']:+.2f} | {_cell(s['dice'], 4)} | "
            f"{s['hd_mm']['mean']:.2f} | {s['within_2mm']:.1%} | {s['n_failed']}/{s['n_images']} |"
        )
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    a = p.parse_args(argv)
    table = compare(a.runs)
    print(table)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
