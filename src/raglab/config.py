"""Paths and shared helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
DATA = ROOT / "data"
WORK = REPORTS / "_work"  # scratch files (git-ignored)


def ensure_dirs() -> None:
    for p in (REPORTS, DATA, WORK):
        p.mkdir(parents=True, exist_ok=True)


def fast_mode() -> bool:
    """RAGLAB_FAST=1 shrinks sweeps so CI / tests stay quick."""
    return os.environ.get("RAGLAB_FAST", "0") == "1"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def md_table(rows: list[dict], cols: list[str] | None = None, floatfmt: str = "{:.4f}") -> str:
    """Render a list of dicts as a GitHub markdown table (numbers formatted from code)."""
    if not rows:
        return "_no rows_\n"
    cols = cols or list(rows[0].keys())

    def fmt(v):
        return floatfmt.format(v) if isinstance(v, float) else str(v)

    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out) + "\n"
