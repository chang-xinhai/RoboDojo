#!/usr/bin/env python3
"""Pre-submission ICML anonymization export script (preserves citations & third-party provenance)."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

TEXT_EXTS = {".py", ".md", ".yml", ".yaml", ".toml", ".sh", ".json", ".txt"}
TEXT_NAMES = {".gitignore", "LICENSE"}
SKIP_FILES = {"export_anonymous_release.py", "TASK_SPEC.md"}
REPLACEMENTS = [
    (re.compile(r"FLASHTAC"), "ELASTOMER_TAC"),
    (re.compile(r"FlashTac"), "ElastomerTac"),
    (re.compile(r"flashtac"), "elastomer_tac"),
    (re.compile(r"chang-xinhai", re.IGNORECASE), "anonymous-author"),
    (re.compile(r"/data/bupt/xinhai"), "/workspace"),
    (re.compile(r"/data/bupt"), "/workspace"),
    (re.compile(r"pku-l40"), "gpu-node"),
    (re.compile(r"DepthCore", re.IGNORECASE), "AnonymousLab"),
    (re.compile(r"RoboDojo Contributors"), "Anonymous Contributors"),
    (re.compile(r"\bxinhai\b", re.IGNORECASE), "author_a"),
    (re.compile(r"欣海"), "Author_A"),
    (re.compile(r"圣涵"), "Author_B"),
    (re.compile(r"怡瑾"), "Author_C"),
    (re.compile(r"心怡"), "Author_D"),
    (re.compile(r"雨彤"), "Author_E"),
]


def _anonymize_relpath(rel: Path) -> Path:
    parts = []
    for part in rel.parts:
        new_part = part
        for pat, rep in REPLACEMENTS[:4]:
            new_part = pat.sub(rep, new_part)
        parts.append(new_part)
    return Path(*parts)


def export_anonymous(src_root: Path, dst_root: Path) -> int:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True)
    count = 0
    for p in src_root.rglob("*"):
        rel = p.relative_to(src_root)
        if any(part in {".git", ".deps", "outputs", "__pycache__", "third_party", "assets"} for part in rel.parts):
            continue
        if p.name in SKIP_FILES:
            continue
        out = dst_root / _anonymize_relpath(rel)
        if p.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in TEXT_EXTS or p.name in TEXT_NAMES:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat, rep in REPLACEMENTS:
                txt = pat.sub(rep, txt)
            out.write_text(txt, encoding="utf-8")
        else:
            shutil.copy2(p, out)
        count += 1
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description="Export anonymized ICML submission code bundle.")
    ap.add_argument("--src", default=".", help="Source repo root.")
    ap.add_argument("--dst", required=True, help="Destination anonymized export directory.")
    args = ap.parse_args()
    n = export_anonymous(Path(args.src).resolve(), Path(args.dst).resolve())
    print(f"[RoboExact] Exported {n} anonymized files -> {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
