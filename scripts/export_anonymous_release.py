#!/usr/bin/env python3
"""Pre-submission ICML anonymization export script (preserves citations, CAD USD assets & provenance)."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

TEXT_EXTS = {".py", ".md", ".yml", ".yaml", ".toml", ".sh", ".json", ".txt"}
TEXT_NAMES = {".gitignore", "LICENSE"}
SKIP_FILES = {"export_anonymous_release.py", "TASK_SPEC.md"}
SKIP_TOP_DIRS = {".git", ".deps", "outputs", "__pycache__", "third_party"}
SKIP_ASSET_SUBPATHS = {
    ("assets", "robots", "fr3_duo_usd"),
    ("assets", "robots", "franka_description"),
    ("assets", "stencils"),
    ("assets", "generated"),
}

REPLACEMENTS = [
    (re.compile(r"FLASHTAC"), "ELASTOMER_TAC"),
    (re.compile(r"FlashTac"), "ElastomerTac"),
    (re.compile(r"flashtac"), "elastomer_tac"),
    (re.compile(r"chang-xinhai", re.IGNORECASE), "anonymous-author"),
    (re.compile(r"RoboDojo Contributors"), "Anonymous Contributors"),
    (re.compile(r"RoboDojo", re.IGNORECASE), "BenchmarkBase"),
    (re.compile(r"RoboExact-20261205"), "archive-branch"),
    (re.compile(r"TASK_SPEC\.md"), "SPEC.md"),
    (re.compile(r"setup_l40\.sh"), "setup_env.sh"),
    (re.compile(r"/data/bupt/xinhai"), "/workspace"),
    (re.compile(r"/data/bupt"), "/workspace"),
    (re.compile(r"pku-l40"), "gpu-node"),
    (re.compile(r'ROBOEXACT_EXCLUDED_GPUS="\$\{ROBOEXACT_EXCLUDED_GPUS:-3,4\}"'), 'ROBOEXACT_EXCLUDED_GPUS="${ROBOEXACT_EXCLUDED_GPUS:-}"'),
    (re.compile(r"skip (known faulty|broken L40|broken) (slots|GPUs) `?3`? (&|and) `?4`?!?", re.IGNORECASE), "auto-select healthy CUDA GPU"),
    (re.compile(r"cuda:3\s*(?:&|and)\s*cuda:4", re.IGNORECASE), "any unhealthy GPU"),
    (re.compile(r"/opt/homebrew/bin/blender"), "blender"),
    (re.compile(r"DepthCore", re.IGNORECASE), "AnonymousLab"),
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
        for pat, rep in REPLACEMENTS[:9]:
            new_part = pat.sub(rep, new_part)
        parts.append(new_part)
    return Path(*parts)


def _should_skip(rel: Path) -> bool:
    if any(part in SKIP_TOP_DIRS for part in rel.parts):
        return True
    for prefix in SKIP_ASSET_SUBPATHS:
        if rel.parts[: len(prefix)] == prefix:
            return True
    return False


def export_anonymous(src_root: Path, dst_root: Path) -> int:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True)
    count = 0
    for p in src_root.rglob("*"):
        rel = p.relative_to(src_root)
        if _should_skip(rel):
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
