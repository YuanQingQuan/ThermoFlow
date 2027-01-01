"""Write and inspect MANIFEST.sha256 for every frozen release file.

The manifest covers source, data, model, asset, documentation, manuscript, and
license files.  Generated outputs (``outputs/``) and interpreter/build caches
are excluded because ``release.run_all`` recreates them.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from . import config

INCLUDE = ["code", "data", "models", "assets", "docs", "manuscript",
           "README.md", "requirements-lock.txt", "LICENSE"]
SKIP_SUFFIX = {".pyc", ".pyo", ".tmp", ".log", ".aux", ".out", ".blg", ".bbl",
               ".build", ".bak", ".synctex"}
SKIP_DIRS = {"__pycache__", "catboost_info", ".pytest_cache"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_release_files() -> list[Path]:
    files: list[Path] = []
    for name in INCLUDE:
        p = config.ROOT / name
        if not p.exists():
            continue
        candidates = [p] if p.is_file() else sorted(p.rglob("*"))
        for f in candidates:
            if not f.is_file() or f.suffix.lower() in SKIP_SUFFIX:
                continue
            if any(part in SKIP_DIRS for part in f.parts):
                continue
            files.append(f)
    return files


def manifest_rows() -> list[tuple[str, str]]:
    return [(sha256(f), f.relative_to(config.ROOT).as_posix())
            for f in iter_release_files()]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="compare the manifest with the current tree instead of writing")
    args = parser.parse_args(argv)

    rows = manifest_rows()
    out = config.ROOT / "MANIFEST.sha256"
    if args.check:
        if not out.exists():
            raise SystemExit("MANIFEST.sha256 is missing")
        listed = {}
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, rel = line.split(maxsplit=1)
                listed[rel.strip()] = digest
        current = {rel: digest for digest, rel in rows}
        problems = []
        for rel, digest in current.items():
            if rel not in listed:
                problems.append(f"unlisted: {rel}")
            elif listed[rel] != digest:
                problems.append(f"hash mismatch: {rel}")
        for rel in sorted(set(listed) - set(current)):
            problems.append(f"stale entry: {rel}")
        if problems:
            raise SystemExit("\n".join(problems))
        print(f"manifest OK ({len(rows)} files)")
        return

    out.write_text("\n".join(f"{h}  {r}" for h, r in rows) + "\n", encoding="utf-8")
    print(f"wrote {out} with {len(rows)} files")


if __name__ == "__main__":
    main()
