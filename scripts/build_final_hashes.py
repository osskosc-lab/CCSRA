from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "hashes.json"
INCLUDED_ROOTS = (
    ROOT / "src",
    ROOT / "tests",
    ROOT / "scripts",
    ROOT / "preregistration",
    ROOT / "artifacts",
    ROOT / "results",
    ROOT / "reports",
)
INCLUDED_FILES = (
    ROOT / ".gitattributes",
    ROOT / "README.md",
    ROOT / "CHANGELOG.md",
    ROOT / "pyproject.toml",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    paths = list(INCLUDED_FILES)
    for directory in INCLUDED_ROOTS:
        paths.extend(path for path in directory.rglob("*") if path.is_file())
    entries = {}
    for path in sorted(set(paths)):
        if path == OUTPUT or "__pycache__" in path.parts or "regression_quick" in str(path):
            continue
        relative = path.relative_to(ROOT).as_posix()
        entries[relative] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
    payload = {
        "version": "0.4.2",
        "hash_algorithm": "SHA256",
        "self_hash": "excluded because a manifest cannot contain its own stable digest",
        "files": entries,
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUTPUT} with {len(entries)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
