r"""Create and restore local, non-Git source snapshots.

Usage (from project root, using the project Python):
  .venv\Scripts\python.exe scripts\snapshot.py create step1-v0.1
  .venv\Scripts\python.exe scripts\snapshot.py list
  .venv\Scripts\python.exe scripts\snapshot.py restore step1-v0.1

Restore first creates a timestamped safety snapshot of the current source.
Raw inputs, local configs, .venv and build outputs are never copied or deleted.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from check_release import iter_release_files


PROJECT_DIR = Path(__file__).resolve().parents[1]
SNAPSHOT_ROOT = PROJECT_DIR / "snapshots"


def snapshot_files() -> list[Path]:
    files = iter_release_files()
    return sorted(set(files), key=lambda path: path.as_posix())


def create_snapshot(name: str) -> Path:
    if not name or name in {".", ".."} or any(char in name for char in "\\/:*?\"<>|"):
        raise ValueError("Snapshot name must be a simple folder name")
    target = SNAPSHOT_ROOT / name
    if target.exists():
        raise FileExistsError(f"Snapshot already exists: {target}")
    files = snapshot_files()
    manifest = {
        "name": name,
        "created_at": datetime.now().astimezone().isoformat(),
        "source": "local non-Git snapshot",
        "files": [path.relative_to(PROJECT_DIR).as_posix() for path in files],
    }
    target.mkdir(parents=True)
    for path in files:
        relative = path.relative_to(PROJECT_DIR)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    (target / "snapshot-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def restore_snapshot(name: str) -> Path:
    source = SNAPSHOT_ROOT / name
    manifest_path = source / "snapshot-manifest.json"
    if not source.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError(f"Snapshot not found: {source}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    safety = create_snapshot(f"before-restore-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    for relative in manifest["files"]:
        source_file = source / relative
        destination = PROJECT_DIR / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination)
    print(f"Restored snapshot: {name}")
    print(f"Current files were first saved to: {safety}")
    return source


def list_snapshots() -> None:
    if not SNAPSHOT_ROOT.exists():
        print("No snapshots found")
        return
    for path in sorted(SNAPSHOT_ROOT.iterdir()):
        if path.is_dir() and (path / "snapshot-manifest.json").exists():
            print(path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("name")
    restore = subparsers.add_parser("restore")
    restore.add_argument("name")
    subparsers.add_parser("list")
    args = parser.parse_args()
    if args.command == "create":
        print(create_snapshot(args.name))
    elif args.command == "restore":
        restore_snapshot(args.name)
    else:
        list_snapshots()


if __name__ == "__main__":
    main()
