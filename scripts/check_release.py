"""Validate the portable release manifest without reading sensitive inputs.

This is a conservative preflight check, not a replacement for Git or secret scanning.
Run from any directory: python scripts/check_release.py
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]

REQUIRED_FILES = (
    ".gitattributes",
    ".gitignore",
    ".github/workflows/tests.yml",
    ".streamlit/config.toml.example",
    "README.md",
    "VERSION.md",
    "CONTRIBUTING.md",
    "brief.md",
    "CHANGELOG.md",
    "requirements.txt",
    "requirements.lock",
    "scripts/check_release.py",
    "scripts/snapshot.py",
    "bootstrap-environment.cmd",
    "start-app.cmd",
    "start-shared.cmd",
    "src/app.py",
    "src/analysis.py",
    "src/charts.py",
    "src/environment_check.py",
    "src/model_config.py",
    "src/evolution.py",
    "src/evolution_ui.py",
    "src/model_catalog.py",
    "src/stage_groups.py",
    "src/workload.py",
    "tests/test_app.py",
    "tests/test_charts.py",
    "tests/test_environment.py",
    "tests/test_model_config.py",
    "tests/test_evolution.py",
    "tests/test_stage_groups.py",
    "tests/test_workload.py",
    "outline.yaml",
    "sources.csv",
    "inputs/README.md",
    "configs/README.md",
)

SOURCE_SUFFIXES = {".py", ".md", ".txt", ".cmd", ".yml", ".yaml", ".toml", ".lock", ".example", ".csv"}
SOURCE_NAMES = {".gitattributes", ".gitignore"}
WINDOWS_HOME = "C:\\" + "Users\\"
UNIX_HOME = "/" + "home/"
MNT_WINDOWS = "/" + "mnt/c/"
PERSONAL_MARKERS = (WINDOWS_HOME, UNIX_HOME, MNT_WINDOWS)
LOCAL_ONLY_PREFIXES = (".venv/", "build/", "out/", "inputs/", "configs/")


def iter_release_files() -> list[Path]:
    """Select conservative source candidates without recursing into local data."""
    files = [PROJECT_DIR / name for name in REQUIRED_FILES]
    for root in (PROJECT_DIR / "notes", PROJECT_DIR / "examples"):
        if not root.exists():
            continue
        for path in root.rglob("*"):
            relative = path.relative_to(PROJECT_DIR).as_posix()
            if not path.is_file() or relative == "notes/environment.md":
                continue
            files.append(path)
    return files


def main() -> int:
    errors: list[str] = []
    files = iter_release_files()
    for relative in REQUIRED_FILES:
        if not (PROJECT_DIR / relative).is_file():
            errors.append(f"Missing required source file: {relative}")

    for path in files:
        relative = path.relative_to(PROJECT_DIR).as_posix()
        if any(relative.startswith(prefix) for prefix in LOCAL_ONLY_PREFIXES):
            if relative not in {"inputs/README.md", "configs/README.md"}:
                errors.append(f"Local-only path in release candidates: {relative}")
        if path.suffix.lower() not in SOURCE_SUFFIXES and path.name not in SOURCE_NAMES:
            errors.append(f"Binary or unrecognized release file needs review: {relative}")
            continue
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8-sig")
        for marker in PERSONAL_MARKERS:
            if marker in text and relative != "README.md":
                errors.append(f"Personal absolute path marker {marker!r}: {relative}")
        if not (PROJECT_DIR / "LICENSE").exists() and relative == "README.md":
            if "未添加 `LICENSE`" not in text:
                errors.append("README must disclose the absence of an open-source license")

    print("Release preflight: source and configuration only")
    print(f"Checked {len(files)} release candidate files")
    print("Not inspected: .venv/, build/, out/, input spreadsheets, real configs")
    if not (PROJECT_DIR / "LICENSE").exists():
        print("License: NOT SET; keep private until the owner chooses a license")
    if errors:
        print("\nFAILED:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("PASS: no blocked paths or personal absolute paths in release candidates")
    print("Still review git status --short --ignored and staged diffs before publishing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
