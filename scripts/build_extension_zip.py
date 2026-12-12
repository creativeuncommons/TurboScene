#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build and verify the TurboScene Blender extension ZIP archive."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Iterator
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile


REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = REPO_ROOT / "addon"
PACKAGE_DIR = REPO_ROOT / "turboscene"
DEFAULT_OUTPUT = REPO_ROOT / "dist" / "turboscene-extension.zip"

REQUIRED_MEMBERS = frozenset(
    {
        "blender_manifest.toml",
        "__init__.py",
        "LICENSE",
        "turboscene/__init__.py",
        "turboscene/native/metalfx_upscaler/main.swift",
    }
)

EXCLUDED_BUILD_DIR = Path("native") / "metalfx_upscaler" / "build"


def _raise_walk_error(error: OSError) -> None:
    """Prevent filesystem traversal errors from silently omitting package files."""
    raise error


def _iter_package_files() -> Iterator[tuple[Path, str]]:
    """Yield package source paths and their POSIX archive member names."""
    if not PACKAGE_DIR.is_dir():
        raise FileNotFoundError(f"Package directory not found: {PACKAGE_DIR}")

    for root, dirs, files in os.walk(PACKAGE_DIR, onerror=_raise_walk_error):
        directory = Path(root)
        relative_dir = directory.relative_to(PACKAGE_DIR)

        # Prune excluded directories before descending into them.
        dirs[:] = sorted(
            name
            for name in dirs
            if name != "__pycache__"
            and relative_dir / name != EXCLUDED_BUILD_DIR
        )

        for name in sorted(files):
            if name == ".DS_Store" or name.endswith(".pyc"):
                continue

            source = directory / name
            if source.is_file():
                yield source, source.relative_to(REPO_ROOT).as_posix()


def _iter_archive_files() -> Iterator[tuple[Path, str]]:
    """Yield all extension source files and their archive member names."""
    license_path = ADDON_DIR / "LICENSE"
    if not license_path.is_file():
        license_path = REPO_ROOT / "LICENSE"

    root_files = (
        (ADDON_DIR / "blender_manifest.toml", "blender_manifest.toml"),
        (ADDON_DIR / "__init__.py", "__init__.py"),
        (license_path, "LICENSE"),
    )

    for source, member in root_files:
        if not source.is_file():
            raise FileNotFoundError(f"Required extension file not found: {source}")
        yield source, member

    yield from _iter_package_files()


def _verify_archive(archive_path: Path) -> int:
    """Verify required members and CRC integrity, returning the file count."""
    with ZipFile(archive_path, mode="r") as archive:
        members = [
            info.filename for info in archive.infolist() if not info.is_dir()
        ]
        missing = REQUIRED_MEMBERS.difference(members)

        if missing:
            raise RuntimeError(
                "Extension archive is missing required members: "
                + ", ".join(sorted(missing))
            )

        if len(members) != len(set(members)):
            raise RuntimeError("Extension archive contains duplicate file names")

        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise RuntimeError(
                f"Extension archive contains a corrupt member: {corrupt_member}"
            )

        return len(members)


def build_extension_zip(output_path: Path) -> tuple[int, int]:
    """Build the archive atomically and return its file count and size in bytes."""
    output_path = output_path.expanduser().resolve()

    if output_path.is_relative_to(PACKAGE_DIR.resolve()):
        raise ValueError("The output ZIP must be outside the turboscene package")

    sources = list(_iter_archive_files())

    if any(source.resolve() == output_path for source, _ in sources):
        raise ValueError(f"Output path would overwrite a source file: {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Publish the archive only after successful construction and verification.
    with TemporaryDirectory(
        prefix=".turboscene-build-",
        dir=output_path.parent,
    ) as temp_dir:
        temp_archive = Path(temp_dir) / "extension.zip"

        with ZipFile(
            temp_archive,
            mode="w",
            compression=ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:
            for source, member in sources:
                archive.write(source, arcname=member)

        file_count = _verify_archive(temp_archive)
        size_bytes = temp_archive.stat().st_size
        temp_archive.replace(output_path)

    return file_count, size_bytes


def main() -> int:
    """Parse command-line arguments and build the Blender extension."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        metavar="ZIP_PATH",
        help="Output archive path (default: dist/turboscene-extension.zip)",
    )
    args = parser.parse_args()

    try:
        output_path = args.out.expanduser().resolve()
        file_count, size_bytes = build_extension_zip(output_path)
    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        print(f"Extension build failed: {exc}", file=sys.stderr)
        return 1

    print(f"Built and verified {output_path}")
    print(f"Files: {file_count:,}")
    print(f"Size: {size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
