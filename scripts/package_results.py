#!/usr/bin/env python3
"""Create a checksummed ZIP containing complete research-result artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

REPRODUCIBILITY_FILES = [
    Path("configs/benchmark.yaml"),
    Path("configs/models.yaml"),
    Path("configs/generation_deterministic.yaml"),
]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--access-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    validation_path = args.run_dir / "validation" / "validation_report.json"
    validation = json.loads(validation_path.read_text())
    if not validation.get("passed"):
        raise SystemExit("Refusing to package a run whose integrity validation did not pass")
    presentation = args.run_dir / "reports" / "benchmark_results.pptx"
    if not presentation.exists():
        raise SystemExit(f"Presentation is missing: {presentation}")

    files: list[tuple[Path, Path]] = []
    for source_root, archive_root in (
        (args.run_dir, Path(args.run_dir.name)),
        (args.access_dir, Path("access_preflight")),
    ):
        files.extend(
            (path, archive_root / path.relative_to(source_root))
            for path in source_root.rglob("*")
            if path.is_file()
        )
    files.extend(
        (path, Path("reproducibility") / path) for path in REPRODUCIBILITY_FILES if path.exists()
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    provenance = json.dumps(
        {
            "git_commit": commit,
            "run_dir": str(args.run_dir.resolve()),
            "access_dir": str(args.access_dir.resolve()),
            "validation_passed": True,
        },
        indent=2,
        sort_keys=True,
    ).encode()
    checksum_lines = [
        f"{digest(source)}  {archive_path.as_posix()}"
        for source, archive_path in sorted(files, key=lambda value: str(value[1]))
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        args.output,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as archive:
        for source, archive_path in files:
            archive.write(source, archive_path.as_posix())
        archive.writestr("PROVENANCE.json", provenance)
        archive.writestr("SHA256SUMS.txt", "\n".join(checksum_lines) + "\n")

    with zipfile.ZipFile(args.output) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise SystemExit(f"ZIP integrity check failed at {corrupt}")
    checksum_path = args.output.with_suffix(args.output.suffix + ".sha256")
    checksum_path.write_text(f"{digest(args.output)}  {args.output.name}\n")
    print(args.output)
    print(checksum_path)


if __name__ == "__main__":
    main()
