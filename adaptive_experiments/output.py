"""Allocate persistent run directories with the output root's permissions."""

from pathlib import Path
from uuid import uuid4


def create_run_directory(root: Path, prefix: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    while True:
        output = root / f"{prefix}-{uuid4().hex}"
        try:
            output.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return output.resolve()
