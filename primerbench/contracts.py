"""Shared report contracts and durable JSON writes."""
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any, TypedDict
from . import __version__


class Provenance(TypedDict):
    primerbench_version: str
    python_version: str
    operating_system: str
    architecture: str


def provenance() -> Provenance:
    return {"primerbench_version":__version__,"python_version":platform.python_version(),
            "operating_system":platform.system(),"architecture":platform.machine()}


def revision_fields(endpoint: dict[str, Any]) -> dict[str, str]:
    return {key: endpoint[key] for key in ("model_revision","engine_revision") if key in endpoint}


def validate_paths(*paths: str | Path | None) -> None:
    resolved = [Path(p).resolve() for p in paths if p is not None]
    if len(resolved) != len(set(resolved)):
        raise ValueError("Config, dataset, database and output paths must be distinct")


def atomic_json(path: str | Path, data: dict[str, Any]) -> None:
    """Write private local JSON atomically using a unique sibling temp file."""
    dest=Path(path)
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=dest.parent,
                                         prefix=".primerbench-",suffix=".tmp",delete=False) as f:
            temp=Path(f.name)
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        temp.replace(dest)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
