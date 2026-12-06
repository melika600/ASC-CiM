"""Run provenance (docs/spec.md §5 rules 2 and 3).

Every run lives in ``<runs_root>/<YYYYmmdd-HHMMSS>_<name>_<suffix>/`` and holds
``config.yaml``, ``seed``, ``git_commit``, ``git_dirty``, ``env.json``,
``metrics.json`` and a log.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUNS_ROOT = REPO_ROOT / "runs"
INVALID_SUFFIX = "_INVALID"
# Value at process start (import time), before the set_seed fallback can set it.
# None means the conda env did not provide it.
_CUBLAS_AT_START = os.environ.get("CUBLAS_WORKSPACE_CONFIG")


def host_id(hostname: str | None = None) -> str:
    """Short, stable id of the machine: first 8 hex digits of SHA-256(hostname).

    Lets runs from the same machine be grouped without writing the hostname.
    """
    name = socket.gethostname() if hostname is None else hostname
    return hashlib.sha256(name.encode()).hexdigest()[:8]


def portable(obj: Any) -> Any:
    """Copy of ``obj`` with machine-specific absolute paths made portable.

    Applied to every provenance file written for a run (``config.yaml``,
    ``metrics.json``, ``env.json``), to ``feature_stats.json`` and to
    ``map_figures.json``. In every string (and ``Path``), recursively through
    dicts, lists and tuples:

    * the repository root becomes a repo-relative path (the root itself: ``.``);
    * ``$ASCIM_DATA`` (if set) becomes the literal ``$ASCIM_DATA``;
    * any other path under the home directory becomes ``~/...``.

    Values are only rewritten, never dropped. Sweep resume is unaffected: its
    ``config_hash`` is computed from the in-memory config before writing.
    """
    if isinstance(obj, dict):
        return {portable(k): portable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(portable(v) for v in obj)
    if isinstance(obj, Path):
        obj = str(obj)
    if not isinstance(obj, str):
        return obj
    prefixes = [(str(REPO_ROOT), ".")]
    data = os.environ.get("ASCIM_DATA")
    if data:
        prefixes.append((str(Path(data).expanduser().resolve()), "$ASCIM_DATA"))
        prefixes.append((str(Path(data).expanduser()), "$ASCIM_DATA"))
    prefixes.append((str(Path.home()), "~"))
    for prefix, label in prefixes:
        if prefix in ("", "/"):
            continue
        if obj == prefix:
            return label
        if label == ".":
            obj = obj.replace(prefix + "/", "")
        else:
            obj = obj.replace(prefix + "/", label + "/")
    return obj


def git_state(repo: Path = REPO_ROOT) -> tuple[str, bool]:
    """Return ``(commit hash, dirty flag)`` of ``repo``.

    Outside a git repository the commit is ``"unknown"`` and the tree counts
    as dirty. Files under ``runs/`` are results, not code, and do not make the
    tree dirty (otherwise every run after the first uncommitted one would).
    """
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--", ".", ":(exclude)runs"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", True
    return commit, bool(status)


def collect_env() -> dict[str, Any]:
    """Describe the software and hardware environment of this process."""
    try:
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True, text=True, check=True,
        ).stdout
        freeze_hash: str | None = hashlib.sha256(freeze.encode()).hexdigest()
    except (subprocess.CalledProcessError, FileNotFoundError):
        freeze_hash = None
    cuda = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "host_id": host_id(),        # SHA-256(hostname)[:8]; the hostname is not written
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV") or Path(sys.prefix).name,
        "pip_freeze_sha256": freeze_hash,
        "cublas_workspace_config_at_start": _CUBLAS_AT_START,
    }


def gpu_status() -> list[dict[str, str]] | None:
    """Current load of every GPU from ``nvidia-smi`` (the GPU is shared), or ``None``."""
    fields = ["index", "name", "memory.used", "memory.total", "utilization.gpu"]
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return [dict(zip(fields, (v.strip() for v in line.split(",")), strict=True))
            for line in out.strip().splitlines()]


def create_run_dir(
    name: str,
    config: dict[str, Any],
    seed: int,
    runs_root: Path | str | None = None,
    require_clean: bool = False,
    env_extra: dict[str, Any] | None = None,
) -> Path:
    """Create a new run directory and write its provenance files.

    Args:
        name: short run name; becomes part of the directory name.
        config: fully resolved configuration (plain YAML-serializable types).
        seed: the run's seed.
        runs_root: parent directory; defaults to ``<repo>/runs``.
        require_clean: raise ``RuntimeError`` if the git tree is dirty, so a
            dirty tree cannot produce results that count.
        env_extra: extra entries for ``env.json`` (e.g. the device used and
            the GPU load at the start of the run).

    Returns:
        Path of the new directory. The name carries a random 4-character
        suffix so parallel sweep workers cannot collide.
    """
    commit, dirty = git_state()
    if require_clean and dirty:
        raise RuntimeError(
            "git tree is dirty (or not a repository) and require_clean=True; "
            "commit your changes before launching runs that count."
        )
    root = Path(runs_root) if runs_root is not None else DEFAULT_RUNS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    while True:
        # secrets, not random: must not repeat across identically seeded runs.
        run_dir = root / f"{stamp}_{name}_{secrets.token_hex(2)}"
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            continue
    (run_dir / "config.yaml").write_text(yaml.safe_dump(portable(config), sort_keys=False))
    (run_dir / "seed").write_text(f"{seed}\n")
    (run_dir / "git_commit").write_text(f"{commit}\n")
    (run_dir / "git_dirty").write_text("true\n" if dirty else "false\n")
    env = {**collect_env(), **(env_extra or {})}
    (run_dir / "env.json").write_text(json.dumps(portable(env), indent=2) + "\n")
    return run_dir


def write_metrics(run_dir: Path | str, metrics: dict[str, Any]) -> Path:
    """Write ``metrics.json`` into ``run_dir``, adding the run's ``git_dirty`` flag (paths: :func:`portable`)."""
    run_dir = Path(run_dir)
    dirty = (run_dir / "git_dirty").read_text().strip() == "true"
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(portable({**metrics, "git_dirty": dirty}), indent=2) + "\n")
    return path


def mark_invalid(run_dir: Path | str, reason: str) -> Path:
    """Rename a run with suffix ``_INVALID`` and record why. Never deletes.

    Returns the new path.
    """
    run_dir = Path(run_dir)
    target = run_dir.with_name(run_dir.name + INVALID_SUFFIX)
    run_dir.rename(target)
    (target / "INVALID.txt").write_text(" ".join(reason.split()) + "\n")
    return target
