"""Tests for ascim.utils.provenance, logging and the dummy run script."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ascim.utils import provenance
from ascim.utils.logging import LOG_FILENAME, get_logger
from ascim.utils.provenance import REPO_ROOT, create_run_dir, mark_invalid, write_metrics

RUN_FILES = {"config.yaml", "seed", "git_commit", "git_dirty", "env.json"}
ENV_KEYS = {
    "python", "torch", "cuda", "cuda_available", "gpu",
    "host_id", "conda_env", "pip_freeze_sha256",
    "cublas_workspace_config_at_start",
}


def test_run_dir_is_complete(tmp_path: Path) -> None:
    config = {"model": "kws_fc", "hw": {"b_out": 8, "sigma": 0.0}}
    run_dir = create_run_dir("unit", config, seed=7, runs_root=tmp_path)
    write_metrics(run_dir, {"acc": 0.5})

    assert run_dir.parent == tmp_path
    assert re.fullmatch(r"\d{8}-\d{6}_unit_[0-9a-f]{4}", run_dir.name)
    assert RUN_FILES | {"metrics.json"} <= {p.name for p in run_dir.iterdir()}
    assert yaml.safe_load((run_dir / "config.yaml").read_text()) == config
    assert (run_dir / "seed").read_text().strip() == "7"

    head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert (run_dir / "git_commit").read_text().strip() == head

    dirty = (run_dir / "git_dirty").read_text().strip()
    assert dirty in {"true", "false"}
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics == {"acc": 0.5, "git_dirty": dirty == "true"}

    env = json.loads((run_dir / "env.json").read_text())
    assert set(env) == ENV_KEYS
    assert re.fullmatch(r"[0-9a-f]{64}", env["pip_freeze_sha256"])


def test_run_dir_names_do_not_collide(tmp_path: Path) -> None:
    dirs = {create_run_dir("same", {}, seed=0, runs_root=tmp_path) for _ in range(5)}
    assert len(dirs) == 5


def test_require_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "git_state", lambda: ("abc", True))
    with pytest.raises(RuntimeError, match="dirty"):
        create_run_dir("x", {}, seed=0, runs_root=tmp_path, require_clean=True)
    assert list(tmp_path.iterdir()) == []
    create_run_dir("x", {}, seed=0, runs_root=tmp_path)  # allowed when not required

    monkeypatch.setattr(provenance, "git_state", lambda: ("abc", False))
    run_dir = create_run_dir("x", {}, seed=0, runs_root=tmp_path, require_clean=True)
    assert (run_dir / "git_dirty").read_text().strip() == "false"


def test_result_files_under_runs_do_not_make_the_tree_dirty(tmp_path: Path) -> None:
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True,  # noqa: E731
                                    capture_output=True)
    git("init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", "code.py")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init")
    assert provenance.git_state(tmp_path)[1] is False
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "metrics.json").write_text("{}\n")
    assert provenance.git_state(tmp_path)[1] is False  # results are not code
    (tmp_path / "code.py").write_text("x = 2\n")
    assert provenance.git_state(tmp_path)[1] is True


def test_mark_invalid_renames_and_keeps_files(tmp_path: Path) -> None:
    run_dir = create_run_dir("bad", {}, seed=0, runs_root=tmp_path)
    target = mark_invalid(run_dir, "clip bug\nin layer 2")
    assert not run_dir.exists()
    assert target.name == run_dir.name + "_INVALID"
    assert RUN_FILES <= {p.name for p in target.iterdir()}
    assert (target / "INVALID.txt").read_text() == "clip bug in layer 2\n"


def test_logger_writes_run_log(tmp_path: Path) -> None:
    logger = get_logger(tmp_path)
    logger.info("hello")
    for handler in logger.handlers:
        handler.flush()
    assert "hello" in (tmp_path / LOG_FILENAME).read_text()


def test_dummy_run_script(tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "dummy_run.py"),
         "--runs-root", str(tmp_path)],
        check=True, capture_output=True,
    )
    (run_dir,) = tmp_path.iterdir()
    assert "_dummy" in run_dir.name
    assert RUN_FILES | {"metrics.json", LOG_FILENAME} <= {p.name for p in run_dir.iterdir()}
    assert "dummy_metric" in json.loads((run_dir / "metrics.json").read_text())


def test_portable_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data = tmp_path / "datasets" / "ascim"
    monkeypatch.setenv("ASCIM_DATA", str(data))
    home = Path.home()
    raw = {
        "ckpt": {"path": str(REPO_ROOT / "runs" / "x" / "checkpoints" / "folded.pt")},
        "root": REPO_ROOT,
        "cache_dir": str(data / "cache" / "kws_abc"),
        "data_root": str(data),
        "elsewhere": [str(home / "other" / "file.txt"), ("note", 3, None, 1.5)],
        "sentence": f"loaded from {REPO_ROOT}/configs/hardware.yaml",
        "plain": "configs/hardware.yaml",
    }
    out = provenance.portable(raw)
    assert out == {
        "ckpt": {"path": "runs/x/checkpoints/folded.pt"},
        "root": ".",
        "cache_dir": "$ASCIM_DATA/cache/kws_abc",
        "data_root": "$ASCIM_DATA",
        "elsewhere": ["~/other/file.txt", ("note", 3, None, 1.5)],
        "sentence": "loaded from configs/hardware.yaml",
        "plain": "configs/hardware.yaml",
    }


def test_run_files_have_no_machine_paths_or_hostname(tmp_path: Path) -> None:
    import socket

    host = socket.gethostname()
    config = {"checkpoint": {"path": str(REPO_ROOT / "runs" / "a" / "folded.pt")},
              "sweep_file": REPO_ROOT / "configs" / "sweeps" / "kws_fc_full.yaml"}
    run_dir = create_run_dir("unit", config, seed=0, runs_root=tmp_path,
                             env_extra={"out": str(REPO_ROOT / "reports")})
    write_metrics(run_dir, {"cache_dir": str(Path.home() / "datasets" / "c"), "host": "x"})
    for name in ("config.yaml", "env.json", "metrics.json"):
        text = (run_dir / name).read_text()
        assert str(REPO_ROOT) not in text and str(Path.home()) not in text, name
        assert host not in text, name
    env = json.loads((run_dir / "env.json").read_text())
    assert "hostname" not in env
    assert env["host_id"] == provenance.host_id(host) and re.fullmatch(r"[0-9a-f]{8}", env["host_id"])
    assert env["out"] == "reports"
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["checkpoint"]["path"] == "runs/a/folded.pt"
    assert json.loads((run_dir / "metrics.json").read_text())["cache_dir"] == "~/datasets/c"
