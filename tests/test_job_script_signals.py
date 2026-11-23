# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A TERM to the batch shell (``scancel --signal=TERM --batch``, ``#SBATCH --signal=B:TERM@<s>``) reaches the
orchestrator once, the shell waits for its cleanup (host_setup's teardown), and the job exits with its status."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import yaml

from srtctl.cli import submit as submit_cli
from srtctl.core.config import load_config
from srtctl.core.processes import setup_signal_handlers

RECIPE = {
    "schema": 2,
    "name": "signals",
    "model": {"path": "/model", "container": "/image.sqsh", "precision": "fp8"},
    "resources": {"gpu_type": "b200", "gpus_per_node": 8},
    "engine": "sglang",
    "roles": {"agg": {"nodes": 1, "workers": 1}},
    "benchmark": {"type": "manual"},
}
# A stand-in for uv: `uv run ... -m srtctl.cli.do_sweep` is an orchestrator that traps TERM, "tears down" for a while
# (logging each TERM it gets) and exits 1; without a TERM it exits $SWEEP_RC.
UV = """#!/bin/bash
case "$1" in
  --version) echo "uv 0.0.0" ;;
  sync) ;;
  run)
    trap 'echo term >> "$MOCK_DIR/terms"; if [ ! -f "$MOCK_DIR/teardown" ]; then sleep 1; echo teardown > "$MOCK_DIR/teardown"; exit 1; fi' TERM
    echo started > "$MOCK_DIR/started"
    sleep "${SWEEP_SECONDS:-30}" & wait $!
    exit "${SWEEP_RC:-0}" ;;
esac
"""


def _script(tmp_path: Path, monkeypatch) -> tuple[Path, dict[str, str]]:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump(RECIPE))
    source = tmp_path / "srt-slurm"
    (source / "bin").mkdir(parents=True)
    (source / "bin" / "uv").write_text(UV)
    (source / "bin" / "uv").chmod(0o755)
    settings = {"srtctl_root": str(source), "output_dir": str(tmp_path / "outputs")}
    monkeypatch.setattr(submit_cli, "get_srtslurm_setting", lambda key, default=None: settings.get(key, default))
    script = tmp_path / "sbatch_script.sh"
    script.write_text(submit_cli.generate_minimal_sbatch_script(load_config(recipe), recipe))
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "SLURM_JOB_ID": "7", "MOCK_DIR": str(tmp_path)}
    return script, env


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + 20
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.05)


def test_a_term_to_the_batch_shell_reaches_the_orchestrator_once(tmp_path: Path, monkeypatch) -> None:
    script, env = _script(tmp_path, monkeypatch)
    proc = subprocess.Popen(["bash", str(script)], env=env, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    _wait_for(tmp_path / "started")
    proc.send_signal(signal.SIGTERM)  # scancel --signal=TERM --batch: this shell alone
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)  # a second one (the time limit's own) is not forwarded
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 1, out  # the orchestrator's status, after its cleanup
    assert (tmp_path / "teardown").read_text() == "teardown\n"
    assert (tmp_path / "terms").read_text() == "term\n", out
    assert "forwarding SIGTERM to the orchestrator" in out
    assert "Sweep failed (exit code: 1)" in out


def test_without_a_signal_the_job_exits_with_the_orchestrators_status(tmp_path: Path, monkeypatch) -> None:
    script, env = _script(tmp_path, monkeypatch)
    for rc in ("0", "3"):
        run = subprocess.run(["bash", str(script)], env={**env, "SWEEP_SECONDS": "0", "SWEEP_RC": rc}, cwd=tmp_path,
                             capture_output=True, text=True, timeout=30)
        assert run.returncode == int(rc), run.stdout
        assert not (tmp_path / "terms").exists()


def test_a_second_signal_does_not_abort_the_cleanup(monkeypatch) -> None:
    stop_event, registry, handlers = threading.Event(), type("R", (), {"cleanup": lambda self: None})(), {}
    monkeypatch.setattr("srtctl.core.processes.signal.signal", lambda sig, handler: handlers.__setitem__(sig, handler))
    setup_signal_handlers(stop_event, registry)
    try:
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        raise AssertionError("the first signal must exit")
    except SystemExit as e:
        assert e.code == 1
    assert stop_event.is_set()
    handlers[signal.SIGTERM](signal.SIGTERM, None)  # during cleanup: returns, no SystemExit
