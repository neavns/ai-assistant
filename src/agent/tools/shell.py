"""Guarded shell command execution with hard timeouts and process-group cleanup."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

from agent.tools.safety import check_command_safety, truncate_output


def execute_command(
    project_root: Path,
    command: str,
    *,
    timeout_seconds: int,
    max_chars: int,
) -> str:
    """Run a shell command inside project_root with timeout and output capping."""
    check_command_safety(command)
    root = project_root.resolve()
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc)
        return f"Error: Command timed out after {timeout_seconds}s: {command}"

    return _format_command_result(proc.returncode, stdout, stderr, max_chars)


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    """Kill the entire process group started by subprocess.Popen."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()


def _format_command_result(
    exit_code: int,
    stdout: str,
    stderr: str,
    max_chars: int,
) -> str:
    """Format exit code and truncated stdout/stderr for the model."""
    parts = [f"exit_code: {exit_code}"]
    if stdout.strip():
        parts.append(f"stdout:\n{stdout.rstrip()}")
    if stderr.strip():
        parts.append(f"stderr:\n{stderr.rstrip()}")
    return truncate_output("\n".join(parts), max_chars)
