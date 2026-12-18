"""Unavailable environment details must not be reported as known values."""

import subprocess
from unittest.mock import Mock

import pytest

from benchrep.records import runtime_environment as env


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.TimeoutExpired("git", 5)])
def test_git_unavailable_is_distinct_from_a_clean_checkout(monkeypatch, failure):
    monkeypatch.setattr(env.subprocess, "run", Mock(side_effect=failure))
    git, warnings = env._collect_git_provenance()
    assert not git["available"] and git["dirty"] is None and git["commit"] is None
    assert any("Git" in warning for warning in warnings)


@pytest.mark.parametrize("status, dirty", [("", False), (" M config.yaml", True), (None, None)])
def test_git_status_distinguishes_clean_modified_and_unreadable(monkeypatch, status, dirty):
    def git(*args):
        if args == ("rev-parse", "--show-toplevel"):
            return "/repo"
        if args[0] == "status":
            return status
        return None

    monkeypatch.setattr(env, "_run_git_command", git)
    record, warnings = env._collect_git_provenance()
    assert record["available"] and record["dirty"] is dirty
    assert any("commit" in warning for warning in warnings)
    assert any("working-tree" in warning for warning in warnings) == (status is None)


def test_environment_on_platforms_without_linux_system_calls(monkeypatch):
    monkeypatch.delattr(env.platform, "freedesktop_os_release", raising=False)
    monkeypatch.delattr(env.os, "sched_getaffinity", raising=False)
    monkeypatch.delattr(env.os, "sysconf", raising=False)
    monkeypatch.setattr(env.os, "cpu_count", lambda: 8)
    assert env._get_available_logical_cpu_count() == 8
    assert env._get_total_system_memory_bytes() is None
    assert env._get_os_distribution()["name"] is None


def test_missing_cuda_tools_are_reported_without_guessing_driver_versions(monkeypatch):
    def run(command, **kwargs):
        if command[0] == "nvcc":
            raise FileNotFoundError
        return subprocess.CompletedProcess(command, 1, stdout="failed")

    monkeypatch.setattr(env.subprocess, "run", run)
    monkeypatch.setattr(env.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(env.torch.backends.cudnn, "version", lambda: None)
    monkeypatch.setattr(env.torch.backends.cudnn, "is_available", lambda: False)
    stack, warnings = env._collect_accelerator_stack()
    assert stack["nvidia"]["driver_versions"] == []
    assert stack["nvidia"]["cuda_toolkit_version_on_path"] is None
    assert stack["cudnn"]["version"] is None
    assert any("driver version" in warning for warning in warnings)


@pytest.mark.parametrize("version, expected", [(8907, "8.9.7"), (91002, "9.10.2")])
def test_cudnn_version_encodings(version, expected):
    assert env._format_cudnn_version(version) == expected
