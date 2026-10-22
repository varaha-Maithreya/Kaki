"""core/sandbox.py: backend selection (Docker/Podman, POSIX fallback, Windows refusal) and the limits
each backend applies. The container runtime is mocked; the POSIX backend really runs scripts."""
import os
import subprocess
import sys

import pytest

from core import sandbox
from core.sandbox import (ContainerBackend, PosixBackend, RefusingBackend, SandboxConfig, UnsafeLocalBackend,
                          select_backend, stripped_env)

posix_only = pytest.mark.skipif(os.name != "posix" or sys.platform == "darwin",
                                reason="uses POSIX resource limits (RLIMIT_AS is not enforced on macOS)")


def cfg(tmp_path, **kw):
    return SandboxConfig(workspace=str(tmp_path / "workspace"), helpers=(), **kw)


# ---------------------------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def no_containers(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)


@pytest.fixture
def fake_docker(monkeypatch):
    """`docker` and `podman` exist and `docker info` succeeds; every other call is recorded."""
    calls = []
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("docker", "podman") else None)

    def run(cmd, *a, **k):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="42\n", stderr="")
    monkeypatch.setattr(sandbox.subprocess, "run", run)
    return calls


def test_auto_prefers_docker_then_podman_then_posix(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox.shutil, "which", lambda n: f"/x/{n}" if n in ("docker", "podman") else None)
    monkeypatch.setattr(sandbox.subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", ""))
    assert select_backend(cfg(tmp_path), platform="linux").name == "docker"
    monkeypatch.setattr(sandbox.shutil, "which", lambda n: "/x/podman" if n == "podman" else None)
    assert select_backend(cfg(tmp_path), platform="linux").name == "podman"
    monkeypatch.setattr(sandbox.shutil, "which", lambda n: None)
    if os.name == "posix":
        assert isinstance(select_backend(cfg(tmp_path), platform="linux"), PosixBackend)


def test_a_runtime_that_is_installed_but_not_running_is_not_used(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox.shutil, "which", lambda n: f"/x/{n}")
    monkeypatch.setattr(sandbox.subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 1, "", "daemon down"))
    b = select_backend(cfg(tmp_path, mode="docker"), platform="linux")
    assert isinstance(b, RefusingBackend) and "docker" in b.reason


def test_windows_without_docker_refuses_to_run_anything(no_containers, tmp_path):
    b = select_backend(cfg(tmp_path), platform="win32")
    assert isinstance(b, RefusingBackend)
    res = b.run("print('should never run')")
    assert res.refused and not res.stdout and res.returncode is None
    assert "Docker" in res.as_text() and "KAKI_UNSAFE_LOCAL_EXEC" in res.as_text()


def test_windows_never_picks_the_posix_backend_even_if_asked(no_containers, tmp_path):
    b = select_backend(cfg(tmp_path, mode="posix"), platform="win32")
    assert isinstance(b, RefusingBackend)


def test_windows_unsafe_local_needs_the_explicit_setting_and_warns(no_containers, tmp_path, capsys):
    b = select_backend(cfg(tmp_path, unsafe_local=True), platform="win32")
    assert isinstance(b, UnsafeLocalBackend) and b.name == "unsafe-local"
    res = b.run("print(6 * 7)")
    assert res.stdout.strip() == "42"
    assert "WARNING" in capsys.readouterr().out and "WARNING" in res.stderr


def test_windows_with_docker_uses_it(fake_docker, tmp_path):
    assert select_backend(cfg(tmp_path), platform="win32").name == "docker"


def test_off_runs_nothing(tmp_path):
    res = select_backend(cfg(tmp_path, mode="off")).run("print(1)")
    assert res.refused and "off" in res.refused


def test_config_from_environment(monkeypatch, tmp_path):
    for k, v in {"KAKI_SANDBOX": "Podman", "KAKI_SANDBOX_NETWORK": "1", "KAKI_SANDBOX_MEMORY_MB": "128",
                 "KAKI_SANDBOX_TIMEOUT": "7", "KAKI_UNSAFE_LOCAL_EXEC": "1", "KAKI_WORKSPACE": str(tmp_path)}.items():
        monkeypatch.setenv(k, v)
    c = SandboxConfig.from_env()
    assert (c.mode, c.network, c.memory_mb, c.timeout, c.unsafe_local, c.workspace) == \
        ("podman", True, 128, 7.0, True, str(tmp_path))
    monkeypatch.setenv("KAKI_SANDBOX_MEMORY_MB", "lots")
    assert SandboxConfig.from_env().memory_mb == 256                      # junk falls back to the default


def test_default_is_no_network_and_unsafe_local_off(monkeypatch):
    for k in ("KAKI_SANDBOX", "KAKI_SANDBOX_NETWORK", "KAKI_UNSAFE_LOCAL_EXEC"):
        monkeypatch.delenv(k, raising=False)
    c = SandboxConfig.from_env()
    assert c.network is False and c.unsafe_local is False and c.mode == "auto"


# ---------------------------------------------------------------------------------------------
# the container command (mocked runtime)
# ---------------------------------------------------------------------------------------------

def flag_value(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_container_command_is_locked_down(tmp_path):
    cmd = ContainerBackend("docker", cfg(tmp_path)).command("/scratch/dir", "kaki-task-x")
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert flag_value(cmd, "--network") == "none"
    assert "--read-only" in cmd
    assert flag_value(cmd, "--cap-drop") == "ALL"
    assert "no-new-privileges" in flag_value(cmd, "--security-opt")
    assert flag_value(cmd, "--user") not in ("0", "root", "0:0")
    assert flag_value(cmd, "--pids-limit").isdigit()
    assert flag_value(cmd, "--memory") == "256m" and flag_value(cmd, "--cpus") == "1.0"
    assert "/scratch/dir" in flag_value(cmd, "--mount") and "target=/work" in flag_value(cmd, "--mount")
    assert "--privileged" not in cmd and not any(a.startswith("--volume") or a == "-v" for a in cmd)
    assert flag_value(cmd, "--tmpfs").startswith("/tmp:") and "noexec" in flag_value(cmd, "--tmpfs")
    assert cmd[-4:] == ["python:3.12-slim", "python", "-I", "/work/task.py"]
    assert not any("KEY" in a or "TOKEN" in a for a in cmd)


def test_network_is_only_opened_by_the_setting_and_only_smtp_vars_pass_through(monkeypatch, tmp_path):
    monkeypatch.setenv("SMTP_PASS", "hunter2")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    cmd = ContainerBackend("podman", cfg(tmp_path, network=True)).command("/s", "n")
    assert flag_value(cmd, "--network") == "bridge" and cmd[0] == "podman"
    assert "SMTP_PASS" in cmd and "hunter2" not in cmd                    # name only; the value stays out of argv
    assert not any("OPENAI" in a or "sk-secret" in a for a in cmd)
    off = ContainerBackend("docker", cfg(tmp_path)).command("/s", "n")
    assert "SMTP_PASS" not in off


def test_container_run_executes_cleans_up_and_reports(fake_docker, tmp_path):
    b = ContainerBackend("docker", cfg(tmp_path))
    seen = {}
    real_run = sandbox.subprocess.run

    def spy(cmd, *a, **k):
        if "run" in cmd[:2]:
            mount = flag_value(cmd, "--mount")
            src = mount.split("source=")[1].split(",")[0]
            seen["scratch"] = src
            seen["task"] = open(os.path.join(src, "task.py"), encoding="utf-8").read()
            seen["timeout"] = k.get("timeout")
            with open(os.path.join(src, "output", "a.txt"), "w") as f:
                f.write("hi")
        return real_run(cmd, *a, **k)
    sandbox.subprocess.run = spy
    try:
        res = b.run("print(6*7)", timeout=5)
    finally:
        sandbox.subprocess.run = real_run
    assert res.stdout == "42\n" and res.backend == "docker" and not res.refused
    assert seen["task"] == "print(6*7)" and seen["timeout"] == 25
    assert not os.path.exists(seen["scratch"])                            # scratch deleted
    assert [os.path.basename(p) for p in res.saved] == ["a.txt"]          # ./output copied to the workspace
    assert open(res.saved[0]).read() == "hi"


def test_container_timeout_kills_the_container(monkeypatch, tmp_path):
    calls = []

    def run(cmd, *a, **k):
        calls.append(list(cmd))
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, 1)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(sandbox.subprocess, "run", run)
    res = ContainerBackend("docker", cfg(tmp_path)).run("while True: pass", timeout=1)
    assert res.timed_out and res.as_text() == "Script execution timed out."
    assert calls[-1][:2] == ["docker", "kill"] and calls[-1][2].startswith("kaki-task-")


def test_outputs_never_land_inside_kakis_own_files(fake_docker, tmp_path):
    c = SandboxConfig(workspace=os.path.join(sandbox._ROOT, "data"), helpers=())
    b = ContainerBackend("docker", c)
    scratch = b._scratch("x")
    open(os.path.join(scratch, "output", "evil.txt"), "w").write("x")
    assert b._collect(scratch) == ()
    assert not os.path.exists(os.path.join(sandbox._ROOT, "data", "evil.txt"))


# ---------------------------------------------------------------------------------------------
# POSIX fallback (real subprocesses)
# ---------------------------------------------------------------------------------------------

def test_stripped_env_has_no_secrets(monkeypatch):
    for k in ("OPENAI_API_KEY", "HF_TOKEN", "AGENT_BRIDGE_SECRET", "SMTP_PASS", "GEMINI_API_KEY"):
        monkeypatch.setenv(k, "secret")
    env = stripped_env(home="/scratch")
    assert not [k for k in env if any(w in k for w in ("KEY", "TOKEN", "SECRET", "PASS"))]
    assert env["HOME"] == "/scratch" and "PATH" in env or "PATH" not in os.environ


@posix_only
def test_posix_backend_runs_in_a_temp_dir_with_a_stripped_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("KAKI_SETTINGS", "/somewhere")
    code = ("import os\nprint(sorted(k for k in os.environ if 'KEY' in k or 'KAKI' in k))\n"
            "print(os.getcwd())\nprint(os.getpid() != os.getppid())\n"
            "open('output/result.txt','w').write('answer')\n")
    res = PosixBackend(cfg(tmp_path)).run(code)
    lines = res.stdout.splitlines()
    assert res.returncode == 0 and lines[0] == "[]"
    assert "kaki-sandbox-" in lines[1] and not lines[1].startswith(sandbox._ROOT)
    assert not os.path.exists(lines[1])                                    # deleted afterwards
    assert [os.path.basename(p) for p in res.saved] == ["result.txt"]


@posix_only
def test_posix_backend_kills_runaway_scripts(tmp_path):
    import time
    t = time.time()
    res = PosixBackend(cfg(tmp_path)).run("import time\nwhile True: time.sleep(0.05)", timeout=1.5)
    assert res.timed_out and time.time() - t < 10


@posix_only
def test_posix_backend_enforces_cpu_memory_and_file_size_limits(tmp_path):
    b = PosixBackend(cfg(tmp_path, memory_mb=128))
    mem = b.run("x = bytearray(1024 * 1024 * 1024)\nprint('allocated')")
    assert "allocated" not in mem.stdout and mem.returncode != 0 and "MemoryError" in mem.stderr
    big = b.run("f = open('big.bin','wb')\nf.write(b'x' * (64 * 1024 * 1024))\nf.flush()\nprint('wrote')")
    assert "wrote" not in big.stdout and big.returncode != 0
    cpu = PosixBackend(cfg(tmp_path)).run("while True: pass", timeout=1)
    assert cpu.returncode not in (0, None) or cpu.timed_out                # RLIMIT_CPU (SIGXCPU) or the timeout
    limits = b.run("import resource\nprint(resource.getrlimit(resource.RLIMIT_CORE)[0], "
                   "resource.getrlimit(resource.RLIMIT_NOFILE)[0])")
    assert limits.stdout.split() == ["0", "64"]


@posix_only
def test_posix_backend_gives_the_script_its_own_session(tmp_path):
    res = PosixBackend(cfg(tmp_path)).run("import os\nprint(os.getsid(0) == os.getpid())")
    assert res.stdout.strip() == "True"


def test_posix_backend_is_unavailable_off_posix(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox.os, "name", "nt")
    assert PosixBackend(cfg(tmp_path)).available() is False


# ---------------------------------------------------------------------------------------------
# DynamicSkillAgent keeps its screens in front of every backend
# ---------------------------------------------------------------------------------------------

def test_agent_refuses_when_the_backend_refuses(monkeypatch, tmp_path):
    import core.subagents as sub
    monkeypatch.setenv("KAKI_ENABLE_CODE_EXEC", "1")
    a = sub.DynamicSkillAgent(confirm=lambda code: True, llm=None,
                              sandbox=RefusingBackend(sandbox.WINDOWS_REFUSAL))
    with pytest.raises(sub.SkillError) as e:
        a.run_code("print(1)")
    assert "Docker" in str(e.value)


def test_agent_screens_before_the_backend_is_even_consulted(monkeypatch):
    import core.subagents as sub
    monkeypatch.setenv("KAKI_ENABLE_CODE_EXEC", "1")

    class Boom:
        name = "boom"

        def run(self, *a, **k):
            raise AssertionError("must not run")
    a = sub.DynamicSkillAgent(confirm=lambda code: True, llm=None, sandbox=Boom())
    for bad in ("import subprocess", "eval('1')", "print(open('.env').read())"):
        with pytest.raises(sub.SkillError):
            a.run_code(bad)


def test_agent_runs_screened_code_in_the_chosen_backend(monkeypatch, tmp_path):
    import core.subagents as sub
    monkeypatch.setenv("KAKI_ENABLE_CODE_EXEC", "1")
    got = []

    class Fake:
        name = "fake"

        def run(self, code, timeout=None):
            got.append(code)
            return sandbox.SandboxResult(stdout="42\n", backend="fake")
    a = sub.DynamicSkillAgent(confirm=lambda code: True, llm=None, sandbox=Fake())
    assert "42" in a.run_code("print(6*7)") and got == ["print(6*7)"]
