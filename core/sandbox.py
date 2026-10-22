"""
Where generated code runs. DynamicSkillAgent (core/subagents.py, the run_python_task tool) hands an
approved, screened script to one of these backends:

  docker / podman  (preferred, used automatically when available)
        a throwaway container: no network unless KAKI_SANDBOX_NETWORK=1, read-only root filesystem,
        only a fresh scratch directory mounted (at /work), a small /tmp, all capabilities dropped,
        no-new-privileges, non-root user, CPU / memory / process / time limits.
  posix            (fallback on Linux and macOS without a container runtime; WEAKER)
        a separate temporary working directory, resource limits (CPU time, memory, file size, open
        files, no core dumps), a stripped environment (no keys or tokens), its own process group
        killed on timeout, `python -I` (ignores PYTHON* variables and user site-packages). It is
        best effort: the script still runs as you, so it can read files your user can read and use
        the network. The constitution's code scan refuses scripts that name Kaki's own files, but a
        determined script can get around a text scan.
  unsafe-local     (Windows without Docker, only with KAKI_UNSAFE_LOCAL_EXEC=1)
        a temporary directory, stripped environment and a timeout, nothing more. A warning is
        printed on every run.
  refuse           (Windows without Docker and without that setting) runs nothing and explains why.

The AST screen, the constitution's code scan and human approval stay in front of every backend.
Files the script writes to ./output/ are copied to the person's workspace (KAKI_WORKSPACE, default
~/KakiWorkspace) afterwards; everything else in the scratch directory is deleted.

    backend = select_backend()                       # from KAKI_SANDBOX (auto|docker|podman|posix|off)
    result = backend.run("print(6 * 7)", timeout=15)  # SandboxResult(stdout="42\\n", ...)
"""

import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from typing import Dict, Optional

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = "output"
MAX_OUT, MAX_ERR = 4000, 2000
UNSAFE_WARNING = ("WARNING: running generated code directly on this Windows machine without a sandbox "
                  "(KAKI_UNSAFE_LOCAL_EXEC=1). It can do anything your user account can. Install Docker "
                  "Desktop for real isolation.")


@dataclass
class SandboxConfig:
    mode: str = "auto"                 # auto | docker | podman | posix | off
    image: str = "python:3.12-slim"
    network: bool = False
    memory_mb: int = 256
    cpus: float = 1.0
    timeout: float = 15.0
    unsafe_local: bool = False
    workspace: str = ""
    helpers: tuple = ()                # files copied into the scratch dir (e.g. integrations/email_sender.py)

    @classmethod
    def from_env(cls) -> "SandboxConfig":
        from core.config import get_env

        def num(name, default, cast=float):
            try:
                return cast(get_env(name) or default)
            except ValueError:
                return cast(default)
        return cls(mode=(get_env("KAKI_SANDBOX") or "auto").strip().lower(),
                   image=get_env("KAKI_SANDBOX_IMAGE") or "python:3.12-slim",
                   network=(get_env("KAKI_SANDBOX_NETWORK") or "0").strip() == "1",
                   memory_mb=num("KAKI_SANDBOX_MEMORY_MB", 256, int),
                   cpus=num("KAKI_SANDBOX_CPUS", 1.0),
                   timeout=num("KAKI_SANDBOX_TIMEOUT", 15.0),
                   unsafe_local=(get_env("KAKI_UNSAFE_LOCAL_EXEC") or "0").strip() == "1",
                   workspace=get_env("KAKI_WORKSPACE") or os.path.join(os.path.expanduser("~"), "KakiWorkspace"),
                   helpers=(os.path.join(_ROOT, "integrations", "email_sender.py"),))


@dataclass
class SandboxResult:
    stdout: str = ""
    stderr: str = ""
    returncode: Optional[int] = None
    timed_out: bool = False
    backend: str = ""
    refused: str = ""                  # set when the backend refused to run anything
    saved: tuple = ()                  # files copied to the workspace
    outputs: tuple = ()                # names of the files the script wrote to ./output (copied or not)

    def as_text(self) -> str:
        if self.refused:
            return self.refused
        if self.timed_out:
            return "Script execution timed out."
        out, err = self.stdout.strip()[:MAX_OUT], self.stderr.strip()[:MAX_ERR]
        text = ""
        if out:
            text += f"Output:\n{out}\n"
        if err:
            text += f"Error:\n{err}\n"
        if self.saved:
            text += "Saved to your workspace: " + ", ".join(self.saved) + "\n"
        return text or "Script executed successfully with no output."


def stripped_env(extra: Optional[Dict[str, str]] = None, home: str = "") -> Dict[str, str]:
    """Only what a Python process needs to start. No API keys, tokens or Kaki settings."""
    keep = ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL", "TZ")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    if home:
        env.update({"HOME": home, "USERPROFILE": home, "TMPDIR": home, "TEMP": home, "TMP": home})
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.update(extra or {})
    return env


class Backend:
    name = "base"

    def __init__(self, config: Optional[SandboxConfig] = None):
        self.cfg = config or SandboxConfig()

    def available(self) -> bool:
        return True

    # ---- shared scratch handling ----
    def _scratch(self, code: str) -> str:
        scratch = tempfile.mkdtemp(prefix="kaki-sandbox-")
        os.makedirs(os.path.join(scratch, OUTPUT_DIR), exist_ok=True)
        with open(os.path.join(scratch, "task.py"), "w", encoding="utf-8") as f:
            f.write(code)
        for helper in self.cfg.helpers:
            if os.path.isfile(helper):
                shutil.copy2(helper, os.path.join(scratch, os.path.basename(helper)))
        return scratch

    def _names(self, scratch: str) -> tuple:
        """Names of the files the script left in ./output (whether or not they are copied out)."""
        out_dir = os.path.join(scratch, OUTPUT_DIR)
        try:
            return tuple(f for f in sorted(os.listdir(out_dir))[:50] if os.path.isfile(os.path.join(out_dir, f)))
        except OSError:
            return ()

    def _collect(self, scratch: str, collect: bool = True) -> tuple:
        out_dir = os.path.join(scratch, OUTPUT_DIR)
        saved = []
        if not collect or not self.cfg.workspace or not os.path.isdir(out_dir):
            return ()
        files = [f for f in sorted(os.listdir(out_dir)) if os.path.isfile(os.path.join(out_dir, f))]
        if not files:
            return ()
        try:
            from core.constitution import self_access_reason
            if self_access_reason(self.cfg.workspace):
                print("[Sandbox] the workspace points into Kaki's own files; not copying outputs there")
                return ()
            os.makedirs(self.cfg.workspace, exist_ok=True)
            for name in files[:50]:
                src = os.path.join(out_dir, name)
                if os.path.islink(src) or os.path.getsize(src) > 50 * 1024 * 1024:
                    continue
                dest = os.path.join(self.cfg.workspace, name)
                if os.path.exists(dest):
                    stem, ext = os.path.splitext(name)
                    dest = os.path.join(self.cfg.workspace, f"{stem}-{uuid.uuid4().hex[:6]}{ext}")
                shutil.copyfile(src, dest)
                saved.append(dest)
        except OSError as e:
            print(f"[Sandbox] copying outputs failed: {e!r}")
        return tuple(saved)

    def run(self, code: str, timeout: Optional[float] = None, collect: bool = True) -> SandboxResult:
        """Run `code`. collect=False keeps ./output out of the person's workspace (a self-test run)."""
        raise NotImplementedError


class RefusingBackend(Backend):
    name = "refuse"

    def __init__(self, reason: str, config: Optional[SandboxConfig] = None):
        super().__init__(config)
        self.reason = reason

    def run(self, code: str, timeout: Optional[float] = None, collect: bool = True) -> SandboxResult:
        return SandboxResult(backend=self.name, refused=self.reason)


class ContainerBackend(Backend):
    """Docker or Podman. `runtime` is the executable name."""

    def __init__(self, runtime: str = "docker", config: Optional[SandboxConfig] = None):
        super().__init__(config)
        self.runtime = runtime
        self.name = runtime
        self._ok: Optional[bool] = None

    def available(self) -> bool:
        if self._ok is None:
            exe = shutil.which(self.runtime)
            if not exe:
                self._ok = False
            else:
                try:
                    probe = subprocess.run([exe, "info"], capture_output=True, text=True, timeout=10)
                    self._ok = probe.returncode == 0
                except (OSError, subprocess.SubprocessError):
                    self._ok = False
        return self._ok

    def command(self, scratch: str, name: str) -> list:
        c = self.cfg
        cmd = [self.runtime, "run", "--rm", "--name", name,
               "--network", "bridge" if c.network else "none",
               "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
               "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
               "--pids-limit", "64", "--memory", f"{int(c.memory_mb)}m", "--cpus", str(c.cpus),
               "--user", "65534:65534",
               "--mount", f"type=bind,source={scratch},target=/work", "-w", "/work",
               "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONIOENCODING=utf-8"]
        if c.network:
            for key in ("SMTP_SERVER", "SMTP_PORT", "SMTP_USER", "SMTP_PASS"):
                if os.environ.get(key):
                    cmd += ["-e", key]          # value comes from this process's env, not the command line
        return cmd + [c.image, "python", "-I", "/work/task.py"]

    def run(self, code: str, timeout: Optional[float] = None, collect: bool = True) -> SandboxResult:
        timeout = self.cfg.timeout if timeout is None else timeout
        scratch = self._scratch(code)
        try:
            os.chmod(scratch, 0o777)                     # the container's non-root user writes ./output
            os.chmod(os.path.join(scratch, OUTPUT_DIR), 0o777)
        except OSError:
            pass
        name = f"kaki-task-{uuid.uuid4().hex[:10]}"
        try:
            proc = subprocess.run(self.command(scratch, name), capture_output=True, text=True,
                                  timeout=timeout + 20)   # + container start-up
            return SandboxResult(proc.stdout, proc.stderr, proc.returncode, backend=self.name,
                                 saved=self._collect(scratch, collect), outputs=self._names(scratch))
        except subprocess.TimeoutExpired:
            subprocess.run([self.runtime, "kill", name], capture_output=True, timeout=15)
            return SandboxResult(timed_out=True, backend=self.name)
        except OSError as e:
            return SandboxResult(stderr=f"Failed to start the sandbox: {e}", backend=self.name)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


def _posix_limits(cpu_s: int, mem_mb: int):
    def apply():
        import resource
        os.setsid()                                      # own process group: killed as a whole
        limits = [(resource.RLIMIT_CPU, cpu_s), (resource.RLIMIT_FSIZE, 20 * 1024 * 1024),
                  (resource.RLIMIT_NOFILE, 64), (resource.RLIMIT_CORE, 0)]
        if sys.platform != "darwin":                     # macOS doesn't enforce RLIMIT_AS reliably
            limits.append((resource.RLIMIT_AS, mem_mb * 1024 * 1024))
        for res, value in limits:
            try:
                soft, hard = resource.getrlimit(res)
                value = value if hard == resource.RLIM_INFINITY else min(value, hard)
                resource.setrlimit(res, (value, value))
            except (ValueError, OSError):
                pass
    return apply


class PosixBackend(Backend):
    name = "posix"

    def available(self) -> bool:
        if os.name != "posix":
            return False
        try:
            import resource  # noqa: F401
            return True
        except ImportError:
            return False

    def run(self, code: str, timeout: Optional[float] = None, collect: bool = True) -> SandboxResult:
        import signal
        timeout = self.cfg.timeout if timeout is None else timeout
        scratch = self._scratch(code)
        extra = {k: os.environ[k] for k in ("SMTP_SERVER", "SMTP_PORT", "SMTP_USER", "SMTP_PASS") if k in os.environ}
        proc = None
        try:
            proc = subprocess.Popen([sys.executable, "-I", os.path.join(scratch, "task.py")], cwd=scratch,
                                    env=stripped_env(extra, home=scratch), stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True,
                                    preexec_fn=_posix_limits(int(timeout) + 1, self.cfg.memory_mb))
            out, err = proc.communicate(timeout=timeout)
            return SandboxResult(out, err, proc.returncode, backend=self.name, saved=self._collect(scratch, collect),
                                 outputs=self._names(scratch))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                proc.kill()
            proc.communicate()
            return SandboxResult(timed_out=True, backend=self.name)
        except OSError as e:
            return SandboxResult(stderr=f"Failed to execute script: {e}", backend=self.name)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


class UnsafeLocalBackend(Backend):
    """Windows without Docker, only when the person explicitly opted in. Not a sandbox."""
    name = "unsafe-local"

    def run(self, code: str, timeout: Optional[float] = None, collect: bool = True) -> SandboxResult:
        print(UNSAFE_WARNING)
        timeout = self.cfg.timeout if timeout is None else timeout
        scratch = self._scratch(code)
        extra = {k: os.environ[k] for k in ("SMTP_SERVER", "SMTP_PORT", "SMTP_USER", "SMTP_PASS") if k in os.environ}
        try:
            proc = subprocess.run([sys.executable, "-I", os.path.join(scratch, "task.py")], cwd=scratch,
                                  env=stripped_env(extra, home=scratch), capture_output=True, text=True,
                                  timeout=timeout)
            res = SandboxResult(proc.stdout, proc.stderr, proc.returncode, backend=self.name,
                                saved=self._collect(scratch, collect), outputs=self._names(scratch))
            res.stderr = (UNSAFE_WARNING + "\n" + res.stderr).strip()
            return res
        except subprocess.TimeoutExpired:
            return SandboxResult(timed_out=True, backend=self.name)
        except OSError as e:
            return SandboxResult(stderr=f"Failed to execute script: {e}", backend=self.name)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


WINDOWS_REFUSAL = ("I can't run code on this Windows computer safely: there's no sandbox. Install Docker "
                   "Desktop (Kaki will use it automatically), or, if you accept the risk, set "
                   "KAKI_UNSAFE_LOCAL_EXEC=1 to run scripts directly on this machine.")


def select_backend(config: Optional[SandboxConfig] = None, platform: Optional[str] = None) -> Backend:
    """The strongest backend available for KAKI_SANDBOX (auto: docker, then podman, then posix; on
    Windows without a container runtime: refuse unless unsafe local execution was switched on)."""
    cfg = config or SandboxConfig.from_env()
    is_windows = (platform or sys.platform).startswith("win")
    mode = cfg.mode
    if mode in ("off", "none", "disabled"):
        return RefusingBackend("Running code is switched off (KAKI_SANDBOX=off).", cfg)
    if mode in ("docker", "podman"):
        b = ContainerBackend(mode, cfg)
        return b if b.available() else RefusingBackend(
            f"KAKI_SANDBOX={mode}, but {mode} isn't available. Start it, or set KAKI_SANDBOX=auto.", cfg)
    if mode == "posix":
        b = PosixBackend(cfg)
        return b if (b.available() and not is_windows) else RefusingBackend(
            "KAKI_SANDBOX=posix only works on Linux and macOS.", cfg)
    for runtime in ("docker", "podman"):
        b = ContainerBackend(runtime, cfg)
        if b.available():
            return b
    if not is_windows:
        b = PosixBackend(cfg)
        if b.available():
            return b
    if cfg.unsafe_local:
        return UnsafeLocalBackend(cfg)
    return RefusingBackend(WINDOWS_REFUSAL if is_windows else "No sandbox is available on this system.", cfg)
