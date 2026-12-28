"""
Linux laptop tools scoped to the agent workspace (~/AgentWorkspace by default):
  - laptop_shell: run bash commands inside the workspace with stripped Kaki/API secrets
  - laptop_read_file / laptop_write_file: read and write persistent workspace files
  - workspace_secret_set / workspace_secret_get / workspace_secret_list: 0o600 integration secrets

Kaki's constitution (core/constitution.py) remains fully enforced: ToolRegistry and defense-in-depth
checks here block any access to Kaki's own source directory, .env, kaki_settings.json, or server.
"""

import json
import os
import signal
import subprocess
import threading
import time
import uuid
from collections import OrderedDict
from typing import Dict, List, Optional

from core import constitution
from core.telemetry import telemetry
from tools.registry import Tool, ToolError

MAX_OUT_CHARS = 3500
MAX_PROC_ENTRIES = 60
MAX_PROC_BUF_CHARS = 24000
MAX_TAIL_CHARS = 6000


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_file_tail(path: str, max_chars: int = MAX_TAIL_CHARS) -> str:
    if not path or not os.path.isfile(path):
        return ""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > max_chars * 2:
                f.seek(-max_chars * 2, os.SEEK_END)
            raw = f.read().decode("utf-8", errors="replace")
        return raw[-max_chars:]
    except OSError:
        return ""


class ProcessRegistry:
    """Thread-safe registry of recent foreground & background laptop_shell runs."""

    def __init__(self, max_entries: int = MAX_PROC_ENTRIES):
        self._max = max_entries
        self._lock = threading.Lock()
        self._procs: "OrderedDict[str, dict]" = OrderedDict()

    def register(
        self,
        command: str,
        pid: int,
        background: bool = False,
        log_path: str = "",
        proc: Optional[subprocess.Popen] = None,
    ) -> str:
        proc_id = uuid.uuid4().hex[:8]
        now = time.time()
        entry = {
            "id": proc_id,
            "pid": int(pid or 0),
            "command": (command or "").strip()[:500],
            "background": bool(background),
            "status": "running",
            "started_at": now,
            "ended_at": None,
            "exit_code": None,
            "log_path": log_path or "",
            "output_chunks": [],
            "buf_len": 0,
            "killed_by_user": False,
            "_proc": proc,
        }
        with self._lock:
            self._procs[proc_id] = entry
            self._procs.move_to_end(proc_id)
            while len(self._procs) > self._max:
                self._procs.popitem(last=False)
        telemetry.emit(
            "terminal_start",
            id=proc_id,
            pid=entry["pid"],
            command=entry["command"],
            background=entry["background"],
            started_at=now,
        )
        return proc_id

    def append_output(self, proc_id: str, chunk: str) -> None:
        if not chunk:
            return
        with self._lock:
            entry = self._procs.get(proc_id)
            if entry is None:
                return
            entry["output_chunks"].append(chunk)
            entry["buf_len"] += len(chunk)
            while entry["buf_len"] > MAX_PROC_BUF_CHARS and len(entry["output_chunks"]) > 1:
                removed = entry["output_chunks"].pop(0)
                entry["buf_len"] -= len(removed)
        telemetry.emit("terminal_output", id=proc_id, chunk=chunk)

    def finish(self, proc_id: str, status: str, exit_code: Optional[int] = None) -> None:
        now = time.time()
        with self._lock:
            entry = self._procs.get(proc_id)
            if entry is None:
                return
            if entry["status"] == "killed" and status != "killed":
                if entry["ended_at"] is None:
                    entry["ended_at"] = now
                entry["_proc"] = None
                return
            entry["status"] = status
            entry["exit_code"] = exit_code
            entry["ended_at"] = now
            entry["_proc"] = None
            pid = entry["pid"]
        telemetry.emit(
            "terminal_end",
            id=proc_id,
            pid=pid,
            status=status,
            exit_code=exit_code,
            ended_at=now,
        )

    def was_killed(self, proc_id: str) -> bool:
        with self._lock:
            entry = self._procs.get(proc_id)
            return bool(entry and entry.get("killed_by_user"))

    def list_all(self) -> List[dict]:
        with self._lock:
            items = list(self._procs.values())
        out: List[dict] = []
        for entry in reversed(items):
            if entry["status"] == "running" and entry["background"]:
                p = entry.get("_proc")
                if p is not None:
                    rc = p.poll()
                    if rc is not None:
                        self.finish(entry["id"], "done" if rc == 0 else "failed", rc)
                elif not _pid_alive(entry["pid"]):
                    self.finish(entry["id"], "done", None)
            if entry["background"] and entry.get("log_path"):
                tail = _read_file_tail(entry["log_path"], MAX_TAIL_CHARS)
            else:
                with self._lock:
                    tail = "".join(entry["output_chunks"])[-MAX_TAIL_CHARS:]
            out.append(
                {
                    "id": entry["id"],
                    "pid": entry["pid"],
                    "command": entry["command"],
                    "background": entry["background"],
                    "status": entry["status"],
                    "started_at": entry["started_at"],
                    "ended_at": entry["ended_at"],
                    "exit_code": entry["exit_code"],
                    "log_name": os.path.basename(entry["log_path"]) if entry.get("log_path") else "",
                    "tail": tail,
                }
            )
        return out

    def kill(self, proc_id: str) -> dict:
        with self._lock:
            entry = self._procs.get(proc_id)
            if entry is None:
                return {"ok": False, "error": "Process not found"}
            if entry["status"] != "running":
                return {
                    "ok": True,
                    "id": proc_id,
                    "pid": entry["pid"],
                    "status": entry["status"],
                    "already_stopped": True,
                }
            pid = int(entry["pid"] or 0)
            entry["killed_by_user"] = True

        if pid > 0:
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGTERM)
            except Exception:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            deadline = time.monotonic() + 0.4
            while time.monotonic() < deadline and _pid_alive(pid):
                time.sleep(0.05)
            if _pid_alive(pid):
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except Exception:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass

        now = time.time()
        with self._lock:
            entry = self._procs.get(proc_id)
            if entry is not None:
                entry["status"] = "killed"
                entry["ended_at"] = now
                entry["_proc"] = None
        telemetry.emit("terminal_killed", id=proc_id, pid=pid, ended_at=now)
        return {"ok": True, "id": proc_id, "pid": pid, "status": "killed"}


laptop_processes = ProcessRegistry()
_STRIPPED_EXACT = {
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "MISTRAL_API_KEY",
    "HF_TOKEN",
    "GOOGLE_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
}


def default_workspace_dir() -> str:
    return os.path.realpath(
        os.path.expanduser(
            os.environ.get("KAKI_WORKSPACE") or os.path.join("~", "AgentWorkspace")
        )
    )


def _clean_shell_env() -> Dict[str, str]:
    env: Dict[str, str] = {}
    for k, v in os.environ.items():
        if k.startswith("KAKI_") or k in _STRIPPED_EXACT:
            continue
        env[k] = v
    return env


class LaptopWorkspace:
    def __init__(self, workspace_dir: Optional[str] = None):
        self.workspace_dir = os.path.realpath(
            os.path.expanduser(workspace_dir or default_workspace_dir())
        )
        os.makedirs(self.workspace_dir, exist_ok=True)
        self._secrets_path = os.path.join(self.workspace_dir, "secrets.json")

    def _safe_path(self, rel_path: str) -> str:
        raw = (rel_path or "").strip()
        if not raw:
            raise ToolError("Path cannot be empty.")
        expanded = os.path.expanduser(raw)
        if os.path.isabs(expanded):
            candidate = os.path.realpath(expanded)
        else:
            candidate = os.path.realpath(os.path.join(self.workspace_dir, expanded))
        try:
            common = os.path.commonpath([candidate, self.workspace_dir])
        except ValueError:
            raise ToolError("Path escapes the workspace.")
        if common != self.workspace_dir:
            raise ToolError("Path escapes ~/AgentWorkspace.")
        reason = constitution.self_access_reason(candidate)
        if reason:
            raise ToolError(f"Refused by constitution: {reason}.")
        return candidate

    def _read_secrets(self) -> Dict[str, str]:
        if not os.path.isfile(self._secrets_path):
            return {}
        try:
            with open(self._secrets_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _write_secrets(self, data: Dict[str, str]) -> None:
        os.makedirs(self.workspace_dir, exist_ok=True)
        tmp = self._secrets_path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        os.chmod(tmp, 0o600)
        os.replace(tmp, self._secrets_path)
        os.chmod(self._secrets_path, 0o600)

    def shell(self, command: str, timeout: int = 45, background: bool = False) -> str:
        cmd = (command or "").strip()
        if not cmd:
            raise ToolError("Command cannot be empty.")
        reason = constitution.self_access_reason(cmd)
        if reason:
            raise ToolError(
                f"Refused by Kaki's constitution (no self-preservation): {reason}."
            )
        secs = max(5, min(int(timeout or 45), 120))
        os.makedirs(self.workspace_dir, exist_ok=True)
        if background:
            log_name = f"bg_{int(time.time())}_{uuid.uuid4().hex[:6]}.log"
            log_path = os.path.join(self.workspace_dir, log_name)
            try:
                log_fh = open(log_path, "w", encoding="utf-8")
                try:
                    proc = subprocess.Popen(
                        ["bash", "-lc", cmd],
                        cwd=self.workspace_dir,
                        env=_clean_shell_env(),
                        stdin=subprocess.DEVNULL,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                finally:
                    log_fh.close()
            except OSError as e:
                raise ToolError(f"Failed to launch background command: {e}")
            laptop_processes.register(
                command=cmd,
                pid=proc.pid,
                background=True,
                log_path=log_path,
                proc=proc,
            )
            return f"Started in background (PID {proc.pid}). Log: {log_name}"

        try:
            proc = subprocess.Popen(
                ["bash", "-lc", cmd],
                cwd=self.workspace_dir,
                env=_clean_shell_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except OSError as e:
            raise ToolError(f"Failed to run command: {e}")

        proc_id = laptop_processes.register(
            command=cmd,
            pid=proc.pid,
            background=False,
            proc=proc,
        )
        captured: List[str] = []

        def _reader():
            try:
                if proc.stdout is not None:
                    for line in iter(proc.stdout.readline, ""):
                        if not line:
                            break
                        captured.append(line)
                        laptop_processes.append_output(proc_id, line)
            except Exception:
                pass
            finally:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()
        timed_out = False
        try:
            rc = proc.wait(timeout=secs)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
            rc = proc.returncode
        reader.join(timeout=1.5)

        if laptop_processes.was_killed(proc_id):
            laptop_processes.finish(proc_id, "killed", rc)
            return "Command was killed by user."
        if timed_out:
            laptop_processes.finish(proc_id, "timeout", rc)
            return f"Command timed out after {secs}s."

        status = "done" if rc == 0 else "failed"
        laptop_processes.finish(proc_id, status, rc)

        parts = [f"Exit code: {rc} (PID {proc.pid})"]
        out = "".join(captured).strip()
        if out:
            parts.append(f"Stdout:\n{out}")
        text = "\n\n".join(parts)
        if len(text) > MAX_OUT_CHARS:
            text = text[:MAX_OUT_CHARS] + "\n...(truncated)"
        return text

    def read_file(self, path: str, max_chars: int = MAX_OUT_CHARS) -> str:
        target = self._safe_path(path)
        if not os.path.isfile(target):
            raise ToolError(f"File not found: {path}")
        limit = max(100, min(int(max_chars or MAX_OUT_CHARS), 10000))
        try:
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                data = f.read(limit + 1)
        except OSError as e:
            raise ToolError(f"Could not read file: {e}")
        if len(data) > limit:
            return data[:limit] + "\n...(truncated)"
        return data

    def write_file(self, path: str, content: str, append: bool = False) -> str:
        target = self._safe_path(path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        mode = "a" if append else "w"
        try:
            with open(target, mode, encoding="utf-8") as f:
                f.write(content or "")
        except OSError as e:
            raise ToolError(f"Could not write file: {e}")
        rel = os.path.relpath(target, self.workspace_dir)
        verb = "Appended to" if append else "Wrote"
        return f"{verb} {rel} ({len(content or '')} chars)."

    def secret_set(self, key: str, value: str) -> str:
        k = (key or "").strip()
        if not k:
            raise ToolError("Secret key cannot be empty.")
        data = self._read_secrets()
        data[k] = value if value is not None else ""
        self._write_secrets(data)
        return f"Saved workspace secret '{k}'."

    def secret_get(self, key: str) -> str:
        k = (key or "").strip()
        if not k:
            raise ToolError("Secret key cannot be empty.")
        data = self._read_secrets()
        if k not in data:
            return "Not found"
        return data[k]

    def secret_list(self) -> str:
        keys = sorted(self._read_secrets().keys())
        if not keys:
            return "No workspace secrets stored yet."
        return "Stored secret keys:\n" + "\n".join(f"- {k}" for k in keys)


def _format_processes_list() -> str:
    procs = laptop_processes.list_all()[:12]
    if not procs:
        return "No recent laptop shell commands in this server session."
    lines = []
    for p in procs:
        mode = "bg" if p.get("background") else "fg"
        ec = p.get("exit_code")
        ec_s = "?" if ec is None else str(ec)
        lines.append(
            f"PID {p.get('pid')} | {p.get('status')} | {mode} | exit={ec_s} | {p.get('command')}"
        )
    return "\n".join(lines)


def make_tools(workspace_dir: Optional[str] = None) -> List[Tool]:
    ws = LaptopWorkspace(workspace_dir)
    return [
        Tool(
            name="laptop_shell",
            description=(
                "Run a bash command inside ~/AgentWorkspace on this Linux laptop (e.g., podman, curl, "
                "python3, venvs, local services, network inspection). Set background=true for long pulls or "
                "installs so it returns immediately with PID and log file. Kaki's own source, .env, "
                "kaki_settings.json, and server are blocked by the constitution."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run."},
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (5-120, default 45).",
                    },
                    "background": {
                        "type": "boolean",
                        "description": "Run detached in background and return immediately with PID and log file (use for podman pulls/long installs).",
                    },
                },
                "required": ["command"],
            },
            handler=lambda args: ws.shell(
                args["command"],
                args.get("timeout", 45),
                bool(args.get("background", False)),
            ),
            requires_approval=True,
        ),
        Tool(
            name="laptop_processes_list",
            description=(
                "List recent and currently running laptop_shell commands with their exact PIDs, "
                "status (running/done/failed/killed), mode (fg/bg), and exit codes. Use this when "
                "asked about a PID or process shown on the dashboard."
            ),
            parameters={"type": "object", "properties": {}},
            handler=lambda args: _format_processes_list(),
            requires_approval=False,
        ),
        Tool(
            name="laptop_read_file",
            description="Read a UTF-8 text file inside ~/AgentWorkspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside ~/AgentWorkspace."},
                    "max_chars": {"type": "integer", "description": "Max characters to read (default 3500)."},
                },
                "required": ["path"],
            },
            handler=lambda args: ws.read_file(args["path"], args.get("max_chars", MAX_OUT_CHARS)),
            requires_approval=False,
        ),
        Tool(
            name="laptop_write_file",
            description="Create, overwrite, or append to a file inside ~/AgentWorkspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside ~/AgentWorkspace."},
                    "content": {"type": "string", "description": "Text content to write."},
                    "append": {"type": "boolean", "description": "Append instead of overwriting."},
                },
                "required": ["path", "content"],
            },
            handler=lambda args: ws.write_file(
                args["path"], args["content"], bool(args.get("append", False))
            ),
            requires_approval=True,
        ),
        Tool(
            name="workspace_secret_set",
            description=(
                "Save an API key, token, or endpoint secret in ~/AgentWorkspace/secrets.json (0600 perms) "
                "for your own skills and integrations."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Secret key name (e.g. HA_URL, HA_TOKEN)."},
                    "value": {"type": "string", "description": "Secret value to store."},
                },
                "required": ["key", "value"],
            },
            handler=lambda args: ws.secret_set(args["key"], args["value"]),
            requires_approval=True,
        ),
        Tool(
            name="workspace_secret_get",
            description="Retrieve a stored integration secret value from ~/AgentWorkspace/secrets.json.",
            parameters={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Secret key name to retrieve."},
                },
                "required": ["key"],
            },
            handler=lambda args: ws.secret_get(args["key"]),
            requires_approval=False,
        ),
        Tool(
            name="workspace_secret_list",
            description="List stored integration secret key names (never values) from ~/AgentWorkspace/secrets.json.",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: ws.secret_list(),
            requires_approval=False,
        ),
    ]
