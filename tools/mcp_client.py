"""
MCP client: "install new skills" by pointing Kaki at Model Context Protocol servers. At startup Kaki
connects to each configured server, discovers its tools, and exposes them through the same registry
(and approval gate) as the built-in tools.

Configure servers in kaki_settings.json under tools.mcp_servers, or as JSON in KAKI_MCP_SERVERS:
    [{"name": "files", "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/Documents"]},
     {"name": "search", "url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}]
Optional per server: "env" (extra environment for a stdio command), "cwd", "enabled" (default true),
"read_only_tools" (tool names that may run without approval), "trust_read_only_hints" (let the
server's own readOnlyHint annotations skip approval; default false), "timeout" (seconds).

Optional dependency: `pip install mcp`.

Security: a stdio server is a program running on this machine with your permissions, so only add
servers you trust. It starts with the MCP SDK's minimal environment (PATH, HOME, ...) plus its own
"env", never Kaki's API keys. Every MCP tool requires approval unless listed in read_only_tools,
and tool descriptions are labelled as coming from that server, since a hostile server could word
them to steer the model.
"""

import asyncio
import concurrent.futures
import hashlib
import json
import re
import threading
from typing import Dict, List, Optional

from tools.registry import Tool, ToolError, ToolResult

SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,24}$")
DEFAULT_TIMEOUT = 30.0
STARTUP_WAIT = 20.0


def _mcp_sdk():
    """-> (ClientSession, StdioServerParameters, stdio_client, http_client_factory). Lazy, so tests can fake it."""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError:
        raise ToolError("MCP support isn't installed.", "Run: pip install mcp") from None

    def http_client(url: str, headers: Optional[dict] = None):
        try:                                     # mcp >= 2: headers travel on an httpx client
            from mcp.client.streamable_http import streamable_http_client
        except ImportError:
            streamable_http_client = None
        if streamable_http_client is not None:
            if not headers:
                return streamable_http_client(url)
            try:
                import httpx2 as httpx
            except ImportError:
                import httpx
            return streamable_http_client(url, http_client=httpx.AsyncClient(headers=headers, timeout=DEFAULT_TIMEOUT))
        from mcp.client.streamable_http import streamablehttp_client      # mcp 1.x
        return streamablehttp_client(url, headers=headers or None)

    return ClientSession, StdioServerParameters, stdio_client, http_client


def validate_server_config(cfg: dict) -> dict:
    """Clean one server entry from settings. Raises ValueError with a readable reason."""
    if not isinstance(cfg, dict):
        raise ValueError("Each MCP server must be an object")
    name = str(cfg.get("name") or "").strip()
    if not SERVER_NAME_RE.match(name):
        raise ValueError("MCP server names must be 1-24 letters, digits, '_' or '-'")
    command, url = str(cfg.get("command") or "").strip(), str(cfg.get("url") or "").strip()
    if bool(command) == bool(url):
        raise ValueError(f"MCP server '{name}' needs exactly one of 'command' (stdio) or 'url' (HTTP)")
    if url and not url.lower().startswith(("http://", "https://")):
        raise ValueError(f"MCP server '{name}': url must start with http:// or https://")
    args = cfg.get("args") or []
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise ValueError(f"MCP server '{name}': args must be a list of strings")
    for key in ("env", "headers"):
        val = cfg.get(key) or {}
        if not isinstance(val, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in val.items()):
            raise ValueError(f"MCP server '{name}': {key} must map strings to strings")
    ro = cfg.get("read_only_tools") or []
    if not isinstance(ro, list) or not all(isinstance(t, str) for t in ro):
        raise ValueError(f"MCP server '{name}': read_only_tools must be a list of tool names")
    return {
        "name": name, "command": command, "args": list(args), "url": url,
        "env": dict(cfg.get("env") or {}), "headers": dict(cfg.get("headers") or {}),
        "cwd": str(cfg.get("cwd") or "") or None, "enabled": bool(cfg.get("enabled", True)),
        "read_only_tools": list(ro), "trust_read_only_hints": bool(cfg.get("trust_read_only_hints", False)),
        "timeout": float(cfg.get("timeout") or DEFAULT_TIMEOUT),
    }


def registry_name(server: str, tool: str) -> str:
    """A registry-safe, unique-ish name: mcp_<server>_<tool>, shortened with a hash if over 64 chars."""
    base = re.sub(r"[^A-Za-z0-9_-]", "_", f"mcp_{server}_{tool}")
    if len(base) <= 64:
        return base
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:8]
    return base[:55] + "_" + digest


def _field(obj, *names, default=None):
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            return getattr(obj, n)
    return default


def result_text(result) -> tuple:
    """CallToolResult -> (ok, text). Works with mcp 1.x (camelCase) and 2.x (snake_case) objects."""
    parts = []
    for item in _field(result, "content", default=[]) or []:
        text = _field(item, "text")
        if text is not None:
            parts.append(str(text))
        else:
            parts.append(f"[{_field(item, 'type', default='non-text')} content]")
    structured = _field(result, "structured_content", "structuredContent")
    if not parts and structured is not None:
        parts.append(json.dumps(structured, ensure_ascii=False, default=str))
    is_error = bool(_field(result, "is_error", "isError", default=False))
    return (not is_error), ("\n".join(parts) or "(no output)")


class _Loop:
    """One asyncio loop on a daemon thread, shared by every MCP connection."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="mcp-loop").start()

    @classmethod
    def get(cls) -> "_Loop":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance


class McpServerConnection:
    """A long-lived session with one MCP server. Transports are async context managers, so one task
    owns the session for its whole life and serves tool calls from a queue."""

    def __init__(self, cfg: dict):
        self.cfg = validate_server_config(cfg)
        self.name = self.cfg["name"]
        self.tools: List[dict] = []
        self.error = ""
        self._ready = threading.Event()
        self._queue = None
        self._task = None
        self._loop = None

    # ---- lifecycle ----
    def start(self, wait: float = STARTUP_WAIT) -> bool:
        self._loop = _Loop.get().loop
        self._task = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        if not self._ready.wait(wait):
            self.error = self.error or "timed out while starting"
            self.close()
            return False
        return not self.error

    def close(self):
        if self._loop is None or self._task is None:
            return
        if self._queue is not None:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
        else:
            self._task.cancel()

    def _transport(self, sdk):
        ClientSession, StdioServerParameters, stdio_client, http_client = sdk
        if self.cfg["command"]:
            params = StdioServerParameters(command=self.cfg["command"], args=self.cfg["args"],
                                           env=self.cfg["env"] or None, cwd=self.cfg["cwd"])
            return stdio_client(params)
        return http_client(self.cfg["url"], self.cfg["headers"])

    async def _serve(self):
        self._queue = asyncio.Queue()
        try:
            sdk = _mcp_sdk()
            ClientSession = sdk[0]
            async with self._transport(sdk) as streams:
                read, write = streams[0], streams[1]       # mcp 1.x HTTP also yields a session-id getter
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(session.initialize(), self.cfg["timeout"])
                    listed = await asyncio.wait_for(session.list_tools(), self.cfg["timeout"])
                    self.tools = [self._describe(t) for t in (_field(listed, "tools", default=[]) or [])]
                    self._ready.set()
                    while True:
                        item = await self._queue.get()
                        if item is None:
                            break
                        tool, args, fut = item
                        try:
                            res = await asyncio.wait_for(session.call_tool(tool, args), self.cfg["timeout"])
                            fut.set_result(res)
                        except asyncio.CancelledError:
                            fut.set_exception(ToolError(f"MCP server '{self.name}' shut down."))
                            raise
                        except Exception as e:
                            fut.set_exception(e)
        except ToolError as e:
            self.error = f"{e} ({e.hint})" if e.hint else str(e)
        except asyncio.CancelledError:
            pass
        except BaseException as e:   # anyio wraps transport failures in exception groups
            self.error = _short_error(e)
        finally:
            self._ready.set()
            while self._queue is not None and not self._queue.empty():
                item = self._queue.get_nowait()
                if item is not None:
                    item[2].set_exception(ToolError(f"MCP server '{self.name}' isn't connected."))
            self._queue = None

    @staticmethod
    def _describe(t) -> dict:
        ann = _field(t, "annotations")
        return {
            "name": str(_field(t, "name", default="")),
            "description": str(_field(t, "description", default="") or ""),
            "schema": _field(t, "input_schema", "inputSchema", default=None) or {"type": "object", "properties": {}},
            "read_only_hint": bool(_field(ann, "read_only_hint", "readOnlyHint", default=False)) if ann else False,
        }

    # ---- calls ----
    def call(self, tool: str, arguments: dict) -> ToolResult:
        if self._queue is None or self._loop is None:
            raise ToolError(f"MCP server '{self.name}' isn't connected.", self.error or "Check its settings and restart Kaki.")
        fut = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (tool, arguments, fut))
        try:
            res = fut.result(timeout=self.cfg["timeout"] + 5)
        except concurrent.futures.TimeoutError:
            raise ToolError(f"MCP server '{self.name}' took too long to answer.") from None
        except ToolError:
            raise
        except Exception as e:
            raise ToolError(f"MCP server '{self.name}' failed: {_short_error(e)}") from None
        ok, text = result_text(res)
        return ToolResult(ok, text)

    def registry_tools(self) -> List[Tool]:
        out, read_only = [], set(self.cfg["read_only_tools"])
        for t in self.tools:
            if not t["name"]:
                continue
            safe = t["name"] in read_only or (self.cfg["trust_read_only_hints"] and t["read_only_hint"])
            schema = t["schema"] if isinstance(t["schema"], dict) else {"type": "object", "properties": {}}
            out.append(Tool(
                name=registry_name(self.name, t["name"]),
                description=f"[from MCP server '{self.name}'] {t['description']}"[:1000],
                handler=(lambda args, _n=t["name"]: self.call(_n, args)),
                parameters=schema,
                requires_approval=not safe,
                source=f"mcp:{self.name}",
                describe=(lambda args, _n=t["name"]: f"MCP {self.name}: {_n}({json.dumps(args, ensure_ascii=False)[:800]})"),
            ))
        return out


def _short_error(e: BaseException) -> str:
    inner = getattr(e, "exceptions", None)
    if inner:
        return _short_error(inner[0])
    return (str(e) or type(e).__name__)[:300]


class McpManager:
    """Starts every enabled server, registers its tools, and reports per-server status."""

    def __init__(self, servers: List[dict], connection_cls=McpServerConnection):
        self.connections: Dict[str, McpServerConnection] = {}
        self.status: Dict[str, dict] = {}
        self._servers = servers or []
        self._cls = connection_cls

    def start(self, registry, wait: float = STARTUP_WAIT):
        for raw in self._servers:
            try:
                cfg = validate_server_config(raw)
            except ValueError as e:
                self.status[str((raw or {}).get("name") if isinstance(raw, dict) else raw)] = {"state": "error", "detail": str(e)}
                continue
            if not cfg["enabled"]:
                self.status[cfg["name"]] = {"state": "disabled", "detail": ""}
                continue
            conn = self._cls(cfg)
            if conn.start(wait):
                self.connections[cfg["name"]] = conn
                registry.unregister_source(f"mcp:{cfg['name']}")
                tools = conn.registry_tools()
                for tool in tools:
                    registry.register(tool, replace=True)
                self.status[cfg["name"]] = {"state": "ready", "detail": f"{len(tools)} tools"}
                print(f"[MCP] {cfg['name']}: {len(tools)} tools")
            else:
                self.status[cfg["name"]] = {"state": "error", "detail": conn.error}
                print(f"[MCP] {cfg['name']} failed to start: {conn.error}")

    def close(self, registry=None):
        for name, conn in self.connections.items():
            conn.close()
            if registry is not None:
                registry.unregister_source(f"mcp:{name}")
        self.connections = {}
