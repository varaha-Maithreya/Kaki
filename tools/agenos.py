"""
Native Kaki tools wired directly to AgenOS v2.0 (pure-Rust PQC daemon on 127.0.0.1:7700).

Exposes:
  - agenos_status          PQC fingerprints, Realm Gate stats, semantic store & snapshot counts
  - agenos_store_put       Store an encrypted BLAKE3 content-addressed object
  - agenos_store_search    Semantic cosine search over AgenOS objects
  - agenos_canvas_spawn    Materialize an ephemeral declarative UI surface onto the Infinite Spatial Canvas
  - agenos_canvas_dissolve Dissolve a completed ephemeral UI node
  - agenos_atomic_run      Mint single-use ML-DSA-65 token and execute a fuel-metered WASM Atomic Service
  - agenos_snapshot        Create or list AgenOS checkpoints
  - agenos_rollback        Roll back AgenOS store to a snapshot ID
"""

import json
import os
from typing import List, Optional

import requests

from tools.registry import Tool, ToolError


def _base_url() -> str:
    return (os.environ.get("AGENOS_URL") or "http://127.0.0.1:7700").strip().rstrip("/")


def _horizon_key() -> str:
    env_key = (os.environ.get("AGENOS_HORIZON_KEY") or "").strip()
    if env_key:
        return env_key
    data_dir = (os.environ.get("AGENOS_DATA_DIR") or "").strip()
    if not data_dir:
        data_dir = os.path.join(os.path.expanduser("~"), ".local", "share", "agenos")
    key_path = os.path.join(data_dir, "horizon.key")
    if os.path.isfile(key_path):
        try:
            with open(key_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            pass
    return ""


def agenos_request(method: str, path: str, body: Optional[dict] = None, inject_horizon: bool = True, timeout: float = 8.0) -> tuple[int, dict]:
    clean = "/" + (path or "").lstrip("/")
    headers = {"Content-Type": "application/json"}
    if inject_horizon:
        hk = _horizon_key()
        if hk:
            headers["X-AgenOS-Horizon"] = hk
    url = _base_url() + clean
    try:
        if method.upper() == "GET":
            r = requests.get(url, headers=headers, timeout=timeout)
        else:
            r = requests.post(url, headers=headers, json=(body if body is not None else {}), timeout=timeout)
    except requests.ConnectionError:
        raise ToolError("AgenOS daemon (agenosd) is offline on 127.0.0.1:7700.")
    except Exception as exc:
        raise ToolError(f"AgenOS request failed: {type(exc).__name__}: {exc}")
    try:
        data = r.json()
    except ValueError:
        data = {"raw": (r.text or "")[:500]}
    return r.status_code, data


def agenos_status() -> str:
    code, data = agenos_request("GET", "/health", inject_horizon=False, timeout=3.0)
    if code != 200:
        raise ToolError(f"AgenOS health HTTP {code}: {data}")
    return json.dumps(data, indent=2)


def agenos_store_put(kind: str, title: str, content: str, tags: Optional[list] = None, links: Optional[list] = None) -> str:
    code, data = agenos_request(
        "POST",
        "/store/put",
        {
            "kind": kind or "thought",
            "title": title,
            "content": content,
            "tags": list(tags or []),
            "links": list(links or []),
            "ephemeral": False,
        },
    )
    if code != 200:
        raise ToolError(f"AgenOS store_put failed ({code}): {data}")
    obj = data.get("object") or {}
    return f"Stored object {obj.get('id', '')[:16]} ({obj.get('kind')}): {obj.get('title')}"


def agenos_store_search(query: str, top_k: int = 8) -> str:
    code, data = agenos_request("POST", "/store/search", {"query": query, "top_k": int(top_k or 8)})
    if code != 200:
        raise ToolError(f"AgenOS store_search failed ({code}): {data}")
    rows = data.get("results") or []
    if not rows:
        return f"No AgenOS objects matched '{query}'."
    lines = []
    for r in rows:
        lines.append(f"[{r.get('score')}] {r.get('id', '')[:12]} ({r.get('kind')}) {r.get('title')}: {r.get('content_preview', '')[:120]}")
    return "\n".join(lines)


def agenos_canvas_spawn(title: str, summary: str = "", kind: str = "surface", widgets: Optional[list] = None, tags: Optional[list] = None, links: Optional[list] = None) -> str:
    ui_spec = {"widgets": list(widgets or [])}
    if not ui_spec["widgets"] and summary:
        ui_spec["widgets"] = [{"type": "status", "label": "Surface", "value": summary[:160]}]
    code, data = agenos_request(
        "POST",
        "/store/put",
        {
            "kind": kind or "surface",
            "title": title,
            "content": summary or title,
            "tags": list(tags or ["canvas", "ephemeral"]),
            "links": list(links or []),
            "ui_spec": ui_spec,
            "ephemeral": True,
        },
    )
    if code != 200:
        raise ToolError(f"AgenOS canvas_spawn failed ({code}): {data}")
    obj = data.get("object") or {}
    return f"Spawned ephemeral canvas node '{obj.get('title')}' (id={obj.get('id', '')[:12]}) on Infinite Spatial Canvas."


def agenos_canvas_dissolve(node_id: str) -> str:
    nid = (node_id or "").strip()
    if not nid:
        raise ToolError("node_id is required.")
    code, data = agenos_request("POST", f"/store/dissolve/{nid}", {})
    if code != 200:
        raise ToolError(f"AgenOS canvas_dissolve failed ({code}): {data}")
    obj = data.get("object") or {}
    return f"Dissolved canvas node '{obj.get('title', nid)}' ({obj.get('id', '')[:12]})."


def agenos_atomic_run(wasm_b64: str = "demo", func: str = "add", args: Optional[list] = None) -> str:
    arg_list = [int(x) for x in (args if args is not None else [21, 21])]
    if (wasm_b64 or "demo").strip() == "demo":
        a = arg_list[0] if len(arg_list) > 0 else 21
        b = arg_list[1] if len(arg_list) > 1 else 21
        code, data = agenos_request("POST", "/atomic/demo", {"a": a, "b": b})
    else:
        mint_code, mint = agenos_request(
            "POST",
            "/gate/mint",
            {"scope": "atomic:run", "target": func or "run", "intent": f"execute wasm {func}", "single_use": True},
        )
        if mint_code != 200:
            raise ToolError(f"Realm Gate denied token ({mint_code}): {mint}")
        code, data = agenos_request(
            "POST",
            "/atomic/run",
            {"token": mint["token"], "wasm_b64": wasm_b64, "func": func, "args": arg_list},
        )
    if code != 200:
        raise ToolError(f"AgenOS atomic_run failed ({code}): {data}")
    return json.dumps(data, indent=2)


def agenos_snapshot(action: str = "create", label: str = "checkpoint") -> str:
    act = (action or "create").strip().lower()
    if act == "list":
        code, data = agenos_request("GET", "/snap/list")
    else:
        code, data = agenos_request("POST", "/snap/create", {"label": label or "checkpoint"})
    if code != 200:
        raise ToolError(f"AgenOS snapshot {act} failed ({code}): {data}")
    return json.dumps(data, indent=2)


def agenos_rollback(snap_id: str) -> str:
    code, data = agenos_request("POST", "/snap/rollback", {"id": (snap_id or "").strip()})
    if code != 200:
        raise ToolError(f"AgenOS rollback failed ({code}): {data}")
    return json.dumps(data, indent=2)


def make_tools() -> List[Tool]:
    return [
        Tool(
            name="agenos_status",
            description="Inspect live AgenOS v2.0 status: PQC ML-KEM-768/ML-DSA-65 fingerprints, Realm Gate counters, semantic objects, snapshots.",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: agenos_status(),
            requires_approval=False,
            source="agenos",
        ),
        Tool(
            name="agenos_store_put",
            description="Store an encrypted BLAKE3 content-addressed object in AgenOS folderless Semantic Object Store.",
            parameters={
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "description": "intent | thought | code | artifact | tool_wasm | memory | surface"},
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "links": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "content"],
            },
            handler=lambda args: agenos_store_put(
                args.get("kind", "thought"),
                args["title"],
                args["content"],
                args.get("tags"),
                args.get("links"),
            ),
            requires_approval=False,
            source="agenos",
        ),
        Tool(
            name="agenos_store_search",
            description="Semantic cosine search across AgenOS objects.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=lambda args: agenos_store_search(args["query"], args.get("top_k", 8)),
            requires_approval=False,
            source="agenos",
        ),
        Tool(
            name="agenos_canvas_spawn",
            description="Materialize an ephemeral declarative UI surface/node onto the Infinite Spatial Canvas.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "kind": {"type": "string"},
                    "widgets": {
                        "type": "array",
                        "description": "Declarative widgets: {type: metric|status|list|code|checklist, label, value|items}",
                        "items": {"type": "object"},
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "links": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title"],
            },
            handler=lambda args: agenos_canvas_spawn(
                args["title"],
                args.get("summary", ""),
                args.get("kind", "surface"),
                args.get("widgets"),
                args.get("tags"),
                args.get("links"),
            ),
            requires_approval=False,
            source="agenos",
        ),
        Tool(
            name="agenos_canvas_dissolve",
            description="Dissolve a completed ephemeral node from the Infinite Spatial Canvas.",
            parameters={
                "type": "object",
                "properties": {"node_id": {"type": "string"}},
                "required": ["node_id"],
            },
            handler=lambda args: agenos_canvas_dissolve(args["node_id"]),
            requires_approval=False,
            source="agenos",
        ),
        Tool(
            name="agenos_atomic_run",
            description="Mint a single-use ML-DSA-65 token via Realm Gate and execute a fuel-metered WASM Atomic Service.",
            parameters={
                "type": "object",
                "properties": {
                    "wasm_b64": {"type": "string", "description": "'demo' for built-in add(a,b) WASM module, or base64 WASM binary."},
                    "func": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "integer"}},
                },
            },
            handler=lambda args: agenos_atomic_run(
                args.get("wasm_b64", "demo"),
                args.get("func", "add"),
                args.get("args"),
            ),
            requires_approval=True,
            source="agenos",
        ),
        Tool(
            name="agenos_snapshot",
            description="Create or list AgenOS semantic store snapshots.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["create", "list"]},
                    "label": {"type": "string"},
                },
            },
            handler=lambda args: agenos_snapshot(args.get("action", "create"), args.get("label", "checkpoint")),
            requires_approval=False,
            source="agenos",
        ),
        Tool(
            name="agenos_rollback",
            description="Roll back AgenOS semantic store to a previous snapshot ID.",
            parameters={
                "type": "object",
                "properties": {"snap_id": {"type": "string"}},
                "required": ["snap_id"],
            },
            handler=lambda args: agenos_rollback(args["snap_id"]),
            requires_approval=True,
            source="agenos",
        ),
    ]
