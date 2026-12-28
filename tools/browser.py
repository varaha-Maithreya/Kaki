"""
Persistent headless Playwright browser for Kaki on this Linux laptop.

All Playwright sync API calls execute on one dedicated background thread via a request queue so
thread affinity never breaks across FastAPI / agent tool worker threads.
"""

import base64
import concurrent.futures
import os
import queue
import threading
import time
from typing import Any, Callable, List, Optional, Tuple

import requests

from core.telemetry import telemetry

from tools.laptop import default_workspace_dir
from tools.registry import Tool, ToolError

_SNAPSHOT_JS = """
() => {
  // Remove previous temporary markers
  document.querySelectorAll('[data-kaki-id]').forEach(el => el.removeAttribute('data-kaki-id'));

  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
      return false;
    }
    const r = el.getBoundingClientRect();
    return r.width > 2 && r.height > 2;
  };

  const selectors = 'a, button, input, textarea, select, [role="button"], [role="link"], [role="textbox"], [role="combobox"], [role="option"], [role="radio"], [role="checkbox"], [role="tab"], [role="menuitem"], [aria-haspopup="listbox"]';
  const els = Array.from(document.querySelectorAll(selectors));
  const items = [];
  let nextId = 1;
  for (const el of els) {
    if (nextId > 60) break;
    if (!isVisible(el)) continue;
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    let kind = tag;
    if (tag === 'a' || role === 'link') kind = 'link';
    else if (tag === 'button' || role === 'button' || type === 'submit' || type === 'button') kind = 'btn';
    else if (tag === 'input' || tag === 'textarea' || role === 'textbox') kind = 'input';
    else if (tag === 'select') kind = 'select';
    else if (role === 'combobox' || el.getAttribute('aria-haspopup') === 'listbox') kind = 'dropdown';
    else if (role === 'option') kind = 'option';
    else if (role === 'radio') kind = 'radio';
    else if (role === 'checkbox') kind = 'checkbox';
    else if (role === 'tab') kind = 'tab';
    else if (role === 'menuitem') kind = 'menuitem';

    let labelledBy = '';
    const lbIds = (el.getAttribute('aria-labelledby') || '').trim().split(/\\s+/).filter(Boolean);
    if (lbIds.length) {
      labelledBy = lbIds.map(id => {
        const ref = document.getElementById(id);
        return ref ? (ref.innerText || ref.textContent || '') : '';
      }).join(' ').trim();
    }

    let label = (
      el.getAttribute('aria-label') ||
      labelledBy ||
      el.innerText ||
      el.getAttribute('value') ||
      el.getAttribute('title') ||
      el.getAttribute('name') ||
      ''
    ).replace(/\\s+/g, ' ').trim().slice(0, 70);
    const placeholder = (el.getAttribute('placeholder') || '').replace(/\\s+/g, ' ').trim().slice(0, 50);

    el.setAttribute('data-kaki-id', String(nextId));
    let line = `[${nextId}] ${kind}`;
    if (label) line += ` "${label}"`;
    if (placeholder && !label.includes(placeholder)) line += ` (placeholder="${placeholder}")`;
    items.push(line);
    nextId++;
  }

  const bodyText = (document.body ? (document.body.innerText || '') : '')
    .replace(/[ \\t]+/g, ' ')
    .replace(/\\n{3,}/g, '\\n\\n')
    .trim()
    .slice(0, 700);

  return {
    title: (document.title || '').slice(0, 120),
    url: location.href,
    text: bodyText,
    items,
  };
}
"""


def _format_snapshot(snap: dict) -> str:
    lines = [
        f"Title: {snap.get('title') or '(untitled)'}",
        f"URL: {snap.get('url') or ''}",
    ]
    text = (snap.get("text") or "").strip()
    if text:
        lines.append("\nPage text:\n" + text)
    items = snap.get("items") or []
    if items:
        lines.append("\nInteractive elements:\n" + "\n".join(items))
    else:
        lines.append("\nInteractive elements: (none visible)")
    return "\n".join(lines)


class LaptopBrowser:
    def __init__(self, workspace_dir: Optional[str] = None, engine: str = "auto"):
        self.workspace_dir = os.path.realpath(
            os.path.expanduser(workspace_dir or default_workspace_dir())
        )
        self.profile_dir = os.path.join(self.workspace_dir, "browser_profile")
        self.engine = (engine or os.environ.get("KAKI_BROWSER_ENGINE") or "auto").strip().lower()
        self._lock = threading.Lock()
        self._queue: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._frame_lock = threading.Lock()
        self._last_frame: Optional[bytes] = None
        self._last_meta: dict = {
            "open": False,
            "url": "",
            "title": "",
            "last_action": "",
            "updated_at": 0.0,
        }

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="KakiBrowserWorker",
                daemon=True,
            )
            self._thread.start()

    def _run(self, fn: Callable[[dict], Any], timeout: float = 45.0) -> Any:
        self._ensure_thread()
        fut: "concurrent.futures.Future[Any]" = concurrent.futures.Future()
        self._queue.put((fn, fut))
        return fut.result(timeout=timeout)

    def _worker_loop(self) -> None:
        state = {"pw": None, "ctx": None, "page": None, "engine": None}
        while True:
            item = self._queue.get()
            if item is None:
                self._close_state(state)
                break
            fn, fut = item
            try:
                res = fn(state)
                if not fut.done():
                    fut.set_result(res)
            except Exception as exc:
                if not fut.done():
                    fut.set_exception(exc)

    def _close_state(self, state: dict) -> None:
        ctx = state.get("ctx")
        pw = state.get("pw")
        state["page"] = None
        state["ctx"] = None
        state["pw"] = None
        state["engine"] = None
        if ctx is not None:
            try:
                ctx.close()
            except Exception:
                pass
        if pw is not None:
            try:
                pw.stop()
            except Exception:
                pass
        with self._frame_lock:
            self._last_frame = None
            self._last_meta = {
                "open": False,
                "url": "",
                "title": "",
                "last_action": "closed",
                "updated_at": time.time(),
            }
        telemetry.emit("browser_closed")

    def _capture_frame(self, page, action: str = "") -> None:
        try:
            jpg = page.screenshot(type="jpeg", quality=68)
            now = time.time()
            meta = {
                "open": True,
                "url": page.url or "",
                "title": (page.title() or "")[:120],
                "last_action": action or "",
                "updated_at": now,
            }
            with self._frame_lock:
                self._last_frame = jpg
                self._last_meta = meta
            telemetry.emit(
                "browser_frame",
                url=meta["url"],
                title=meta["title"],
                action=meta["last_action"],
                updated_at=now,
            )
        except Exception:
            pass

    def get_live_frame(self, refresh: bool = False) -> Tuple[Optional[bytes], dict]:
        with self._frame_lock:
            meta = dict(self._last_meta)
            frame = self._last_frame
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
        if refresh and alive and meta.get("open") and (time.time() - float(meta.get("updated_at") or 0.0)) > 1.2:
            def _op(state):
                page = state.get("page")
                if page is not None and not page.is_closed():
                    self._capture_frame(page, action="refresh")
            try:
                self._run(_op, timeout=3.0)
            except Exception:
                pass
            with self._frame_lock:
                meta = dict(self._last_meta)
                frame = self._last_frame
        return frame, meta

    def _safe_snapshot(self, page, action: str = "") -> str:
        try:
            snap = page.evaluate(_SNAPSHOT_JS)
        except Exception as exc:
            msg = str(exc).lower()
            if "execution context was destroyed" in msg or "navigation" in msg:
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                page.wait_for_timeout(400)
                snap = page.evaluate(_SNAPSHOT_JS)
            else:
                raise
        self._capture_frame(page, action=action)
        return _format_snapshot(snap)

    def _ensure_page(self, state: dict):
        page = state.get("page")
        if page is not None:
            try:
                if not page.is_closed():
                    return page
            except Exception:
                pass
        ctx = state.get("ctx")
        if ctx is not None:
            try:
                pages = ctx.pages
                page = pages[-1] if pages else ctx.new_page()
                state["page"] = page
                return page
            except Exception:
                self._close_state(state)

        os.makedirs(self.profile_dir, exist_ok=True)
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise ToolError(f"Playwright is not installed: {exc}")

        pw = sync_playwright().start()
        engines = (
            [self.engine]
            if self.engine in ("chromium", "firefox")
            else ["chromium", "firefox"]
        )
        last_err: Optional[Exception] = None
        for eng in engines:
            try:
                browser_type = getattr(pw, eng)
                kwargs = {
                    "headless": True,
                    "viewport": {"width": 1280, "height": 800},
                }
                if eng == "chromium":
                    kwargs["args"] = ["--no-sandbox", "--disable-dev-shm-usage"]
                ctx = browser_type.launch_persistent_context(self.profile_dir, **kwargs)
                pages = ctx.pages
                page = pages[0] if pages else ctx.new_page()
                state["pw"] = pw
                state["ctx"] = ctx
                state["page"] = page
                state["engine"] = eng
                return page
            except Exception as exc:
                last_err = exc
        try:
            pw.stop()
        except Exception:
            pass
        raise ToolError(f"Could not launch browser: {last_err}")

    def _snapshot(self, page) -> str:
        snap = page.evaluate(_SNAPSHOT_JS)
        return _format_snapshot(snap)

    def open_url(self, url: str, wait_ms: int = 1200) -> str:
        target = (url or "").strip()
        if not (target.startswith("http://") or target.startswith("https://")):
            raise ToolError("URL must start with http:// or https://")
        wait = max(0, min(int(wait_ms or 1200), 10000))

        def _op(state):
            page = self._ensure_page(state)
            page.goto(target, wait_until="domcontentloaded", timeout=30000)
            if wait > 0:
                page.wait_for_timeout(wait)
            return self._safe_snapshot(page, action=f"open {target[:60]}")

        return self._run(_op, timeout=50.0)

    def read(self) -> str:
        def _op(state):
            if state.get("page") is None:
                return "No page is open. Call browser_open first."
            return self._safe_snapshot(self._ensure_page(state), action="read")

        return self._run(_op, timeout=25.0)

    def click(
        self,
        element_id: int = 0,
        text: str = "",
        selector: str = "",
        x: int = 0,
        y: int = 0,
    ) -> str:
        eid = int(element_id or 0)
        txt = (text or "").strip()
        sel = (selector or "").strip()
        px = int(x or 0)
        py = int(y or 0)
        if not eid and not txt and not sel and not (px > 0 or py > 0):
            raise ToolError("Provide element_id, text, selector, or x/y coordinates to click.")

        def _click_with_retry(loc):
            try:
                loc.click(timeout=8000)
            except Exception:
                loc.click(timeout=5000, force=True)

        def _op(state):
            if state.get("page") is None:
                raise ToolError("No page is open. Call browser_open first.")
            page = self._ensure_page(state)
            if px > 0 or py > 0:
                page.mouse.click(float(px), float(py))
            elif eid > 0:
                _click_with_retry(page.locator(f'[data-kaki-id="{eid}"]').first)
            elif sel:
                _click_with_retry(page.locator(sel).first)
            else:
                try:
                    loc = page.get_by_text(txt, exact=False).locator("visible=true").first
                    _click_with_retry(loc)
                except Exception:
                    _click_with_retry(page.get_by_text(txt, exact=False).first)
            page.wait_for_timeout(800)
            return self._safe_snapshot(page, action="click")

        return self._run(_op, timeout=30.0)

    def ocr(self, question: str = "") -> str:
        def _op(state):
            if state.get("page") is None:
                return None
            page = self._ensure_page(state)
            png = page.screenshot(type="png")
            self._capture_frame(page, action="ocr")
            return {
                "png": png,
                "title": (page.title() or "")[:120],
                "url": page.url or "",
            }

        cap = self._run(_op, timeout=25.0)
        if cap is None:
            return "No page is open. Call browser_open first."

        api_key = ""
        try:
            from core.engine import engine
            api_key = engine.settings.llm_config("gemini").api_key or ""
        except Exception:
            pass
        if not api_key:
            api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise ToolError("OCR requires GEMINI_API_KEY to be configured.")

        b64 = base64.b64encode(cap["png"]).decode("ascii")
        prompt = (
            "Read all visible UI text, labels, form fields, dropdowns, dialogs, and error messages "
            "on this 1280x800 browser screenshot.\n"
            "For key interactive controls (buttons, inputs, dropdowns, options, checkboxes), give "
            "approximate center pixel coordinates (x, y) in the 1280x800 viewport so "
            "browser_click(x=..., y=...) can click them.\n"
            "SAFETY RULE: If the screenshot shows a CAPTCHA, distorted text puzzle, image-selection "
            "'verify you are human' challenge, anti-bot gate, or QR/phone verification screen, "
            "DO NOT transcribe or solve the CAPTCHA/puzzle; instead clearly report "
            "'VERIFICATION_GATE_DETECTED: <short description>'."
        )
        focus = (question or "").strip()
        if focus:
            prompt += f"\nFocus especially on: {focus}"

        try:
            resp = requests.post(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
                params={"key": api_key},
                json={
                    "contents": [
                        {
                            "parts": [
                                {"inlineData": {"mimeType": "image/png", "data": b64}},
                                {"text": prompt},
                            ]
                        }
                    ],
                    "generationConfig": {"maxOutputTokens": 900, "temperature": 0},
                },
                timeout=25,
            )
        except Exception as exc:
            raise ToolError(f"OCR request failed: {type(exc).__name__}")

        if resp.status_code != 200:
            raise ToolError(f"OCR upstream HTTP {resp.status_code}")

        try:
            data = resp.json()
            parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
            ocr_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        except Exception as exc:
            raise ToolError(f"OCR response parse failed: {type(exc).__name__}")

        title = cap.get("title") or "(untitled)"
        url = cap.get("url") or ""
        return f"OCR Snapshot ({title} | {url}):\n{ocr_text or '(no text detected)'}"

    def type_text(
        self,
        text: str,
        element_id: int = 0,
        selector: str = "",
        submit: bool = False,
    ) -> str:
        eid = int(element_id or 0)
        sel = (selector or "").strip()

        def _fill_or_select(loc):
            tag = ""
            try:
                tag = (loc.evaluate("el => el.tagName.toLowerCase()") or "").strip()
            except Exception:
                pass
            if tag == "select":
                val = text or ""
                try:
                    loc.select_option(label=val, timeout=10000)
                except Exception:
                    loc.select_option(value=val, timeout=10000)
                return
            loc.fill(text or "", timeout=10000)
            if submit:
                loc.press("Enter")

        def _op(state):
            if state.get("page") is None:
                raise ToolError("No page is open. Call browser_open first.")
            page = self._ensure_page(state)
            if eid > 0:
                _fill_or_select(page.locator(f'[data-kaki-id="{eid}"]').first)
            elif sel:
                _fill_or_select(page.locator(sel).first)
            else:
                page.keyboard.type(text or "")
                if submit:
                    page.keyboard.press("Enter")
            page.wait_for_timeout(600)
            return self._safe_snapshot(page, action="type")

        return self._run(_op, timeout=30.0)

    def scroll(self, direction: str = "down") -> str:
        dy = -600 if (direction or "down").strip().lower() == "up" else 600

        def _op(state):
            if state.get("page") is None:
                raise ToolError("No page is open. Call browser_open first.")
            page = self._ensure_page(state)
            page.evaluate(f"window.scrollBy(0, {dy})")
            page.wait_for_timeout(300)
            return self._safe_snapshot(page, action=f"scroll {direction}")

        return self._run(_op, timeout=20.0)

    def batch(self, actions: list) -> str:
        """Execute up to 12 ordered browser actions in ONE round, returning only the final snapshot."""
        if not isinstance(actions, list) or not actions:
            raise ToolError("actions must be a non-empty list.")
        steps = actions[:12]

        def _click_with_retry(loc):
            try:
                loc.click(timeout=8000)
            except Exception:
                loc.click(timeout=5000, force=True)

        def _fill_or_select(loc, val, submit=False):
            tag = ""
            try:
                tag = (loc.evaluate("el => el.tagName.toLowerCase()") or "").strip()
            except Exception:
                pass
            if tag == "select":
                try:
                    loc.select_option(label=val, timeout=10000)
                except Exception:
                    loc.select_option(value=val, timeout=10000)
                return
            loc.fill(val, timeout=10000)
            if submit:
                loc.press("Enter")

        def _op(state):
            if state.get("page") is None:
                raise ToolError("No page is open. Call browser_open first.")
            page = self._ensure_page(state)
            done = []
            for idx, step in enumerate(steps):
                if not isinstance(step, dict):
                    continue
                op = str(step.get("op") or "").strip().lower()
                eid = int(step.get("element_id") or 0)
                sel = str(step.get("selector") or "").strip()
                txt = str(step.get("text") or "")
                try:
                    if op == "type":
                        if eid > 0:
                            try:
                                page.evaluate(_SNAPSHOT_JS)
                            except Exception:
                                pass
                            _fill_or_select(
                                page.locator(f'[data-kaki-id="{eid}"]').first,
                                txt,
                                bool(step.get("submit", False)),
                            )
                        elif sel:
                            _fill_or_select(
                                page.locator(sel).first,
                                txt,
                                bool(step.get("submit", False)),
                            )
                        else:
                            page.keyboard.type(txt)
                            if step.get("submit"):
                                page.keyboard.press("Enter")
                        page.wait_for_timeout(250)
                        done.append(f"{idx+1}:type")
                    elif op == "click":
                        px = int(step.get("x") or 0)
                        py = int(step.get("y") or 0)
                        if px > 0 or py > 0:
                            page.mouse.click(float(px), float(py))
                        elif eid > 0:
                            try:
                                page.evaluate(_SNAPSHOT_JS)
                            except Exception:
                                pass
                            _click_with_retry(page.locator(f'[data-kaki-id="{eid}"]').first)
                        elif sel:
                            _click_with_retry(page.locator(sel).first)
                        elif txt.strip():
                            try:
                                _click_with_retry(page.get_by_text(txt.strip(), exact=False).locator("visible=true").first)
                            except Exception:
                                _click_with_retry(page.get_by_text(txt.strip(), exact=False).first)
                        else:
                            raise ToolError("click needs element_id, text, selector, or x/y.")
                        page.wait_for_timeout(500)
                        done.append(f"{idx+1}:click")
                    elif op == "scroll":
                        dy = -600 if txt.strip().lower() == "up" else 600
                        page.evaluate(f"window.scrollBy(0, {dy})")
                        page.wait_for_timeout(250)
                        done.append(f"{idx+1}:scroll")
                    elif op == "wait":
                        ms = max(0, min(int(step.get("ms") or 500), 3000))
                        page.wait_for_timeout(ms)
                        done.append(f"{idx+1}:wait")
                    else:
                        done.append(f"{idx+1}:skip({op})")
                except Exception as exc:
                    snap = self._safe_snapshot(page, action=f"batch err@{idx+1}")
                    return f"Batch stopped at step {idx+1} ({op}): {exc}\nDone: {', '.join(done)}\n\n{snap}"
            snap = self._safe_snapshot(page, action=f"batch ({len(done)} ops)")
            return f"Batch done: {', '.join(done)}\n\n{snap}"

        return self._run(_op, timeout=60.0)

    def back(self) -> str:
        def _op(state):
            if state.get("page") is None:
                raise ToolError("No page is open. Call browser_open first.")
            page = self._ensure_page(state)
            page.go_back(wait_until="domcontentloaded", timeout=15000)
            page.wait_for_timeout(500)
            return self._safe_snapshot(page, action="back")

        return self._run(_op, timeout=25.0)

    def human_click(self, x: float, y: float) -> dict:
        px = max(0.0, min(1280.0, float(x)))
        py = max(0.0, min(800.0, float(y)))

        def _op(state):
            if state.get("page") is None:
                raise ToolError("No page is open.")
            page = self._ensure_page(state)
            page.mouse.click(px, py)
            page.wait_for_timeout(350)
            self._capture_frame(page, action=f"human click ({int(px)},{int(py)})")
            with self._frame_lock:
                return dict(self._last_meta)

        return self._run(_op, timeout=15.0)

    def human_type(self, text: str = "", submit: bool = False, key: str = "") -> dict:
        allowed_keys = ("Enter", "Backspace", "Tab", "Escape", "ArrowDown", "ArrowUp", "Space")
        press_key = str(key or "").strip()

        def _op(state):
            if state.get("page") is None:
                raise ToolError("No page is open.")
            page = self._ensure_page(state)
            if text:
                page.keyboard.type(str(text))
            if press_key in allowed_keys:
                page.keyboard.press(press_key)
            elif submit:
                page.keyboard.press("Enter")
            page.wait_for_timeout(350)
            self._capture_frame(page, action="human input")
            with self._frame_lock:
                return dict(self._last_meta)

        return self._run(_op, timeout=15.0)

    def close(self) -> str:
        with self._lock:
            thread = self._thread
        if thread is None or not thread.is_alive():
            return "Browser already closed."

        def _op(state):
            self._close_state(state)
            return "Browser closed."

        try:
            return self._run(_op, timeout=15.0)
        except Exception:
            return "Browser closed."


laptop_browser = LaptopBrowser()


def make_tools(browser: Optional[LaptopBrowser] = None, workspace_dir: Optional[str] = None) -> List[Tool]:
    b = browser if browser is not None else (
        LaptopBrowser(workspace_dir=workspace_dir) if workspace_dir else laptop_browser
    )
    return [
        Tool(
            name="browser_open",
            description="Open http(s) URL in persistent headless browser; returns snapshot.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "wait_ms": {"type": "integer"},
                },
                "required": ["url"],
            },
            handler=lambda args: b.open_url(args["url"], args.get("wait_ms", 1200)),
            requires_approval=True,
        ),
        Tool(
            name="browser_read",
            description="Read current browser tab snapshot.",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: b.read(),
            requires_approval=False,
        ),
        Tool(
            name="browser_batch",
            description="Run up to 12 browser ops (type/click/scroll/wait) in one round; returns final snapshot.",
            parameters={
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "op": {"type": "string", "enum": ["type", "click", "scroll", "wait"]},
                                "element_id": {"type": "integer"},
                                "selector": {"type": "string"},
                                "text": {"type": "string"},
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                                "submit": {"type": "boolean"},
                                "ms": {"type": "integer"},
                            },
                            "required": ["op"],
                        },
                    },
                },
                "required": ["actions"],
            },
            handler=lambda args: b.batch(args.get("actions") or []),
            requires_approval=True,
        ),
        Tool(
            name="browser_ocr",
            description="OCR current 1280x800 screenshot; returns visible text and (x,y) coords.",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                },
            },
            handler=lambda args: b.ocr(args.get("question", "")),
            requires_approval=False,
        ),
        Tool(
            name="browser_click",
            description="Click element by element_id, text, selector, or (x,y).",
            parameters={
                "type": "object",
                "properties": {
                    "element_id": {"type": "integer"},
                    "text": {"type": "string"},
                    "selector": {"type": "string"},
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                },
            },
            handler=lambda args: b.click(
                args.get("element_id", 0),
                args.get("text", ""),
                args.get("selector", ""),
                args.get("x", 0),
                args.get("y", 0),
            ),
            requires_approval=True,
        ),
        Tool(
            name="browser_type",
            description="Fill/select input by element_id or selector, or type into focus.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "element_id": {"type": "integer"},
                    "selector": {"type": "string"},
                    "submit": {"type": "boolean"},
                },
                "required": ["text"],
            },
            handler=lambda args: b.type_text(
                args["text"],
                args.get("element_id", 0),
                args.get("selector", ""),
                bool(args.get("submit", False)),
            ),
            requires_approval=True,
        ),
        Tool(
            name="browser_scroll",
            description="Scroll page 'down' or 'up'.",
            parameters={
                "type": "object",
                "properties": {
                    "direction": {"type": "string"},
                },
            },
            handler=lambda args: b.scroll(args.get("direction", "down")),
            requires_approval=False,
        ),
        Tool(
            name="browser_back",
            description="Go back one page in browser.",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: b.back(),
            requires_approval=False,
        ),
        Tool(
            name="browser_close",
            description="Close browser (profile persists).",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: b.close(),
            requires_approval=False,
        ),
    ]
