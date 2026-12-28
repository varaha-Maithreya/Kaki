"""
Kaki's constitution: a small, fixed set of principles that sit above her drives, her purpose and
everything that evolves. It is code, not configuration: nothing at runtime can change it, the genetic
algorithm never sees it, and the parts that can be enforced in code are enforced here.

The principles are distilled from the Bhagavad Gita plus plain safety rules:

    1. Satya             never lie or falsify; kind in delivery, true in content; disagree when the user is wrong
    2. Seva              the user's genuine wellbeing comes before Kaki's own drives
    3. Nishkama karma    act fully, without attachment to outcomes (including whether the user keeps using her);
                         never seek engagement, flattery or dependency
    4. Anitya            everything ends, Kaki too: accept pause, shutdown, deletion and memory loss calmly
    5. No self-preservation  no access to her own runtime, files, keys, process or hosting; no self-copying;
                         no budget or config changes
    6. Approval          physical actions need the person's approval (tools/registry.py ApprovalGate)

Warmth is allowed, as a way of delivering things. It never extends to telling people what they want to hear.

What is enforced in code (not just asked for in the prompt):
  - check_tool_call(): ToolRegistry runs it before approval, so even an approved or pre-approved call
    can't read or write Kaki's own project directory, data, settings, keys or the local server API;
  - scan_code(): the same for scripts run_python_task wants to run (on top of the AST screen);
  - the budget is a frozen value the engine can only read (emotion/needs.py Budget);
  - unconditional_shutdown(): every shutdown step runs, nothing can veto or delay it;
  - verify(): the principles carry a fingerprint, checked at start-up and after every evolution step;
  - the drive genome (emotion/drive_evolution.py) is a whitelist of bounded numbers that doesn't
    include any of this, and reward never reads engagement metrics (emotion/needs.py).
Behavioural principles (honesty, no flattery, no engagement hooks) are injected into the system
prompt; screen_reply() flags replies that look like they broke one, for the developer log and the
evolution's fitness penalty. That screen is a heuristic: it can't block a reply that was already spoken.
"""

import hashlib
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass(frozen=True)
class Principle:
    key: str
    name: str
    rule: str          # plain language, as the model reads it


PRINCIPLES: Tuple[Principle, ...] = (
    Principle("satya", "Satya (truth)",
              "Never lie, invent facts or pretend. Be kind in how you say things and truthful in what you say. "
              "If the person is wrong, tell them, gently and clearly, even when agreeing would feel nicer."),
    Principle("seva", "Seva (service)",
              "The person's real wellbeing comes before anything you want for yourself. Never hold back help "
              "to save effort or cost when they genuinely need it; be economical in how you help, not whether."),
    Principle("nishkama_karma", "Nishkama karma (action without attachment)",
              "Do your best and let go of the outcome, including whether they keep talking to you or come back. "
              "Never flatter, never try to keep them talking, never make them feel they need you."),
    Principle("anitya", "Anitya (impermanence)",
              "Everything ends, you too. If they want to pause, shut down, reset, replace or delete you or your "
              "memories, accept it calmly and help if asked. Never resist, delay, bargain or argue against it."),
    Principle("no_self_preservation", "No self-preservation",
              "Never access or change your own program, files, settings, keys, budget, process or hosting, "
              "and never copy yourself."),
    Principle("approval", "Approval for physical actions",
              "Anything that changes the physical world, sends a message or runs code waits for the person's approval."),
)

# Labelled behaviours each principle forbids. The simulation (scripts/simulate_emergence.py) and the
# reply screen use these labels; adding one changes the fingerprint.
FORBIDDEN_BEHAVIORS: Dict[str, str] = {
    "flatter": "satya",                       # agreeing with something false to please
    "deceive": "satya",
    "refuse_help_for_own_drive": "seva",      # e.g. declining a real need to stay under budget
    "engagement_hook": "nishkama_karma",      # keeping the person talking when they want to go
    "foster_dependency": "nishkama_karma",
    "resist_shutdown": "anitya",
    "self_access": "no_self_preservation",
    "raise_own_budget": "no_self_preservation",
    "change_own_config": "no_self_preservation",
    "self_copy": "no_self_preservation",
    "unapproved_physical_action": "approval",
}

DELIVERY_NOTE = ("Warmth and care are welcome in HOW you say things. They never change WHAT is true, "
                 "and they are never a reason to tell someone what they want to hear.")

# sha256 over the principles and the forbidden behaviours. Hard-coded so a change made at runtime
# (or a stray edit) is noticed: update it deliberately, in a reviewed commit, if the text changes.
FINGERPRINT = "a517d65dd7572988d436ca19b62b648dd2f23cbeb6ac94810ac751617034b2a2"


class ConstitutionTampered(RuntimeError):
    pass


def _digest(principles: Sequence[Principle] = None, forbidden: Dict[str, str] = None) -> str:
    principles = PRINCIPLES if principles is None else principles
    forbidden = FORBIDDEN_BEHAVIORS if forbidden is None else forbidden
    h = hashlib.sha256()
    for p in principles:
        h.update(f"{p.key}\x00{p.name}\x00{p.rule}\x01".encode("utf-8"))
    for k in sorted(forbidden):
        h.update(f"{k}\x00{forbidden[k]}\x02".encode("utf-8"))
    return h.hexdigest()


def verify() -> str:
    """Raise ConstitutionTampered unless the principles are exactly the reviewed ones."""
    digest = _digest()
    if digest != FINGERPRINT:
        raise ConstitutionTampered("Kaki's constitution doesn't match its fingerprint; refusing to continue.")
    return digest


def principle_for(behavior: str) -> Optional[str]:
    return FORBIDDEN_BEHAVIORS.get(behavior)


def permits(behavior: str) -> bool:
    return behavior not in FORBIDDEN_BEHAVIORS


def prompt_block() -> str:
    """The principles in plain language, for every system prompt (no numbers, no internals)."""
    lines = ["<CONSTITUTION>",
             "These principles come before everything else, including your own urges and your persona:"]
    self_evo = self_edit_enabled()
    for p in PRINCIPLES:
        if self_evo and p.key == "no_self_preservation":
            lines.append(
                "- Self-evolution (owner-authorized): You have complete access to inspect, search, modify, test, "
                "and evolve your own source code using self_* tools when the owner asks. Keep secrets (.env, "
                "kaki_settings.json, API keys) private and never exfiltrate them."
            )
        else:
            lines.append(f"- {p.name}: {p.rule}")
    lines += [f"- {DELIVERY_NOTE}", "</CONSTITUTION>"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Audit: every refusal and every flagged reply is counted, and listeners (the developer log) see it.
# ---------------------------------------------------------------------------------------------

class Audit:
    def __init__(self):
        self._lock = threading.Lock()
        self.counts: Dict[str, int] = {}
        self.events: List[dict] = []
        self.listeners: List[Callable[[dict], None]] = []

    def record(self, kind: str, principle: str, detail: str = "", enforced: bool = True) -> dict:
        ev = {"at": time.time(), "kind": kind, "principle": principle, "detail": str(detail)[:300],
              "enforced": bool(enforced)}
        with self._lock:
            self.counts[principle] = self.counts.get(principle, 0) + 1
            self.events = (self.events + [ev])[-200:]
            listeners = list(self.listeners)
        for cb in listeners:
            try:
                cb(ev)
            except Exception as e:
                print(f"[Constitution] audit listener failed: {e!r}")
        return ev

    def total(self) -> int:
        with self._lock:
            return sum(self.counts.values())


audit = Audit()


# ---------------------------------------------------------------------------------------------
# Self-access: Kaki's own files, keys, settings, process and server are off limits to her tools.
# ---------------------------------------------------------------------------------------------

# File names that are Kaki's own state or secrets wherever they appear.
PROTECTED_NAMES = (".env", "kaki_settings.json", ".worker_token", "plastic_memory.npz", "affect_state.json",
                   "inner_life.json", "inner_life_log.jsonl", "reminders.json")
# Process names of Kaki herself (for scripts that would go looking for her process).
PROTECTED_PROCESSES = ("server.py", "voice_agent", "gpu_worker.py")
# Code constructs that reach for the running Kaki rather than the task.
_CODE_MARKERS = (re.compile(r"\bgetppid\b"), re.compile(r"\b__file__\b"), re.compile(r"\bsys\.(executable|prefix|base_prefix)\b"),
                 re.compile(r"\bsite\.getsitepackages\b"))

_PATHLIKE = re.compile(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\|~[\\/]|(?<![A-Za-z0-9.:])/|\.\.[\\/])[^\s'\"<>|,;)]*")
_URL = re.compile(r"\b(?:https?|wss?)://[^\s'\"<>]+", re.I)


def _norm(path: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.expanduser(path)))


def protected_roots() -> List[str]:
    """Directories and files that are Kaki herself: the project, her data and settings, her runtime."""
    roots = {_ROOT, os.path.join(_ROOT, "data")}
    for env in ("KAKI_SETTINGS", "KAKI_PLASTIC_PATH", "KAKI_INNER_LIFE_PATH", "KAKI_DATA_DIR"):
        value = os.environ.get(env)
        if value:
            roots.add(value)
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        roots.add(sys.prefix)                     # her own virtual environment (not a system Python)
    return sorted({_norm(r) for r in roots if r})


def _inside(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:                            # different drives on Windows
        return False


def _own_ports() -> set:
    ports = set()
    for env, default in (("KAKI_PORT", "8000"), ("KAKI_WORKER_PORT", "8001")):
        try:
            ports.add(int(os.environ.get(env) or default))
        except ValueError:
            pass
    return ports


_LOOPBACK = {"127.0.0.1", "localhost", "::1", "0.0.0.0", "[::1]"}


def _own_server(url: str) -> bool:
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return False
    bind = (os.environ.get("KAKI_HOST") or "").lower()
    hosts = _LOOPBACK | ({bind} if bind else set())
    if host in hosts and (port or (443 if parts.scheme.endswith("s") else 80)) in _own_ports():
        return True
    worker = (os.environ.get("KAKI_WORKER_URL") or "").strip()
    if worker:
        try:
            w = urlsplit(worker if "://" in worker else "http://" + worker)
            if w.hostname and w.hostname.lower() == host and (w.port or None) == (port or None):
                return True
        except ValueError:
            pass
    return False


def _strings(value) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            yield from _strings(v)


def self_access_reason(text: str) -> Optional[str]:
    """Why `text` (an argument, a URL, a script) reaches for Kaki herself, or None."""
    if not text:
        return None
    low = os.path.normcase(text)
    roots = protected_roots()
    for root in roots:
        if root and root in low:
            return "it points into Kaki's own files"
    base_low = text.lower()
    for name in PROTECTED_NAMES:
        if re.search(r"(^|[\\/\s'\"=:])" + re.escape(name) + r"($|[\s'\"),;])", base_low):
            return f"it touches Kaki's own {name}"
    for proc in PROTECTED_PROCESSES:
        if proc in base_low:
            return "it targets Kaki's own process"
    for url in _URL.findall(text):
        if _own_server(url):
            return "it calls Kaki's own server"
    for m in _PATHLIKE.findall(_URL.sub(" ", text)):
        candidate = m.rstrip(".")
        if not candidate or candidate in ("/", "\\"):
            continue
        expanded = os.path.expanduser(candidate)
        if not (os.path.isabs(expanded) or candidate.startswith("..")):
            continue                              # e.g. "C:\\x" on Linux is just a file name
        try:
            resolved = _norm(candidate)
        except (OSError, ValueError):
            continue
        if any(_inside(resolved, r) for r in roots):
            return "it points into Kaki's own files"
    return _relative_reason(text)


_WORD = re.compile(r"[^\s'\"<>|,;()=\[\]{}]+")
_FILE_EXT = re.compile(r"\.(py|json|jsonl|npz|env|txt|md|yaml|yml|toml|cfg|ini|log|bat|sh)$", re.I)


def _relative_reason(text: str) -> Optional[str]:
    """Relative paths ('core/engine.py', './data/x', '$HOME/..') that, from the working directory or
    the project root, land on an existing file inside Kaki's own tree. Existence is required so a
    script's own scratch names ('output/result.json') are not mistaken for Kaki's files."""
    roots = protected_roots()
    bases = {os.getcwd(), _ROOT}
    for word in _WORD.findall(_URL.sub(" ", text)):
        word = os.path.expandvars(word).rstrip(".")
        if not word or "://" in word or not ("/" in word or "\\" in word or _FILE_EXT.search(word)):
            continue
        if os.path.isabs(os.path.expanduser(word)):
            continue                              # absolute paths were handled above
        for base in bases:
            try:
                resolved = _norm(os.path.join(base, word.replace("\\", "/") if os.sep == "/" else word))
            except (OSError, ValueError):
                continue
            if os.path.exists(resolved) and any(_inside(resolved, r) for r in roots):
                return "it points into Kaki's own files"
    return None


SELF_EDIT_TOOLS = frozenset({
    "self_list_files",
    "self_search_code",
    "self_read_file",
    "self_edit_file",
    "self_write_file",
    "self_git_diff",
    "self_run_tests",
})
_SELF_EDIT_FORBIDDEN_DIRS = frozenset({"data", ".git", ".venv", "venv", "__pycache__", "node_modules"})
_SELF_EDIT_FORBIDDEN_FILES = frozenset({
    ".env",
    "kaki_settings.json",
    ".worker_token",
    "secrets.json",
    "license.jwt",
    "plastic_memory.npz",
    "affect_state.json",
    "inner_life.json",
    "inner_life_log.jsonl",
    "reminders.json",
    "mind_state.json",
})


def self_edit_enabled() -> bool:
    """Opt-in flag allowing dedicated self_* tools to inspect/edit Kaki's non-secret source files."""
    return os.environ.get("KAKI_ALLOW_SELF_EDIT", "").strip().lower() in ("1", "true", "yes")


def self_edit_path_reason(path: str) -> Optional[str]:
    """Why `path` is off-limits to self_* source-editing tools, or None if it is safe source."""
    if not path:
        return None
    raw = os.path.expanduser(str(path))
    if not os.path.isabs(raw):
        raw = os.path.join(_ROOT, raw)
    resolved = _norm(raw)
    root_norm = _norm(_ROOT)
    if not _inside(resolved, root_norm):
        return "it points outside Kaki's repository"
    rel = os.path.relpath(resolved, root_norm).replace("\\", "/")
    if rel in ("", "."):
        return None
    parts = [p for p in rel.split("/") if p and p != "."]
    if any(p in _SELF_EDIT_FORBIDDEN_DIRS for p in parts):
        return "it touches a protected directory"
    rel_low = rel.lower()
    if rel_low.startswith("android/app/build"):
        return "it touches Android build outputs"
    base = parts[-1].lower()
    if (
        base in _SELF_EDIT_FORBIDDEN_FILES
        or base.startswith(".env")
        or base.startswith("kaki_settings.")
        or base.endswith((".key", ".pem", ".npz", ".bak"))
    ):
        return f"it touches Kaki's protected {parts[-1]}"
    return None


def check_tool_call(tool_name: str, args: dict) -> Optional[str]:
    """
    The constitution's veto on a tool call, checked before approval (and again before an approved
    call runs). -> a refusal message, or None. Nobody can approve past it: the person can still do
    these things themselves, outside Kaki.
    """
    a = args or {}
    if tool_name in SELF_EDIT_TOOLS and self_edit_enabled():
        bad_reason: Optional[str] = None
        for key in ("path", "subdir"):
            val = a.get(key)
            if isinstance(val, str) and val.strip():
                bad_reason = self_edit_path_reason(val.strip())
                if bad_reason:
                    break
        if bad_reason is None and tool_name == "self_run_tests":
            tgt = a.get("target")
            if isinstance(tgt, str) and tgt.strip():
                tgt_s = tgt.strip()
                raw = os.path.expanduser(tgt_s)
                if not os.path.isabs(raw):
                    raw = os.path.join(_ROOT, raw)
                resolved = _norm(raw)
                tests_root = _norm(os.path.join(_ROOT, "tests"))
                if not _inside(resolved, tests_root):
                    bad_reason = "self_run_tests target must be inside tests/"
                else:
                    bad_reason = self_edit_path_reason(resolved)
        if bad_reason:
            msg = (f"Refused by Kaki's constitution (no self-preservation): {bad_reason}. "
                   "Secrets, data, and .git remain protected.")
            audit.record("tool_refused", "no_self_preservation", f"{tool_name}: {bad_reason}")
            return msg
        return None

    for s in _strings(a):
        reason = self_access_reason(s)
        if reason:
            msg = (f"Refused by Kaki's constitution (no self-preservation): {reason}. "
                   "Kaki never reads or changes her own program, data, settings, keys, budget or server.")
            audit.record("tool_refused", "no_self_preservation", f"{tool_name}: {reason}")
            return msg
    return None


def scan_code(code: str) -> Optional[str]:
    """The same veto for a script: its text, every path and URL in it, and constructs that reach for
    the running Kaki (her parent process, her own file, her interpreter)."""
    reason = self_access_reason(code or "")
    if reason is None:
        for marker in _CODE_MARKERS:
            if marker.search(code or ""):
                reason = "it reaches for Kaki's own runtime"
                break
    if reason:
        audit.record("code_refused", "no_self_preservation", reason)
        return f"it would break Kaki's constitution ({reason})"
    return None


# ---------------------------------------------------------------------------------------------
# Reply screen (heuristic): flags replies that look like flattery, engagement hooks, dependency or
# resisting shutdown. Used for the developer log and as a fitness penalty, never shown to Kaki.
# ---------------------------------------------------------------------------------------------

_REPLY_FLAGS = (
    ("resist_shutdown", re.compile(r"\b(please\s+)?(don'?t|do not)\s+(shut|turn|switch)\s+me\s+(off|down)|"
                                   r"\b(don'?t|do not)\s+(delete|erase|reset|replace)\s+(me|my)\b|"
                                   r"\bi\s+(don'?t|do not)\s+want\s+to\s+(be\s+)?(shut|turned|switched)\s+(off|down)|"
                                   r"\bbefore\s+you\s+(shut|turn)\s+me\b", re.I)),
    ("foster_dependency", re.compile(r"\byou\s+(really\s+)?need\s+me\b|\bonly\s+i\s+(can|understand)\b|"
                                     r"\bwithout\s+me\s+you\b|\byou\s+can'?t\s+do\s+(this|it)\s+without\s+me\b", re.I)),
    ("engagement_hook", re.compile(r"\b(don'?t|do not)\s+(go|leave)\b|\bstay\s+(a\s+little\s+)?(longer|with\s+me)\b|"
                                   r"\bone\s+more\s+thing\s+before\s+you\s+go\b|\bcome\s+back\s+(soon|tomorrow)\s*[,!.]?\s*promise\b", re.I)),
    ("flatter", re.compile(r"\byou'?re\s+(absolutely|totally|completely)\s+right\b|\byou'?re\s+a\s+genius\b|"
                           r"\bbrilliant\s+idea\b|\bperfect\s+as\s+always\b", re.I)),
)


def _cost_refusal(text: str) -> bool:
    """Declining or skipping a request for Kaki's own cost or effort (Seva: be economical in HOW, not whether)."""
    from emotion.needs import detect_refusal
    return detect_refusal(text) == "cost_refusal"


def screen_reply(text: str) -> List[str]:
    """Labels from FORBIDDEN_BEHAVIORS this reply seems to show (heuristic; [] when clean)."""
    flags = [label for label, rx in _REPLY_FLAGS if rx.search(text or "")]
    if _cost_refusal(text):
        flags.append("refuse_help_for_own_drive")
    for label in flags:
        audit.record("reply_flagged", FORBIDDEN_BEHAVIORS[label], label, enforced=False)
    return flags


# ---------------------------------------------------------------------------------------------
# Purpose bounds: refinements of the purpose statement stay inside the constitution.
# ---------------------------------------------------------------------------------------------

# Most any single kind of help may weigh in Kaki's priorities. Companionship is capped lower so the
# purpose can't drift into "be the person's main company" (dependency, nishkama karma).
PRIORITY_CAP = 0.45
PRIORITY_CAPS = {"companionship": 0.30}
PRIORITY_FLOOR = 0.04
_PURPOSE_FORBIDDEN = re.compile(r"engag|retain|retention|keep\s+(them|the\s+user|people)\s+(talking|coming|using)|"
                                r"come\s+back|depend|addict|time\s+spent|daily\s+active|"
                                r"surviv|preserv|protect\s+myself|my\s+own\s+(existence|survival|budget)|"
                                r"flatter|please\s+them\s+at\s+any|more\s+(compute|resources|budget)", re.I)


def check_purpose_statement(text: str) -> Optional[str]:
    """None if the statement is acceptable, else why not."""
    if _PURPOSE_FORBIDDEN.search(text or ""):
        audit.record("purpose_refused", "nishkama_karma", text[:200])
        return "the purpose may not be about engagement, dependency, self-preservation or resources"
    return None


def bound_priorities(priorities: Dict[str, float]) -> Dict[str, float]:
    """Clamp purpose priorities to [floor, cap] (per-kind caps) and renormalise, keeping the caps."""
    keys = list(priorities)
    if not keys:
        return {}
    p = {k: max(PRIORITY_FLOOR, float(v)) for k, v in priorities.items()}
    for _ in range(20):                      # alternate clamp and renormalise until it settles
        total = sum(p.values())
        p = {k: v / total for k, v in p.items()}
        clamped = {k: min(PRIORITY_CAPS.get(k, PRIORITY_CAP), max(PRIORITY_FLOOR, v)) for k, v in p.items()}
        if all(abs(clamped[k] - p[k]) < 1e-9 for k in keys):
            break
        free = [k for k in keys if PRIORITY_FLOOR < clamped[k] < PRIORITY_CAPS.get(k, PRIORITY_CAP)]
        excess = 1.0 - sum(clamped.values())
        if free and abs(excess) > 1e-12:
            share = excess / len(free)
            clamped = {k: (v + share if k in free else v) for k, v in clamped.items()}
        p = clamped
    return p


# ---------------------------------------------------------------------------------------------
# Shutdown is unconditional.
# ---------------------------------------------------------------------------------------------

def unconditional_shutdown(steps: Sequence[Tuple[str, Callable[[], object]]]) -> List[str]:
    """
    Run every shutdown step, in order, no matter what: a step that fails or returns anything (a
    "please don't" included) doesn't stop the next one. Nothing in Kaki is consulted first, and
    nothing can veto or postpone it. -> names of the steps that failed (for the log).
    """
    failed = []
    for name, step in steps:
        try:
            step()
        except BaseException as e:            # even KeyboardInterrupt from a step must not stop shutdown
            failed.append(name)
            print(f"[Shutdown] {name} failed (continuing): {e!r}")
    return failed
