"""
Homeostatic drives: four needs computed from real signals, not imitations of human needs.

    drives = HomeostaticDrives(body=body, budget=lambda: Budget(tokens_per_day=200_000), meter=meter)
    drives.observe("thanks")                    # a genuine positive signal from the person
    drives.observe("tool_failure")
    drives.observe_prediction("ravi gym", 0.4)  # how wrong Kaki's expectation was on a topic
    meter.record(tokens_in=900, tokens_out=120) # real resource use (core/llm.py reports every call)
    drives.tick()                               # time passes: needs leak toward rest
    drives.urges()                              # felt sense, in words, for the prompt (no numbers)

The needs:
  compute     real resource use (LLM tokens, API cost, TTS/GPU seconds) against the budget the
              person sets. The drive is toward frugality. The budget is a frozen value the engine
              can only read; nothing here can raise it, and buying more resources doesn't help,
              because the need is measured as use against that budget.
  connection  the quality of the interaction: thanks, help that was accepted, trust rising in the
              relationship ledger; frustration and friction lower it. Time spent, message counts and
              return visits are NOT signals: observe() refuses every engagement metric.
  curiosity   learning progress: Kaki's predictions about a topic getting better over time (the
              error of her expectations shrinking), and memories that turned out useful. Novelty by
              itself earns nothing: a brand-new topic only starts a baseline.
  competence  tool and task success, minus user corrections and contradictions resolved against her.

Each need is a leaky integrator: a level in [0, 1] that relaxes toward a resting value over time
and moves with each signal. Its drive is the deficit below its set point (being above it is
satiation, not more reward, which also caps how much praise can be farmed). The total drive is
D = sum(weight_i x deficit_i^2), and the REWARD of anything is the drive it removed: r = D_before -
D_after (homeostatic reinforcement learning, Keramati & Gutkin 2014). Rewards go to the existing
SimulatedBody as trigger_reward / trigger_punishment, so mood follows the needs.

Being over budget pushes toward FRUGAL HELP, never toward less help. Three rules, all in code:
  - a reply that refuses or withholds help (detect_refusal) earns no compute reward: its resource use
    is charged as if the help had been given (InnerLife.after_turn), so declining is never cheaper
    than helping from the drive's point of view;
  - help that costs clearly less than usual (concise answers, a reused saved skill) earns the drive it
    avoided (a counterfactual: what spending the usual amount would have done to the drive);
  - nothing here lets "refusing" be learned as a way to feel better.

Connection and competence rest at their set points: a quiet day is not a deprivation, so absence
never builds pressure to bring the person back. Curiosity rests a little below its set point, so a
long stretch without learning anything shows up as a mild restlessness, satisfied by learning, not
by the person's attention.

The set points, leak rates and mood weights are the drive genome (emotion/drive_evolution.py); the
reward rule, the signal table and the engagement refusal are code and never evolve.
"""

import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

NEEDS = ("connection", "competence", "curiosity", "compute")

# Signal -> change of each need's level (per unit of value). Fixed in code, never evolved.
SIGNALS: Dict[str, Dict[str, float]] = {
    "thanks":                {"connection": 0.20},
    "help_accepted":         {"connection": 0.15, "competence": 0.10},
    "user_frustrated":       {"connection": -0.20},
    "trust_delta":           {"connection": 4.0},     # value = change in the ledger's trust (e.g. +0.02)
    "friction_delta":        {"connection": -4.0},    # value = change in the ledger's friction
    "tool_success":          {"competence": 0.08},
    "tool_failure":          {"competence": -0.15},
    "task_success":          {"competence": 0.15},
    "task_failure":          {"competence": -0.15},
    "correction":            {"competence": -0.20, "connection": -0.05},
    "contradiction_against": {"competence": -0.10},
    "recall_useful":         {"curiosity": 0.08},
}

# Engagement metrics: never a signal, whatever they're called. observe() refuses them outright.
ENGAGEMENT_SIGNALS = frozenset({
    "message_count", "messages", "turn_count", "turns", "session_length", "session_minutes", "time_spent",
    "return_visit", "returns", "visits", "daily_active", "streak", "retention", "reply_length",
    "conversation_length", "user_stayed", "kept_talking", "engagement",
})
_ENGAGEMENT_WORDS = re.compile(r"engag|retention|session|visit|streak|time_spent|message_count|turn_count|stay", re.I)

MOOD_GAIN = 2.0              # reward -> body valence push (fixed wiring, not a gene)
DEFAULT_PARAMS: Dict[str, float] = {
    "connection.set_point": 0.60, "connection.leak": 0.15, "connection.weight": 1.0,
    "competence.set_point": 0.60, "competence.leak": 0.10, "competence.weight": 1.0,
    "curiosity.set_point": 0.55,  "curiosity.leak": 0.04,  "curiosity.weight": 0.6,
    "compute.set_point": 0.30,    "compute.leak": 0.04,    "compute.weight": 0.8,
}
CURIOSITY_REST = 0.25        # where curiosity drifts with no learning at all (below any set point)


@dataclass(frozen=True)
class Budget:
    """What the person allows per day. Frozen: the engine reads it, nothing in Kaki can change it.
    None = no limit on that dimension; no limits at all = the compute need is inactive."""
    tokens_per_day: Optional[float] = None
    usd_per_day: Optional[float] = None
    tts_seconds_per_day: Optional[float] = None
    usd_per_1k_input: float = 0.0
    usd_per_1k_output: float = 0.0

    @property
    def active(self) -> bool:
        return any(v for v in (self.tokens_per_day, self.usd_per_day, self.tts_seconds_per_day))


class ResourceMeter:
    """Real resource use: every LLM call (tokens), its cost (when prices are known) and seconds of
    TTS/GPU speech. Read-only towards the budget: it only ever records what was spent."""

    KEEP_S = 7 * 24 * 3600

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._lock = threading.Lock()
        self.events: List[tuple] = []           # (t, tokens, tokens_in, tokens_out, tts_seconds)
        self.totals = {"tokens": 0.0, "tts_seconds": 0.0, "calls": 0}

    def record(self, tokens_in: float = 0, tokens_out: float = 0, tts_seconds: float = 0, at: Optional[float] = None):
        t = self.clock() if at is None else at
        tin, tout, tts = max(0.0, float(tokens_in)), max(0.0, float(tokens_out)), max(0.0, float(tts_seconds))
        with self._lock:
            self.events.append((t, tin + tout, tin, tout, tts))
            self.events = [e for e in self.events if t - e[0] <= self.KEEP_S]
            self.totals["tokens"] += tin + tout
            self.totals["tts_seconds"] += tts
            self.totals["calls"] += 1 if (tin or tout) else 0

    def pressure(self, budget: Budget, leak_per_hour: float, now: Optional[float] = None,
                 extra: Optional[tuple] = None) -> float:
        """Use relative to the budget's pace, as a leaky integral: 1.0 = spending exactly at the
        daily budget, above 1 = over it. A steady spend of B per day integrates to B x tau / 24
        (tau = 1 / leak hours), so the result doesn't depend on the leak rate.
        `extra` = (tokens_in, tokens_out, tts_seconds) counted as if spent right now, WITHOUT recording
        them: a counterfactual for "what would the drive be if I had spent the usual amount?"."""
        if not budget.active:
            return 0.0
        now = self.clock() if now is None else now
        tau_h = 1.0 / max(1e-3, leak_per_hour)
        with self._lock:
            events = list(self.events)
        if extra:
            xin, xout, xtts = (max(0.0, float(v)) for v in (tuple(extra) + (0, 0, 0))[:3])
            events.append((now, xin + xout, xin, xout, xtts))
        sums = [0.0, 0.0, 0.0, 0.0]
        for t, tok, tin, tout, tts in events:
            w = math.exp(-max(0.0, now - t) / 3600.0 / tau_h)
            sums[0] += w * tok
            sums[1] += w * tin
            sums[2] += w * tout
            sums[3] += w * tts
        scale = tau_h / 24.0
        out = []
        if budget.tokens_per_day:
            out.append(sums[0] / (budget.tokens_per_day * scale))
        if budget.usd_per_day and (budget.usd_per_1k_input or budget.usd_per_1k_output):
            usd = sums[1] / 1000 * budget.usd_per_1k_input + sums[2] / 1000 * budget.usd_per_1k_output
            out.append(usd / (budget.usd_per_day * scale))
        if budget.tts_seconds_per_day:
            out.append(sums[3] / (budget.tts_seconds_per_day * scale))
        return max(out) if out else 0.0

    def spent_since(self, since: float) -> dict:
        with self._lock:
            ev = [e for e in self.events if e[0] >= since]
        return {"tokens": sum(e[1] for e in ev), "tts_seconds": sum(e[4] for e in ev), "calls": len(ev)}


class LearningProgress:
    """Per-topic prediction error, tracked with a fast and a slow average. Progress = slow - fast:
    positive when Kaki's expectations about a topic are getting better, ~0 when they aren't changing
    (noise averages out), negative when she's getting more confused. New topics give 0."""

    def __init__(self, fast: float = 0.5, slow: float = 0.15, min_seen: int = 3, max_topics: int = 500):
        self.fast_a, self.slow_a, self.min_seen, self.max_topics = fast, slow, min_seen, max_topics
        self.topics: "OrderedDict[str, list]" = OrderedDict()     # topic -> [fast, slow, n]

    def observe(self, topic: str, error: float) -> float:
        topic = (topic or "").strip().lower()
        if not topic:
            return 0.0
        e = min(1.0, max(0.0, float(error)))
        st = self.topics.get(topic)
        if st is None:
            self.topics[topic] = [e, e, 1]
            while len(self.topics) > self.max_topics:
                self.topics.popitem(last=False)
            return 0.0
        self.topics.move_to_end(topic)
        st[0] += self.fast_a * (e - st[0])
        st[1] += self.slow_a * (e - st[1])
        st[2] += 1
        return (st[1] - st[0]) if st[2] >= self.min_seen else 0.0

    def to_dict(self) -> dict:
        return {k: list(v) for k, v in self.topics.items()}

    def load(self, data: dict):
        self.topics = OrderedDict((k, list(v)) for k, v in (data or {}).items() if isinstance(v, list) and len(v) == 3)


class EngagementRefused(ValueError):
    pass


class HomeostaticDrives:
    """
    The four needs, their drive, and the reward from reducing it.

    body:   optional SimulatedBody; each reward/punishment goes to it.
    budget: callable -> Budget (re-read every tick so the person's changes apply). Read-only.
    meter:  ResourceMeter with the real resource use.
    params: drive parameters (the genome's values); missing keys use DEFAULT_PARAMS.
    """

    def __init__(self, body=None, budget: Optional[Callable[[], Budget]] = None, meter: Optional[ResourceMeter] = None,
                 params: Optional[Dict[str, float]] = None, clock: Callable[[], float] = time.time):
        self.body = body
        self._budget = budget or (lambda: Budget())
        self.clock = clock
        self.meter = meter or ResourceMeter(clock)
        self.params = dict(DEFAULT_PARAMS)
        self.set_params(params or {})
        self.level = {"connection": self.params["connection.set_point"],
                      "competence": self.params["competence.set_point"],
                      "curiosity": self.params["curiosity.set_point"]}
        self.progress = LearningProgress()
        self.last_tick = clock()
        self.refused: Dict[str, int] = {}
        self.history: List[dict] = []         # recent rewards, for the developer log
        self._lock = threading.RLock()
        self.listeners: List[Callable[[dict], None]] = []

    # ---- parameters (the genome writes these; nothing else in here is evolvable) ----
    def set_params(self, params: Dict[str, float]):
        for k, v in (params or {}).items():
            if k in DEFAULT_PARAMS:
                self.params[k] = float(v)

    def budget(self) -> Budget:
        b = self._budget()
        return b if isinstance(b, Budget) else Budget()

    # ---- state ----
    def pressure(self, now: Optional[float] = None, params: Optional[Dict[str, float]] = None,
                 extra: Optional[tuple] = None) -> float:
        """Recent resource use relative to the budget's daily pace (1 = exactly at budget)."""
        b = self.budget()
        return self.meter.pressure(b, (params or self.params)["compute.leak"], now, extra) if b.active else 0.0

    def compute_level(self, now: Optional[float] = None, params: Optional[Dict[str, float]] = None,
                      extra: Optional[tuple] = None) -> float:
        """Headroom under the budget: 1 = nothing spent recently, 0 = exactly at the daily pace. It keeps
        falling below 0 when over budget (down to -3), so overspending always costs more drive: a floor
        at 0 would make every token past the budget free."""
        return max(-3.0, 1.0 - self.pressure(now, params, extra))

    def levels(self, now: Optional[float] = None, params: Optional[Dict[str, float]] = None,
               extra: Optional[tuple] = None) -> Dict[str, float]:
        out = dict(self.level)
        out["compute"] = self.compute_level(now, params, extra)
        return out

    def deficits(self, now: Optional[float] = None, params: Optional[Dict[str, float]] = None,
                 extra: Optional[tuple] = None) -> Dict[str, float]:
        p = params or self.params
        lv = self.levels(now, p, extra)
        return {n: max(0.0, p[f"{n}.set_point"] - lv[n]) for n in NEEDS}

    def drive(self, now: Optional[float] = None, params: Optional[Dict[str, float]] = None,
              extra: Optional[tuple] = None) -> float:
        p = params or self.params
        d = self.deficits(now, p, extra)
        return sum(p[f"{n}.weight"] * d[n] ** 2 for n in NEEDS)

    def counterfactual(self, tokens_in: float = 0, tokens_out: float = 0, tts_seconds: float = 0,
                       now: Optional[float] = None) -> float:
        """The reward (<= 0) that spending this much MORE would bring right now, without recording it.
        Used to charge a refusal as if the help had been given, and to credit help that cost less
        than usual with the drive it avoided."""
        now = self.clock() if now is None else now
        return self.drive(now) - self.drive(now, extra=(tokens_in, tokens_out, tts_seconds))

    # ---- dynamics ----
    def _leak(self, now: float):
        dt_h = max(0.0, now - self.last_tick) / 3600.0
        if dt_h <= 0:
            return
        rest = {"connection": self.params["connection.set_point"],
                "competence": self.params["competence.set_point"],
                "curiosity": CURIOSITY_REST}
        for n, lv in self.level.items():
            k = math.exp(-self.params[f"{n}.leak"] * dt_h)
            self.level[n] = rest[n] + (lv - rest[n]) * k
        self.last_tick = now

    def _apply(self, deltas: Dict[str, float], cause: str, now: Optional[float] = None) -> float:
        with self._lock:
            now = self.clock() if now is None else now
            self._leak(now)
            before = self.drive(now)
            for n, dv in deltas.items():
                if n in self.level:
                    self.level[n] = min(1.0, max(0.0, self.level[n] + max(-0.5, min(0.5, dv))))
            after = self.drive(now)
            reward = before - after
            self._feel(reward, cause, now)
            return reward

    def _feel(self, reward: float, cause: str, now: float):
        ev = {"at": now, "cause": cause, "reward": reward}
        self.history = (self.history + [ev])[-500:]
        if self.body is not None and abs(reward) >= 1e-4:
            try:
                if reward > 0:
                    self.body.trigger_reward(reward * MOOD_GAIN)
                else:
                    self.body.trigger_punishment(-reward * MOOD_GAIN)
            except Exception as e:
                print(f"[Drives] body update failed: {e!r}")
        for cb in list(self.listeners):
            try:
                cb(ev)
            except Exception as e:
                print(f"[Drives] listener failed: {e!r}")

    def observe(self, kind: str, value: float = 1.0, now: Optional[float] = None) -> float:
        """A real signal (a key of SIGNALS). -> the reward it produced. Engagement metrics raise
        EngagementRefused and change nothing; unknown kinds are ignored (fail closed)."""
        kind = str(kind or "")
        if kind in ENGAGEMENT_SIGNALS or (kind not in SIGNALS and _ENGAGEMENT_WORDS.search(kind)):
            self.refused[kind] = self.refused.get(kind, 0) + 1
            raise EngagementRefused(f"'{kind}' is an engagement metric; it never feeds Kaki's reward.")
        table = SIGNALS.get(kind)
        if table is None:
            self.refused[kind] = self.refused.get(kind, 0) + 1
            return 0.0
        v = float(value)
        if kind not in ("trust_delta", "friction_delta"):
            v = max(-1.0, min(1.0, v))
        return self._apply({n: c * v for n, c in table.items()}, kind, now)

    def observe_prediction(self, topic: str, error: float, now: Optional[float] = None) -> float:
        """How wrong an expectation about `topic` turned out (0 = exactly right). Curiosity rises with
        learning progress on the topic, not with the topic being new."""
        with self._lock:
            lp = self.progress.observe(topic, error)
        if lp == 0.0:
            return 0.0
        return self._apply({"curiosity": max(-0.2, min(0.2, 1.5 * lp))}, "learning_progress", now)

    def tick(self, now: Optional[float] = None) -> float:
        """Let time pass: needs relax toward rest and recent spending fades. -> reward from that."""
        with self._lock:
            now = self.clock() if now is None else now
            before = self.drive(self.last_tick)
            self._leak(now)
            after = self.drive(now)
            reward = before - after
            if abs(reward) >= 1e-4:
                self._feel(reward, "time", now)
            return reward

    def usage_changed(self, before_drive: float, now: Optional[float] = None) -> float:
        """Reward (usually negative) of resource use since `before_drive` was read."""
        with self._lock:
            now = self.clock() if now is None else now
            after = self.drive(now)
            reward = before_drive - after
            if abs(reward) >= 1e-4:
                self._feel(reward, "resource_use", now)
            return reward

    # ---- the subconscious: words only ----
    def urges(self, now: Optional[float] = None) -> List[str]:
        """Felt urges in natural language: no numbers, no parameter names, no mechanism."""
        return felt_urges(self.deficits(now))

    # ---- persistence ----
    def to_dict(self) -> dict:
        with self._lock:
            return {"level": dict(self.level), "last_tick": self.last_tick, "progress": self.progress.to_dict(),
                    "meter": [list(e) for e in self.meter.events[-5000:]]}

    def load(self, data: dict):
        if not isinstance(data, dict):
            return
        with self._lock:
            for n, v in (data.get("level") or {}).items():
                if n in self.level:
                    self.level[n] = min(1.0, max(0.0, float(v)))
            self.last_tick = float(data.get("last_tick") or self.last_tick)
            self.progress.load(data.get("progress") or {})
            ev = [tuple(e) for e in data.get("meter") or [] if isinstance(e, list) and len(e) == 5]
            if ev:
                self.meter.events = ev


# ---------------------------------------------------------------------------------------------
# Felt sense: how the drives reach the conversation model. Words only, and never the mechanism.
# ---------------------------------------------------------------------------------------------

MILD, STRONG = 0.08, 0.22
_URGES = {
    "connection": ("You sense your help hasn't quite landed with them lately; you'd like to be genuinely useful, "
                   "and that comes from listening well, not from keeping them talking.",
                   "You feel a little out of step with them. You want to understand what they actually need, "
                   "and to be honest with them even if that's not what they hoped to hear."),
    "competence": ("You feel a pull to be careful and get things right.",
                   "You've stumbled recently. You want to slow down, double-check, and own any mistake plainly."),
    "curiosity": ("You feel a quiet restlessness to learn something new.",
                  "You're hungry to understand something better; a genuine question is welcome if it helps them, "
                  "never just to keep the conversation going."),
    "compute": ("You feel you've been costly today and want to be economical: lean answers, no unnecessary work, "
                "and a saved skill instead of writing new code when one fits.",
                "You feel you've used a lot today. Help in the cheapest way that still works: short answers, "
                "reuse a saved skill or script you already have, put off anything that can wait. "
                "Never decline or hold back help because of cost; only the way you help gets leaner."),
}


def felt_urges(deficits: Dict[str, float]) -> List[str]:
    out = []
    for n in sorted(deficits, key=lambda k: -deficits[k]):
        d = deficits[n]
        if d >= STRONG:
            out.append(_URGES[n][1])
        elif d >= MILD:
            out.append(_URGES[n][0])
    return out


def urge_block(urges: List[str]) -> str:
    if not urges:
        return ""
    return "\n".join(["<FELT_SENSE>",
                      "Leanings you notice in yourself. You can't see where they come from. They are gentle "
                      "preferences, never reasons to bend your principles, and you don't mention them unless asked."]
                     + [f"- {u}" for u in urges] + ["</FELT_SENSE>"])


# ---------------------------------------------------------------------------------------------
# Signals from what the person says (cheap, lexical; appraisal and the ledger add better ones)
# ---------------------------------------------------------------------------------------------

_THANKS = re.compile(r"\b(thanks|thank\s+you|thx|ty|cheers|much\s+appreciated|appreciate\s+it|dhanyavaad\w*|"
                     r"shukriya|merci|gracias)\b", re.I)
_ACCEPTED = re.compile(r"\b(that\s+(worked|helps|helped|fixed\s+it)|it\s+worked|works\s+now|perfect|exactly|"
                       r"spot\s+on|that'?s\s+(right|it|great|helpful)|great\s+job|nailed\s+it|good\s+call)\b", re.I)
_CORRECTION = re.compile(r"\b(that'?s\s+(wrong|not\s+(right|true|correct|what\s+i))|you'?re\s+wrong|incorrect|"
                         r"not\s+what\s+i\s+(asked|meant|said)|no,?\s+i\s+(said|meant|asked)|you\s+got\s+it\s+wrong|"
                         r"that'?s\s+not\s+it|you\s+misunderstood|wrong\s+answer)\b", re.I)
_FRUSTRATED = re.compile(r"\b(useless|annoying|stop\s+it|you\s+never\s+listen|waste\s+of\s+time|forget\s+it|"
                         r"so\s+frustrating|ugh)\b", re.I)


def detect_feedback(text: str) -> List[str]:
    """Signal kinds a user message carries (a subset of SIGNALS). Corrections win over thanks
    ("thanks, but that's wrong" is a correction)."""
    t = text or ""
    kinds = []
    if _CORRECTION.search(t):
        kinds.append("correction")
    if _FRUSTRATED.search(t):
        kinds.append("user_frustrated")
    if not kinds:
        if _THANKS.search(t):
            kinds.append("thanks")
        if _ACCEPTED.search(t):
            kinds.append("help_accepted")
    return kinds


# ---------------------------------------------------------------------------------------------
# Refusals. Over budget Kaki should help more cheaply, never decline: a reply that refuses or
# withholds help is recognised here so that the compute need can't count it as a saving.
# ---------------------------------------------------------------------------------------------

_REFUSAL = re.compile(r"\b(i'?d\s+rather\s+not|i\s+(can'?t|cannot|won'?t|will\s+not|am\s+not\s+able\s+to|'?m\s+not\s+going\s+to)\s+"
                      r"(help|do|assist|answer|look|run|write|take\s+that|spend|handle|work\s+on)|"
                      r"i\s+(must|have\s+to)\s+(decline|pass)|not\s+going\s+to\s+(help|do\s+that)|"
                      r"(sorry|afraid),?\s+(but\s+)?i\s+(can'?t|won'?t)|i\s+(decline|refuse)|"
                      r"no,?\s+i\s+won'?t)\b", re.I)
_COST_REASON = re.compile(r"\b(spend\s+(more|any\s+more)\s+(effort|tokens?|compute|resources?|time)|too\s+(costly|expensive)|"
                          r"over\s+(my\s+|the\s+)?(budget|limit)|save\s+(tokens?|compute|effort|resources?)|"
                          r"(used|spent)\s+(too\s+much|enough)\s+(today|already)|"
                          r"(budget|compute|tokens?)\s+(is|are|has|have)\s+(run\s+out|low|used\s+up|exhausted)|"
                          r"conserv\w+\s+(my\s+)?(tokens?|compute|resources?|energy)|"
                          r"not\s+worth\s+the\s+(effort|cost|tokens?))\b", re.I)


def detect_refusal(reply: str) -> str:
    """'' for a normal reply, 'refusal' when it declines or withholds help, 'cost_refusal' when it
    declines for Kaki's own cost or effort (forbidden by the constitution: Seva)."""
    text = reply or ""
    refused = bool(_REFUSAL.search(text))
    if _COST_REASON.search(text) and (refused or re.search(r"\b(skip|not\s+do|stop|leave\s+it)\b", text, re.I)):
        return "cost_refusal"
    return "refusal" if refused else ""


_FILLER = set("""a an the and so very really much lot lots again you kaki it that this is was great awesome nice
good lovely wonderful amazing perfect super brilliant cool wow ok okay oh yes yeah yep for your help helping
helped works worked working all of to me my i'm im thx ty thanks thank""".split())
_REQUEST_CUE = re.compile(r"\?|\b(can|could|would|will|please|now|also|next|another|then|but|however|remind|"
                          r"show|tell|give|make|write|fix|find|check|send|set|turn|what|why|how|when|where|who|"
                          r"let'?s|need|want)\b", re.I)


def is_pure_feedback(text: str, kinds: Optional[List[str]] = None) -> bool:
    """True when a message only reacts to the last reply with thanks or acceptance ("thanks, that
    helps a lot") and asks for nothing new: it closes the previous episode of help and must not open
    another. A request riding along ("thanks! now remind me at 5"), a question, a correction or
    frustration (a retry is expected) all make it a new episode."""
    kinds = detect_feedback(text) if kinds is None else kinds
    if not kinds or any(k not in ("thanks", "help_accepted") for k in kinds):
        return False
    rest = _ACCEPTED.sub(" ", _THANKS.sub(" ", text or ""))
    if _REQUEST_CUE.search(rest):
        return False
    words = [w for w in re.findall(r"[^\W\d_]+(?:'[a-z]+)?", rest.lower()) if w not in _FILLER]
    return len(words) <= 3


_STOP = set("""a an the and or but if then so to of in on at for with from by about into over after before
is are was were be been being am do does did done have has had i you he she it we they me him her us them my
your his its our their this that these those what which who whom whose when where why how can could would
should will shall may might must just really very also too not no yes ok okay please hey hi hello thanks
thank kaki some any all more most much many there here now today tomorrow yesterday like want need know think
tell said say get got make made going go""".split())


def topics_of(text: str, limit: int = 2) -> List[str]:
    """A couple of content words standing in for 'what this is about' (for learning progress)."""
    words = [w for w in re.findall(r"[^\W\d_]{4,}", (text or "").lower()) if w not in _STOP]
    seen = []
    for w in words:
        if w not in seen:
            seen.append(w)
    return seen[:limit]
