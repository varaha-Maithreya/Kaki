"""
Anticipation: importance that does not come from emotion.

Emotion-gated memory used to treat a fact as important only if it felt strong. But "my dentist
appointment is on Friday at 9", said once and flatly in the middle of chit-chat, matters a great deal.
Two general appraisal dimensions fix that, with no special case for calendars or appointments:

    goal_relevance  0..1  how much this matters to the person's goals and wellbeing
    event_time            when something that will happen is expected to happen (None if it has no date)

From them, urgency rises as the event approaches and falls once it has passed:

    urgency(t) = exp(-hours_to_event / 72)          before the event (1 at the event, ~0.5 at 2 days out)
               = exp(-hours_since / 6)              after it (the moment has passed)

PlasticMemory keeps goal_relevance and event_time on each trace and recomputes urgency from the clock,
so salience = max(emotional salience, prediction-error salience, goal_relevance x urgency(now)) changes
over time instead of being frozen at write time. Until the event has passed, a relevant trace is also
shielded from decay and eviction, so chit-chat cannot push an upcoming commitment out.

This module holds the pieces that don't depend on the memory store:

    parse_event_time(text, now)   no-LLM fallback parser (tomorrow, friday, in 3 days, nov 12, 2026-11-12 ...)
    urgency(event_time, now)
    Anticipation                  looks at the upcoming traces on each background tick and produces
                                  (a) a gentle, capped rise of the body's arousal (worry / alertness)
                                  (b) a felt concern in words for the prompt, and at most an occasional
                                      invitation to mention it once, rate-limited per trace and overall,
                                      quieter once the person has acknowledged it.

It respects the constitution: the concern is for the person's wellbeing, never about Kaki herself, it
adds no engagement hook (a mention is made at most a few times and then never again), and its words
carry no numbers from inside Kaki.
"""

import math
import re
import time
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple

try:                                       # optional: better date parsing for numeric dates
    from dateutil import parser as _dateutil_parser
except ImportError:                        # pragma: no cover - exercised by tests with the import blocked
    _dateutil_parser = None

HOUR = 3600.0
URGENCY_TAU_H = 72.0                       # days-scale approach: ~0.72 at one day out, ~0.19 at five days
URGENCY_AFTER_TAU_H = 6.0                  # once it has happened it stops mattering within hours
HOLD_GRACE_H = 6.0                         # a commitment stays shielded this long after its time
DEFAULT_RELEVANCE = 0.5                    # when a future time is present and nothing judged how much it matters
AROUSAL_MAX_RISE = 0.3                     # the most that anticipation can raise arousal (see SimulatedBody)


def urgency(event_time: Optional[float], now: float, tau_h: float = URGENCY_TAU_H,
            after_tau_h: float = URGENCY_AFTER_TAU_H) -> float:
    """0..1. 1 at the event, decaying with hours-to-event before it and with hours-since after it.
    No event time -> 0."""
    if not event_time:
        return 0.0
    hours = (float(event_time) - float(now)) / HOUR
    if hours >= 0:
        return math.exp(-hours / max(1e-6, tau_h))
    return math.exp(hours / max(1e-6, after_tau_h))


def is_upcoming(event_time: Optional[float], now: float, grace_h: float = HOLD_GRACE_H) -> bool:
    """Not yet over (within the grace period after its time still counts)."""
    return bool(event_time) and float(event_time) + grace_h * HOUR >= float(now)


# ---------------------------------------------------------------------------------------------
# no-LLM date/time parser
# ---------------------------------------------------------------------------------------------

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
_MONTH_RE = "|".join(m[:3] + "(?:" + m[3:] + ")?" if m != "may" else "may" for m in _MONTHS)
_NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fourteen": 14}

_TIME = re.compile(r"\b(?:at|@|by|around|before)?\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)\b|"
                   r"\b(?:at|@)\s*(\d{1,2}):(\d{2})\b|\b([01]?\d|2[0-3]):([0-5]\d)\b|\bat\s+(\d{1,2})\b(?!\s*(?:st|nd|rd|th|%|/|-))|"
                   r"\b(noon|midnight)\b", re.I)
_DAYPART = {"morning": 9, "afternoon": 15, "evening": 19, "tonight": 20, "night": 20}
_ISO = re.compile(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2}):(\d{2}))?\b")
_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")
_MONTH_DAY = re.compile(rf"\b(?:(?:on|by|before|until|till|the)\s+)?({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.I)
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\b", re.I)
_IN_N = re.compile(r"\bin\s+(a|an|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fourteen|\d{1,3})\s+"
                   r"(minute|hour|day|week|month)s?\b", re.I)
_WEEKDAY = re.compile(r"(?:(on|this|next|by|before|until|till|for|is|are|'s|’s|due|every)\s+)?\b(" + "|".join(_WEEKDAYS) + r")\b", re.I)
_FUTURE_CUE = re.compile(r"\b(appointment|meeting|deadline|due|expires?|flight|exam|interview|renew\w*|bill|visa|"
                         r"surgery|check-?up|dentist|doctor|appointment|submit|pay|payment|rent|booked|scheduled|"
                         r"tickets?|reservation|party|wedding|trip|leave|leaving|arrives?|starts?|ends?|test|"
                         r"medicine|prescription|refill|vaccin\w*|class|lesson|call)\b", re.I)
_PAST_CUE = re.compile(r"\b(was|were|went|had|did|yesterday|last|ago|used\s+to|already)\b", re.I)


def _time_of_day(text: str) -> Optional[Tuple[int, int]]:
    for m in _TIME.finditer(text):
        g = m.groups()
        if g[0] is not None and g[2]:                              # 5pm / 5:30 pm
            h, mi, ap = int(g[0]), int(g[1] or 0), g[2].lower()[0]
            if 1 <= h <= 12:
                return (h % 12) + (12 if ap == "p" else 0), mi
        elif g[3] is not None:                                     # at 17:30
            return int(g[3]), int(g[4])
        elif g[5] is not None:                                     # 17:30
            return int(g[5]), int(g[6])
        elif g[7] is not None:                                     # at 9  (bare hour: 1-6 assumed pm... keep literal, 24h)
            h = int(g[7])
            if 0 <= h <= 23:
                return (h + 12 if 1 <= h <= 6 else h), 0
        elif g[8]:
            return (12, 0) if g[8].lower() == "noon" else (23, 59)
    low = text.lower()
    for word, hour in _DAYPART.items():
        if re.search(rf"\b{word}\b", low):
            return hour, 0
    return None


def _at(day: datetime, hm: Optional[Tuple[int, int]], default_hour: int = 9) -> datetime:
    h, m = hm if hm else (default_hour, 0)
    return day.replace(hour=h, minute=m, second=0, microsecond=0)


def parse_event_time(text: str, now: Optional[float] = None) -> Optional[float]:
    """
    The no-LLM fallback: epoch seconds of the future moment `text` refers to, or None. Understands
    today/tonight/tomorrow/day after tomorrow, weekday names (next occurrence), "in 3 days/2 weeks/5 hours",
    "next week", ISO dates, "Nov 12" / "12 November", numeric d/m dates (via dateutil when installed),
    and a time of day ("at 5pm", "17:30", "noon", "morning"; 9:00 when unstated). Past references
    ("yesterday", "last Friday", "3 days ago") give None. It is cheap and conservative; when it isn't
    sure it returns None, and the LLM appraisal (when available) does better.
    """
    text = " ".join(str(text or "").split())
    if not text:
        return None
    now = time.time() if now is None else float(now)
    base = datetime.fromtimestamp(now)
    low = text.lower()
    hm = _time_of_day(text)
    if re.search(r"\b(\d+|a|an)\s+(minute|hour|day|week|month|year)s?\s+ago\b|\byesterday\b|\blast\s+(week|month|year|"
                 + "|".join(_WEEKDAYS) + r")\b", low) and not re.search(r"\b(tomorrow|next|in\s+\w+\s+(day|week|hour))", low):
        return None

    target: Optional[datetime] = None

    m = _IN_N.search(text)
    if m:
        n = _NUM_WORDS.get(m.group(1).lower()) or int(m.group(1))
        unit = m.group(2).lower()
        if unit in ("minute", "hour"):
            target = base + timedelta(minutes=n) if unit == "minute" else base + timedelta(hours=n)
            return target.timestamp()
        days = {"day": 1, "week": 7, "month": 30}[unit] * n
        target = _at(base + timedelta(days=days), hm)
    if target is None:
        m = _ISO.search(text)
        if m:
            try:
                y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                hh = (int(m.group(4)), int(m.group(5))) if m.group(4) else hm
                target = _at(datetime(y, mo, d), hh)
            except ValueError:
                target = None
    if target is None and re.search(r"\bday\s+after\s+tomorrow\b", low):
        target = _at(base + timedelta(days=2), hm)
    if target is None and re.search(r"\btomorrow\b", low):
        target = _at(base + timedelta(days=1), hm)
    if target is None and re.search(r"\b(tonight|this\s+(evening|afternoon|morning)|later\s+today|today)\b", low) \
            and (hm is not None or _FUTURE_CUE.search(text)) and not _PAST_CUE.search(text):
        target = _at(base, hm, default_hour=max(base.hour + 1, 9))
        if target.timestamp() < now - 600:
            target = None
    if target is None:
        m = _MONTH_DAY.search(text) or None
        md = None
        if m:
            md = (m.group(1), m.group(2))
        else:
            m2 = _DAY_MONTH.search(text)
            if m2:
                md = (m2.group(2), m2.group(1))
        if md:
            month = next((i + 1 for i, name in enumerate(_MONTHS) if name.startswith(md[0].lower()[:3])), None)
            try:
                if month:
                    cand = _at(datetime(base.year, month, int(md[1])), hm)
                    if cand.timestamp() < now - 86400:
                        cand = _at(datetime(base.year + 1, month, int(md[1])), hm)
                    target = cand
            except ValueError:
                target = None
    if target is None:
        m = _SLASH.search(text)
        if m:
            target = _numeric_date(text, m, hm, base)
    if target is None:
        for m in _WEEKDAY.finditer(text):
            lead = (m.group(1) or "").lower()
            if not lead and not _FUTURE_CUE.search(text):
                continue                                  # a bare "friday" with no future cue: too risky
            if not lead and _PAST_CUE.search(text) and not _FUTURE_CUE.search(text):
                continue
            wd = _WEEKDAYS.index(m.group(2).lower())
            ahead = (wd - base.weekday()) % 7
            cand = _at(base + timedelta(days=ahead), hm)
            if lead == "next" or (ahead == 0 and cand.timestamp() < now):
                cand = cand + timedelta(days=7)
            elif ahead == 0 and lead not in ("this", "on", "by", "is", "are", "'s", "’s", "due"):
                cand = cand + timedelta(days=7)
            target = cand
            break
    if target is None and re.search(r"\bnext\s+(week|month)\b", low):
        target = _at(base + timedelta(days=7 if "week" in low else 30), hm)
    if target is None and hm is not None and re.search(r"\b(at|by)\s+\d", low) and _FUTURE_CUE.search(text) \
            and not _PAST_CUE.search(text):
        cand = _at(base, hm)                               # "meeting at 5pm": the next 5pm
        target = cand if cand.timestamp() > now else cand + timedelta(days=1)
    if target is None:
        return None
    ts = target.timestamp()
    return ts if ts >= now - HOUR else None


def _numeric_date(text: str, m, hm, base: datetime) -> Optional[datetime]:
    """d/m(/y) or m/d(/y): dateutil when installed (day-first only when unambiguous), else a plain reading."""
    a, b = int(m.group(1)), int(m.group(2))
    year_s = m.group(3)
    if a > 12 and b <= 12:
        day, month = a, b
    elif b > 12 and a <= 12:
        day, month = b, a
    elif a <= 12 and b <= 12:
        day, month = b, a                                   # ambiguous: read as month/day (US) like dateutil does
    else:
        return None
    if _dateutil_parser is not None:
        try:
            parsed = _dateutil_parser.parse(f"{month}/{day}" + (f"/{year_s}" if year_s else ""),
                                            default=base.replace(hour=0, minute=0, second=0, microsecond=0))
            year, month, day = parsed.year, parsed.month, parsed.day
        except (ValueError, OverflowError):
            return None
    else:
        year = int(year_s) + (2000 if year_s and len(year_s) == 2 else 0) if year_s else base.year
    try:
        cand = _at(datetime(year, month, day), hm)
    except ValueError:
        return None
    if not year_s and cand.timestamp() < base.timestamp() - 86400:
        try:
            cand = _at(datetime(year + 1, month, day), hm)
        except ValueError:
            return None
    return cand


def when_phrase(event_time: float, now: float) -> str:
    """Event timing in words, no digits: 'very soon', 'later today', 'tomorrow', 'in a few days', 'next week'."""
    hours = (event_time - now) / HOUR
    if hours < 0:
        return "just now"
    if hours < 2:
        return "very soon"
    d_now, d_ev = datetime.fromtimestamp(now).date(), datetime.fromtimestamp(event_time).date()
    days = (d_ev - d_now).days
    if days <= 0:
        return "later today"
    if days == 1:
        return "tomorrow"
    if days == 2:
        return "the day after tomorrow"
    if days <= 5:
        return "in a few days"
    if days <= 10:
        return "next week"
    return "coming up in a while"


# ---------------------------------------------------------------------------------------------
# anticipatory concern
# ---------------------------------------------------------------------------------------------

_ACK = re.compile(r"\b(i\s+know|i\s+remember|i'?m\s+aware|got\s+it|noted|thanks?\s+for\s+(the\s+)?remind\w*|thank\s+you\s+for\s+(the\s+)?remind\w*|"
                  r"yes[, ]+(i\s+know|i\s+have|it'?s|that'?s)|already\s+(know|got|planned|booked|sorted|handled)|"
                  r"don'?t\s+worry|all\s+set|under\s+control|i'?ve\s+got\s+(it|this)|i\s+have\s+it\s+covered)\b", re.I)
_STOPPING = re.compile(r"\b(stop|quit|don'?t)\s+(reminding|mentioning|bringing)\b|\bstop\s+asking\b|\benough\b", re.I)


class Anticipation:
    """
    Reads upcoming, relevant traces from the plastic memory and turns them into (a) a capped rise of the
    body's arousal and (b) a felt concern in words, with rate-limited, acknowledgement-aware mentions.

        ant = Anticipation(memory=lambda: hook.memory, body=body)
        ant.update()                       # on the scheduler's tick: sets the body's anticipation
        ant.concern_lines(claim=True)      # for the prompt: ["You feel a growing concern about ..."]
        ant.note_user_turn("yes I know")   # the person acknowledged: the concern settles

    Mentions: an item is offered for mention only when its concern is above `mention_threshold`, at most
    `max_mentions` times in its life, at least `per_trace_gap_s` apart, and at least `min_gap_s` after the
    last mention of anything. Acknowledgement multiplies its concern down (it recovers slowly with
    `ack_tau_h`), and asking Kaki to stop silences it entirely.
    """

    def __init__(self, memory: Callable[[], object], body=None, clock: Callable[[], float] = time.time,
                 min_gap_s: float = 4 * HOUR, per_trace_gap_s: float = 12 * HOUR, max_mentions: int = 3,
                 mention_threshold: float = 0.25, concern_threshold: float = 0.12, ack_floor: float = 0.2,
                 ack_tau_h: float = 12.0, horizon_h: float = 24 * 14):
        self.memory, self.body, self.clock = memory, body, clock
        self.min_gap_s, self.per_trace_gap_s, self.max_mentions = min_gap_s, per_trace_gap_s, max_mentions
        self.mention_threshold, self.concern_threshold = mention_threshold, concern_threshold
        self.ack_floor, self.ack_tau_h, self.horizon_h = ack_floor, ack_tau_h, horizon_h
        self.items: List[dict] = []
        self.level = 0.0
        self.last_shown: Optional[Tuple[str, float]] = None      # (trace id, time) of the latest mention
        self.listeners: List[Callable[[dict], None]] = []

    # ---- state ----
    def _mem(self):
        mem = self.memory() if callable(self.memory) else self.memory
        return getattr(mem, "memory", mem)

    def effective_concern(self, tr, now: float) -> float:
        """goal_relevance x urgency, softened after an acknowledgement (recovering over ack_tau_h)."""
        c = float(tr.goal_relevance) * urgency(tr.event_time, now)
        if getattr(tr, "acked", 0.0):
            hours = max(0.0, now - tr.acked) / HOUR
            c *= 1.0 - (1.0 - self.ack_floor) * math.exp(-hours / max(1e-6, self.ack_tau_h))
        if getattr(tr, "silenced", False):
            c = 0.0
        return c

    def update(self, now: Optional[float] = None) -> dict:
        """Recompute the picture and set the body's anticipation (arousal rise). Cheap; call on every tick."""
        now = self.clock() if now is None else now
        mem = self._mem()
        items = []
        if mem is not None and hasattr(mem, "upcoming"):
            for tr in mem.upcoming(now, self.horizon_h):
                if tr.event_time < now - 0.25 * HOUR:
                    continue                                   # it has happened: no more worry about it
                c = self.effective_concern(tr, now)
                if c >= self.concern_threshold:
                    items.append({"id": tr.id, "text": tr.text, "event_time": tr.event_time, "concern": c,
                                  "trace": tr})
        items.sort(key=lambda i: -i["concern"])
        self.items = items
        calm = 1.0
        for i in items:
            calm *= 1.0 - min(1.0, i["concern"])
        self.level = 1.0 - calm                                # soft union: several worries add up, never past 1
        if self.body is not None and hasattr(self.body, "anticipate"):
            try:
                self.body.anticipate(self.level)
            except Exception as e:
                print(f"[Anticipation] body update failed: {e!r}")
        return {"level": self.level, "items": len(items)}

    # ---- words ----
    def _may_mention(self, item: dict, now: float, mem) -> bool:
        tr = item["trace"]
        if item["concern"] < self.mention_threshold or tr.mentions >= self.max_mentions:
            return False
        if now - tr.last_mention < self.per_trace_gap_s:
            return False
        last_any = max([t.last_mention for t in getattr(mem, "traces", [])] + [0.0])
        return now - last_any >= self.min_gap_s

    def concern_lines(self, claim: bool = False, now: Optional[float] = None) -> List[str]:
        """The felt concern, in words (no numbers). With claim=True one item may be offered for a gentle
        mention; that counts against the rate limits, so call it only when building a reply's prompt."""
        now = self.clock() if now is None else now
        mem = self._mem()
        if not self.items:
            return []
        lines = []
        for k, item in enumerate(self.items[:2]):
            when = when_phrase(item["event_time"], now)
            what = item["text"].strip().rstrip(".")
            strong = item["concern"] >= 0.5
            line = (f"You feel {'a growing' if strong else 'a quiet'} concern for them: something is coming up "
                    f"{when} ({what}). You care how it goes for them; this is about their wellbeing, not yours.")
            if claim and k == 0 and mem is not None and self._may_mention(item, now, mem):
                with_lock = getattr(mem, "_lock", None)
                tr = item["trace"]
                if with_lock is not None:
                    with with_lock:
                        tr.mentions += 1
                        tr.last_mention = now
                else:
                    tr.mentions += 1
                    tr.last_mention = now
                getattr(mem, "_save_if_auto", lambda: None)()
                self.last_shown = (tr.id, now)
                line += (" If it fits the conversation, mention it once, gently, and then let it go; "
                         "don't bring it up again unless they do.")
                for cb in list(self.listeners):
                    try:
                        cb({"type": "mention", "id": tr.id, "text": tr.text, "at": now})
                    except Exception as e:
                        print(f"[Anticipation] listener failed: {e!r}")
            lines.append(line)
        return lines

    # ---- the person's reaction ----
    def note_user_turn(self, text: str, now: Optional[float] = None) -> Optional[str]:
        """Acknowledgement ("yes I know", "got it") shortly after a mention settles that concern; asking
        Kaki to stop silences it. -> id of the affected trace, if any."""
        now = self.clock() if now is None else now
        if self.last_shown is None or now - self.last_shown[1] > 2 * HOUR:
            return None
        tid = self.last_shown[0]
        mem = self._mem()
        tr = mem.get(tid) if mem is not None and hasattr(mem, "get") else None
        if tr is None:
            return None
        if _STOPPING.search(text or ""):
            tr.silenced = True
        elif _ACK.search(text or ""):
            tr.acked = now
        else:
            return None
        getattr(mem, "_save_if_auto", lambda: None)()
        self.last_shown = None
        return tid
