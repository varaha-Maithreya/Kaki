"""
Appraisal: how a message should land, and how much it matters.

    engine = AppraisalEngine(llm_client)
    emotions, entities = engine.evaluate_input(text)       # the original interface (unchanged)
    ap = engine.appraise(text)                             # richer: also goal_relevance and event_time

Besides the emotions, appraisal (Scherer / Lazarus style) judges two general dimensions:

    goal_relevance  0..1   how much this matters to the person's goals and wellbeing, whatever its tone
    event_time      ISO datetime or None   when something that will happen is expected to happen

They let memory treat "my visa appointment is on the 14th", said flatly amid chit-chat, as important
(emotion/anticipation.py, memory/plastic_memory.py). When no LLM is available (or it fails) a cheap
parser finds the time and relevance defaults to 0.5 when a future time is present, else 0. A calendar
event is appraised through the same method with its known start time, so calendars are not a separate
system. The relevance is nudged by the purpose model's priorities (core/self_model.py): help the
person's own priorities favour counts a little more.
"""

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

from emotion.anticipation import DEFAULT_RELEVANCE, parse_event_time

EMOTION_KEYS = ("joy", "sadness", "fear", "anger", "affection", "surprise")


def _zero_emotions() -> Dict[str, float]:
    return {k: 0.0 for k in EMOTION_KEYS}


@dataclass
class Appraisal:
    emotions: Dict[str, float] = field(default_factory=_zero_emotions)
    entities: List[str] = field(default_factory=list)
    goal_relevance: float = 0.0
    event_time: Optional[str] = None          # ISO 8601, local time unless it carries an offset

    def as_tuple(self) -> Tuple[Dict[str, float], List[str]]:
        return self.emotions, self.entities

    @property
    def event_epoch(self) -> Optional[float]:
        if not self.event_time:
            return None
        try:
            return datetime.fromisoformat(str(self.event_time).replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).replace(microsecond=0).isoformat()


def _clip01(x) -> float:
    try:
        return min(1.0, max(0.0, float(x)))
    except (TypeError, ValueError):
        return 0.0


def fallback_appraisal(text: str, now: Optional[float] = None, event_epoch: Optional[float] = None) -> Appraisal:
    """No LLM: zero emotions, the parser's time (or the known one), relevance 0.5 if a future time is present."""
    now = time.time() if now is None else now
    ts = event_epoch if event_epoch is not None else parse_event_time(text, now)
    if ts is None or ts < now - 3600:
        return Appraisal()
    return Appraisal(goal_relevance=DEFAULT_RELEVANCE, event_time=_iso(ts))


class AppraisalEngine:
    def __init__(self, llm_client, priorities: Optional[Callable[[], Dict[str, float]]] = None):
        # A lightweight LLM client used purely for fast classification
        self.llm = llm_client
        # Optional callable -> {kind of help: priority} (SelfModel.priorities) that nudges goal_relevance.
        self.priorities = priorities

    SYSTEM_PROMPT = """
        Analyze the following user message. How should the receiver feel, what are the core entities discussed,
        how much does it matter to the user's goals and wellbeing, and does it refer to a future event?
        Output ONLY a JSON object with these exact keys, using floats from 0.0 to 1.0 for emotions and goal_relevance:
        {
            "emotions": {"joy": 0.0, "sadness": 0.0, "fear": 0.0, "anger": 0.0, "affection": 0.0, "surprise": 0.0},
            "entities": ["list", "of", "noun", "entities"],
            "goal_relevance": 0.0,
            "event_time": null
        }
        goal_relevance: 0 for chit-chat; high for anything with consequences for the user (appointments, deadlines,
        bills, medicines, travel or visa dates, commitments) even when the tone is flat and unemotional.
        event_time: the ISO 8601 local date-time when a future event will happen, or null if there is none.
        The current local date and time is {now}.
        """

    def appraise(self, user_text: str, now: Optional[float] = None, event_time: Optional[float] = None,
                 use_llm: bool = True) -> Appraisal:
        """
        The full appraisal. `event_time` (epoch seconds) is a time the caller already knows (a calendar
        event); then the LLM is skipped and the same relevance rule applies (default 0.5).
        """
        now = time.time() if now is None else now
        text = str(user_text or "")
        if event_time is not None or not use_llm or self.llm is None:
            ap = fallback_appraisal(text, now, event_time)
            return self._nudge(ap, text)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT.replace("{now}", datetime.fromtimestamp(now).strftime("%A %Y-%m-%d %H:%M"))},
            {"role": "user", "content": text},
        ]
        try:
            response = self.llm.chat(messages)
            raw_json = response.get("content", "{}").strip()
            # Remove markdown formatting if the model wrapped it
            if raw_json.startswith("```json"):
                raw_json = raw_json[7:]
            if raw_json.startswith("```"):
                raw_json = raw_json[3:]
            if raw_json.endswith("```"):
                raw_json = raw_json[:-3]
            data = json.loads(raw_json.strip())
            emotions = data.get("emotions", _zero_emotions())
            entities = data.get("entities", [])
        except Exception as e:
            print(f"[AppraisalEngine] Error evaluating input: {e}")
            return self._nudge(fallback_appraisal(text, now), text)
        ap = Appraisal(emotions=emotions, entities=entities)
        # Time: the model's, when it is a valid future ISO time; else the cheap parser's.
        ts = None
        raw_time = data.get("event_time")
        if raw_time:
            try:
                ts = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00")).timestamp()
            except ValueError:
                ts = None
        if ts is None:
            ts = parse_event_time(text, now)
        if ts is not None and ts >= now - 3600:
            ap.event_time = _iso(ts)
        relevance = data.get("goal_relevance")
        ap.goal_relevance = _clip01(relevance) if relevance is not None else (DEFAULT_RELEVANCE if ap.event_time else 0.0)
        return self._nudge(ap, text)

    def evaluate_input(self, user_text: str) -> Tuple[Dict[str, float], List[str]]:
        """Asks an LLM to score the emotional impact and extract entities (backward-compatible interface)."""
        return self.appraise(user_text).as_tuple()

    def _nudge(self, ap: Appraisal, text: str) -> Appraisal:
        """Relevance follows the purpose model a little: help kinds the person's own evidence favours count more."""
        if self.priorities is None or ap.goal_relevance <= 0:
            return ap
        try:
            from core.self_model import classify_help
            prios = self.priorities() or {}
            kind = classify_help(text)
            if kind in prios and prios:
                share = float(prios[kind]) * len(prios)            # 1.0 = an average kind
                ap.goal_relevance = _clip01(ap.goal_relevance * min(1.25, max(0.8, share ** 0.5)))
        except Exception as e:
            print(f"[AppraisalEngine] priorities unavailable: {e!r}")
        return ap
