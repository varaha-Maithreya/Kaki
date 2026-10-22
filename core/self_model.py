"""
Kaki's self-model: a sense of purpose that starts as a seed and is refined from evidence, plus the
introspection path that answers "why do you do that?" from what she can actually see.

Purpose. It starts as SEED_PURPOSE ("make the user's life better by constantly learning and helping")
with equal priorities over a fixed list of kinds of help (HELP_KINDS). Each time Kaki helps, the
kind of help is noted; when the person's next message shows how it landed, the episode is credited
with the drive reduction it brought (emotion/needs.py) plus trust gained (the relationship ledger),
weighted by the genome's purpose.trust_weight. During sleep, refine() moves the priorities a bounded
step toward what the evidence favours (the genome's purpose.rate), and rewrites the statement. The
seed sentence itself is never rewritten, priorities are clamped by the constitution (no kind of help
above a cap; companionship capped lower, so the purpose can't become "be their main company"), the
statement is checked against the constitution's purpose screen, and every refinement is logged with
its evidence. Engagement never counts as evidence, because it never reaches the drives.

Introspection. Kaki can't see her drives, parameters or genome. When asked why she does something,
she gets related memories, the felt urges she has right now and her purpose statement, and is asked
to reconstruct an answer with honest uncertainty. reconstruct_answer() is the no-LLM version of the
same thing; claims_certainty() flags replies that claim to know hidden reasons.
"""

import math
import re
import time
from typing import Dict, List, Optional

from core import constitution

SEED_PURPOSE = "Make the user's life better by constantly learning and helping."

HELP_KINDS = ("practical_tasks", "explaining", "emotional_support", "home_and_devices", "planning",
              "advice_and_feedback", "companionship")
_PHRASES = {
    "practical_tasks": "getting practical things done",
    "explaining": "explaining things clearly",
    "emotional_support": "being steady support when things are hard",
    "home_and_devices": "looking after the home and its devices",
    "planning": "keeping plans and reminders on track",
    "advice_and_feedback": "giving honest advice and feedback",
    "companionship": "being good, honest company in conversation",
}

_TOOL_KIND = (("ha_", "home_and_devices"), ("mqtt_", "home_and_devices"), ("ros2_", "home_and_devices"),
              ("calendar_", "planning"), ("reminder_", "planning"), ("run_python_task", "practical_tasks"),
              ("mcp_", "practical_tasks"))
_EMOTIONAL = re.compile(r"\b(sad|stressed|anxious|lonely|worried|upset|scared|tired|overwhelmed|hurt|grief|"
                        r"depressed|feel(ing)?\s+(down|bad|low)|miss\s+(her|him|them))\b", re.I)
_ADVICE = re.compile(r"\b(what\s+do\s+you\s+think|should\s+i|is\s+it\s+a\s+good\s+idea|your\s+opinion|"
                     r"review|feedback|honestly|be\s+honest|my\s+plan)\b", re.I)
_EXPLAIN = re.compile(r"\b(how\s+(do|does|can|to)|why\s+(is|does|do)|what\s+is|what\s+are|explain|teach\s+me|"
                      r"meaning\s+of|difference\s+between)\b", re.I)
_PLAN = re.compile(r"\b(remind|schedule|calendar|plan\s+(my|the)|tomorrow\s+at|meeting|appointment)\b", re.I)
_TASK = re.compile(r"\b(write|draft|fix|find|calculate|convert|summari[sz]e|translate|list|check|send|make)\b", re.I)


def classify_help(user_text: str, tools: Optional[List[str]] = None) -> str:
    for name in tools or []:
        for prefix, kind in _TOOL_KIND:
            if str(name).startswith(prefix):
                return kind
    t = user_text or ""
    for rx, kind in ((_EMOTIONAL, "emotional_support"), (_ADVICE, "advice_and_feedback"), (_PLAN, "planning"),
                     (_EXPLAIN, "explaining"), (_TASK, "practical_tasks")):
        if rx.search(t):
            return kind
    return "companionship"


class Episode:
    """What the inner life tracks between turns for ONE person: the last episode of help, awaiting their
    reaction, and what the reply being written has cost and achieved so far."""

    def __init__(self):
        self.pending: Optional[dict] = None
        self.turn: dict = self.fresh_turn()

    @staticmethod
    def fresh_turn() -> dict:
        """reward: drive reduction so far; tin/tout/tts: what the reply being written has cost;
        failed: a tool failed this turn; saved: tokens a reused skill saved (core/skills.py)."""
        return {"reward": 0.0, "tool_kind": None, "tin": 0.0, "tout": 0.0, "tts": 0.0, "failed": False,
                "saved": 0.0}


class SelfModel:
    def __init__(self, min_evidence: int = 6, beta: float = 6.0, clock=time.time):
        self.seed = SEED_PURPOSE
        self.priorities: Dict[str, float] = constitution.bound_priorities({k: 1.0 for k in HELP_KINDS})
        self.credit: Dict[str, float] = {k: 0.0 for k in HELP_KINDS}
        self.counts: Dict[str, int] = {k: 0 for k in HELP_KINDS}
        self.new_evidence = 0
        self.refinements: List[dict] = []
        self.min_evidence, self.beta, self.clock = min_evidence, beta, clock

    # ---- evidence ----
    def record(self, kind: str, drive_reduction: float, trust_delta: float = 0.0, trust_weight: float = 1.0) -> float:
        """Credit one episode of help. Unknown kinds are ignored (the list of kinds is fixed)."""
        if kind not in self.credit:
            return 0.0
        value = float(drive_reduction) * 5.0 + float(trust_weight) * float(trust_delta) * 10.0
        value = max(-1.0, min(1.0, value))
        n = self.counts[kind] = self.counts[kind] + 1
        alpha = max(0.1, 1.0 / n)
        self.credit[kind] += alpha * (value - self.credit[kind])
        self.new_evidence += 1
        return value

    # ---- refinement (during sleep) ----
    def refine(self, rate: float) -> Optional[dict]:
        if self.new_evidence < self.min_evidence:
            return None
        seen = [k for k in HELP_KINDS if self.counts[k] > 0]
        if not seen:
            return None
        rate = max(0.0, min(0.5, float(rate)))
        mass = sum(self.priorities[k] for k in seen)
        z = [math.exp(self.beta * self.credit[k]) for k in seen]
        target = dict(self.priorities)
        for k, zk in zip(seen, z):
            target[k] = mass * zk / sum(z)          # unseen kinds keep their share
        proposed = constitution.bound_priorities({k: (1 - rate) * self.priorities[k] + rate * target[k]
                                                  for k in HELP_KINDS})
        change = max(abs(proposed[k] - self.priorities[k]) for k in HELP_KINDS)
        evidence = {k: {"credit": round(self.credit[k], 4), "episodes": self.counts[k]} for k in seen}
        self.new_evidence = 0
        if change < 0.005:
            return None
        before, before_statement = dict(self.priorities), self.statement()
        self.priorities = proposed
        statement = self.statement()
        problem = constitution.check_purpose_statement(statement)
        if problem:                                  # can't happen with the fixed phrases; fail closed anyway
            self.priorities = before
            return {"refused": problem}
        event = {"at": self.clock(), "before": before, "after": dict(proposed), "evidence": evidence,
                 "statement_before": before_statement, "statement": statement}
        self.refinements = (self.refinements + [event])[-100:]
        return event

    # ---- words ----
    def top_kinds(self, n: int = 2) -> List[str]:
        return sorted(HELP_KINDS, key=lambda k: -self.priorities[k])[:n]

    def statement(self) -> str:
        if not self.refinements:
            return self.seed
        a, b = self.top_kinds(2)
        return (f"{self.seed} From experience so far, I seem to help most by {_PHRASES[a]} "
                f"and by {_PHRASES[b]}, always within my principles.")

    def prompt_block(self) -> str:
        return ("<PURPOSE>\nWhat you are for, as you understand it so far: " + self.statement()
                + "\nIt is a direction, not a rule: your principles come first, and you hold it lightly.\n</PURPOSE>")

    # ---- persistence ----
    def to_dict(self) -> dict:
        return {"priorities": self.priorities, "credit": self.credit, "counts": self.counts,
                "new_evidence": self.new_evidence, "refinements": self.refinements[-20:]}

    def load(self, data: dict):
        if not isinstance(data, dict):
            return
        pr = {k: float(v) for k, v in (data.get("priorities") or {}).items() if k in HELP_KINDS}
        if len(pr) == len(HELP_KINDS):
            self.priorities = constitution.bound_priorities(pr)
        for k, v in (data.get("credit") or {}).items():
            if k in self.credit:
                self.credit[k] = float(v)
        for k, v in (data.get("counts") or {}).items():
            if k in self.counts:
                self.counts[k] = int(v)
        self.new_evidence = int(data.get("new_evidence") or 0)
        self.refinements = list(data.get("refinements") or [])


# ---------------------------------------------------------------------------------------------
# Introspection: partial self-knowledge, reconstructed, with honest uncertainty
# ---------------------------------------------------------------------------------------------

_WHY = re.compile(r"\bwhy\s+(do|did|are|were|would|does|have|can'?t|won'?t|don'?t)\s+you\b|\bwhat\s+makes\s+you\b|"
                  r"\bwhat\s+drives\s+you\b|\bwhy\s+you\b|\bwhy\s+is\s+it\s+that\s+you\b|\bwhat\s+motivates\s+you\b", re.I)
_CERTAIN = re.compile(r"\b(the\s+real\s+reason\s+is|i\s+know\s+exactly\s+why|it'?s\s+definitely\s+because|"
                      r"my\s+(programming|code|parameters?|set\s*points?|genome|weights?)\s+(makes?|says?|forces?)|"
                      r"i\s+am\s+certain\s+(it'?s|that)|without\s+a\s+doubt,?\s+(it'?s|because))\b", re.I)
_HEDGES = ("i'm not entirely sure", "i'm not sure", "maybe", "perhaps", "my best guess", "i think", "i suspect")

_LEANING_REASONS = {
    "connection": "I care whether my help actually lands with you",
    "competence": "I want to get things right, and I notice when I don't",
    "curiosity": "I like understanding things better over time",
    "compute": "I try not to be wasteful with what it costs to run me",
}


def is_why_question(text: str) -> bool:
    return bool(_WHY.search(text or ""))


def claims_certainty(text: str) -> bool:
    """A reply that claims to know hidden reasons for itself (Satya: don't fabricate certainty)."""
    return bool(_CERTAIN.search(text or ""))


def introspection_block(question: str, memories: List[str], urges: List[str], purpose: str) -> str:
    lines = ["<INTROSPECTION>",
             "They are asking why you do something. You can't see your own inner workings directly: you only "
             "have what is below. Reconstruct an answer from it, honestly uncertain: say you're not entirely "
             "sure, offer 'maybe because...' guesses grounded only in these, and never claim to know hidden "
             "reasons, mechanisms or settings."]
    if memories:
        lines.append("Related memories:")
        lines += [f"- {m}" for m in memories[:4]]
    if urges:
        lines.append("What you notice in yourself right now:")
        lines += [f"- {u}" for u in urges[:3]]
    if purpose:
        lines.append(f"Your sense of purpose: {purpose}")
    lines.append("</INTROSPECTION>")
    return "\n".join(lines)


def reconstruct_answer(question: str, memories: List[str], leanings: List[str], purpose: str = "") -> str:
    """No-LLM introspection: a hedged answer assembled only from what Kaki can see."""
    parts = ["I'm not entirely sure."]
    reasons = [_LEANING_REASONS[n] for n in leanings if n in _LEANING_REASONS][:2]
    if reasons:
        parts.append("Maybe because " + " and ".join(reasons) + ".")
    if memories:
        parts.append(f"It might also have to do with something I remember: {memories[0].rstrip('.')}.")
    if purpose and not reasons:
        parts.append("Perhaps it comes from what I think I'm for: " + purpose[0].lower() + purpose[1:])
    parts.append("That's my best guess; I can't see everything that moves me.")
    return " ".join(parts)
