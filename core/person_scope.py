"""
One person's isolated state: everything Kaki remembers or feels about a caller who is not the owner.

A PersonScope owns its own instance of every store, rooted in data/people/<person_id>/:

    plastic_memory.npz        emotion-gated memory (traces, upcoming events, mentions, acknowledgements)
    reminders.json            this person's reminders only
    relationship.json         the bond (trust, closeness, friction) and its journal
    self_model.json           the self-model's model of THIS person: which kinds of help land with them
    (in memory)               the memory pyramid, the anticipation of their appointments, a mood per
                              conversation when mood is reset

Isolation is structural, not a filter: retrieval, consolidation, merging, dreaming and anticipation all
run over this scope's instances, so there is no shared pool a bug could leak from. The memory file also
records its owner and refuses to load under another person's id.

What a scope never touches: Kaki's own drives and constitution (global), the owner's memory, the
owner's reminders and calendar, and (when mood is reset per conversation) her global body.
"""

import json
import os
import threading
import time
from collections import OrderedDict, deque
from typing import Optional

MAX_CONVERSATIONS = 32          # per-conversation moods kept per person
SELF_MODEL_SAVE_S = 60.0


class PersonScope:
    def __init__(self, person, root: str, engine=None):
        self.person, self.root, self.engine = person, root, engine
        self._lock = threading.RLock()
        self._memory = None
        self._memory_built = False
        self._reminders = None
        self._ledger = None
        self._self_model = None
        self._anticipation = None
        self._pyramid = None
        self._saved_self_model = 0.0
        self.closed = False
        # The episode state the inner life keeps per person (what they last got help with, the cost of
        # the reply being written): see core/inner_life.py. Never shared between people.
        from core.self_model import Episode
        self.episode = Episode()
        self.notifications = deque(maxlen=50)
        self._moods: "OrderedDict[str, tuple]" = OrderedDict()
        self._history: "OrderedDict[str, list]" = OrderedDict()
        os.makedirs(root, exist_ok=True)

    # ------------------------------------------------------------------ stores
    @property
    def memory(self):
        """This person's EmotionGatedMemory, or None when the feature is turned off in Settings."""
        with self._lock:
            if self._memory_built:
                return self._memory
            cfg = self.engine.settings.memory_config() if self.engine is not None else None
            if cfg is not None and not cfg["emotion_gated"]:
                self._memory_built = True
                return None
            from memory.plastic_memory import (ContradictionResolver, EmotionGatedMemory, PlasticConfig,
                                               PlasticMemory)
            capacity = cfg["capacity"] if cfg else 2000
            pm = PlasticMemory(os.path.join(self.root, "plastic_memory.npz"), PlasticConfig(capacity=capacity),
                               owner=self.person.id)
            if cfg is not None:
                pm.resolver = ContradictionResolver(self.engine.helper_llm, cfg["resolver_interval_seconds"],
                                                    cfg["resolver_per_hour"])
            # affect is always passed explicitly per turn (this person's conversation mood), and the hook
            # has no body: a caller's memories never feed Kaki's global arousal or mood.
            self._memory = EmotionGatedMemory(pm, affect=None, appraise=None, body=None, pyramid=self.pyramid)
            self._memory_built = True
            return self._memory

    @property
    def reminders(self):
        with self._lock:
            if self._reminders is None:
                from tools.reminders import ReminderStore
                self._reminders = ReminderStore(os.path.join(self.root, "reminders.json"))
            return self._reminders

    @property
    def ledger(self):
        with self._lock:
            if self._ledger is None:
                from emotion.relationship_ledger import RelationshipLedger
                helper = self.engine.helper_llm() if self.engine is not None else None
                self._ledger = RelationshipLedger("relationship", helper, storage_dir=self.root)
            return self._ledger

    @property
    def self_model(self):
        """The self-model's model of this person: purpose priorities refined only from their feedback."""
        with self._lock:
            if self._self_model is None:
                from core.self_model import SelfModel
                sm = SelfModel()
                try:
                    with open(os.path.join(self.root, "self_model.json"), "r", encoding="utf-8") as f:
                        sm.load(json.load(f))
                except (OSError, ValueError):
                    pass
                self._self_model = sm
            return self._self_model

    @property
    def anticipation(self):
        """Concern for THIS person's upcoming events. No body: their appointments never move Kaki's arousal."""
        with self._lock:
            if self._anticipation is None:
                from emotion.anticipation import Anticipation
                self._anticipation = Anticipation(lambda: self.memory, body=None)
            return self._anticipation

    @property
    def pyramid(self):
        with self._lock:
            if self._pyramid is None:
                from memory.memory_pyramid import MemoryGraph
                self._pyramid = MemoryGraph(person_id=self.person.id)
            return self._pyramid

    # ------------------------------------------------------------------ mood
    def mood(self, session_id: str, mode: str):
        """-> (body, mind) for this conversation when mood is reset per conversation, else (None, None):
        the caller then shares Kaki's global mood. A conversation's body starts at the calm baseline and
        is forgotten with the conversation; it is never saved."""
        if mode != "reset_per_conversation":
            return None, None
        with self._lock:
            pair = self._moods.get(session_id)
            if pair is None:
                from emotion.emotional_mind import EmotionalMind, Personality
                from emotion.simulated_body import SimulatedBody
                body = SimulatedBody(state_file=None)
                pair = self._moods[session_id] = (body, EmotionalMind(body, Personality()))
                while len(self._moods) > MAX_CONVERSATIONS:
                    self._moods.popitem(last=False)
            else:
                self._moods.move_to_end(session_id)
            return pair

    def affect(self, session_id: str, mode: str) -> dict:
        body, _ = self.mood(session_id, mode)
        if body is not None:
            return body.get_affect()
        return self.engine._affect() if self.engine is not None else {}

    # ------------------------------------------------------------------ a turn's learning
    def history(self, session_id: str) -> str:
        with self._lock:
            return "\n".join(self._history.get(session_id, ()))

    def learn_turn(self, user_text: str, reply: str, session_id: str, mode: str):
        """
        After a reply: remember the moment (off the caller's thread) with this conversation's affect,
        and move the bond. Returns the memory future, or None. Appraisal (opt-in, a helper-LLM call)
        also moves this conversation's mood; without it the bond and the mood move only through the
        drives' feedback signals (thanks, corrections) in InnerLife.after_turn.
        """
        with self._lock:
            hist = self._history.setdefault(session_id, [])
            hist.append(f"User: {user_text}")
            if reply:
                hist.append(f"Kaki: {reply}")
            del hist[:-20]
            self._history.move_to_end(session_id)
            while len(self._history) > MAX_CONVERSATIONS:
                self._history.popitem(last=False)
        hook = self.memory
        affect = self.affect(session_id, mode)
        emotions = self._appraise(user_text, session_id, mode)
        if emotions:
            try:
                self.ledger.process_interaction(emotions, self.history(session_id))
            except Exception as e:
                print(f"[People] relationship update for {self.person.log_id} failed: {e!r}")
        if hook is None or not (user_text or "").strip():
            return None
        return hook.observe_later(user_text, reply=reply, affect=affect, emotions=emotions)

    def _appraise(self, text: str, session_id: str, mode: str):
        eng = self.engine
        if eng is None or not eng.settings.memory_config().get("appraise"):
            return None
        helper = eng.helper_llm()
        if helper is None:
            return None
        try:
            from emotion.appraisal_engine import AppraisalEngine
            from emotion.emotional_mind import Stimulus
            emotions, _ = AppraisalEngine(helper, priorities=lambda: self.self_model.priorities).evaluate_input(text)
            _, mind = self.mood(session_id, mode)
            if mind is None:
                eng._affect()
                mind = eng._mind
            mind.recall_memory(Stimulus(emotions))
            return emotions
        except Exception as e:
            print(f"[People] appraisal for {self.person.log_id} failed: {e!r}")
            return None

    # ------------------------------------------------------------------ tools
    def tool_registry(self, source, allowed):
        """
        The only tools this person's turns may use: reminders bound to THEIR store, plus any other tool
        the operator explicitly allowed for callers (KAKI_PEOPLE_TOOLS). Everything else (calendar, smart
        home, MQTT, ROS 2, MCP, code) acts on the owner's world and is not offered. Tools that need
        approval are refused outright: there is nobody at the owner's console to approve for a caller.
        """
        from tools import reminders
        from tools.registry import ToolRegistry
        reg = ToolRegistry()
        allowed = set(allowed or ())
        for t in reminders.make_tools(lambda: self.reminders):
            if t.name in allowed:
                reg.register(t)
        for t in (source.tools() if source is not None else ()):
            # Skills (core/skills.py) are the owner's own tools: never offered to a caller, whatever the operator allows.
            if t.name in allowed and t.name not in reg and t.source not in ("reminders", "skill", "skills"):
                reg.register(t)
        return reg

    # ------------------------------------------------------------------ reminders
    def collect_due(self, now: Optional[float] = None) -> int:
        fired = self.reminders.pop_due(now) if os.path.isfile(self.reminders.path) else []
        for r in fired:
            self.notifications.append({"type": "reminder", "id": r["id"], "text": r["text"], "due": r["due"],
                                       "at": time.time()})
        return len(fired)

    def take_notifications(self) -> list:
        self.collect_due()
        out = list(self.notifications)
        self.notifications.clear()
        return out

    # ------------------------------------------------------------------ saving and closing
    def maybe_save(self, now: Optional[float] = None):
        now = time.time() if now is None else now
        if now - self._saved_self_model >= SELF_MODEL_SAVE_S:
            self.save_self_model(now)

    def save_self_model(self, now: Optional[float] = None):
        if self._self_model is None or self.closed:
            return
        self._saved_self_model = time.time() if now is None else now
        path = os.path.join(self.root, "self_model.json")
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._self_model.to_dict(), f)
            os.replace(tmp, path)
        except OSError as e:
            print(f"[People] couldn't save the self-model of {self.person.log_id}: {e!r}")

    def close(self):
        """Flush and save everything, then stop. The data stays on disk."""
        with self._lock:
            if self.closed:
                return
        hook = self._memory
        if hook is not None:
            hook.flush()
            hook.memory.save()
            hook._pool.shutdown(wait=True)
        self.save_self_model()
        if self._ledger is not None:
            self._ledger.save()
        self.closed = True

    def discard(self):
        """Stop without saving anything (the person is being erased): no write may land after this."""
        with self._lock:
            self.closed = True
            hook = self._memory
        if hook is not None:
            try:
                hook.flush()
            except Exception:
                pass
            hook.memory.autosave = False
            hook.memory.path = None
            hook._pool.shutdown(wait=True)
        if self._reminders is not None:
            self._reminders._save = lambda: None
        self._ledger = None
        self.notifications.clear()
