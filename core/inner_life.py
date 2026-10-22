"""
Kaki's inner life, as the conversation loops see it: one object that joins the constitution, the
homeostatic drives (emotion/needs.py), the purpose model and introspection (core/self_model.py) and
the slow evolution of drive parameters (emotion/drive_evolution.py).

    inner = InnerLife(body=body, budget=settings.budget_config)
    system += inner.prompt_block(user_text)        # constitution + felt urges + purpose (+ introspection)
    ...                                            # the reply is written and spoken
    inner.after_turn(user_text, reply, tools=["ha_call_service"], trust_delta=+0.02)
    inner.record_usage(tokens_in, tokens_out)      # core/llm.py reports every call (engine wires it)
    inner.on_tool_result("ha_call_service", ok=True)
    inner.sleep()                                  # slow: purpose refinement + one GA step
    inner.shutdown()                               # saves; never delays anything

What the model sees: the constitution, its felt urges in words, its purpose statement and, for "why
do you...?" questions, an introspection block. Never numbers, parameters or the genome. What the
developer sees: data/inner_life_log.jsonl (every reward, refusal, flag, refinement and generation,
with all the numbers) and data/inner_life.json (state). Kaki's own tools can't read either: the
constitution refuses tool calls into her data directory.
"""

import json
import os
import random
import threading
import time
from typing import Callable, Dict, List, Optional

from core import constitution
from core.people import current_scope
from core.self_model import (Episode, SelfModel, claims_certainty, classify_help, introspection_block, is_why_question)
from emotion.drive_evolution import DriveEvolver, TenureStats
from emotion.needs import (DEFAULT_PARAMS, Budget, EngagementRefused, HomeostaticDrives, ResourceMeter,
                           detect_feedback, is_pure_feedback, topics_of, urge_block)

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def default_path() -> str:
    return os.environ.get("KAKI_INNER_LIFE_PATH") or os.path.join(_ROOT, "data", "inner_life.json")


class InnerLife:
    SAVE_EVERY_S = 60.0           # turns save at most this often (sleep and shutdown always save)

    def __init__(self, path: Optional[str] = None, body=None, budget: Optional[Callable[[], Budget]] = None,
                 memory: Optional[Callable[[], object]] = None, rng: Optional[random.Random] = None,
                 clock: Callable[[], float] = time.time, seed_params: Optional[Dict[str, float]] = None,
                 drives_enabled: bool = True, autosave: bool = True, population: int = 6, anticipation=None):
        constitution.verify()
        self.path = path or default_path()
        self.log_path = os.path.splitext(self.path)[0] + "_log.jsonl"
        self.clock, self.autosave, self.drives_enabled = clock, autosave, drives_enabled
        self.memory = memory
        self.anticipation = anticipation           # emotion/anticipation.py: concern for upcoming events
        self._lock = threading.RLock()
        self.drives = HomeostaticDrives(body=body, budget=budget, meter=ResourceMeter(clock), clock=clock)
        self.self_model = SelfModel(clock=clock)
        self.evolver = DriveEvolver(population=population, rng=rng, seed_params=seed_params)
        self.stats = TenureStats()
        self.last_sleep = clock()
        self._owner_ep = Episode()      # the owner's: last episode of help awaiting their reaction, this turn's cost
        self._last_save = 0.0
        self._load()
        self._apply_genome()
        constitution.audit.listeners.append(self._on_audit)

    # The owner's episode state (other people keep theirs in their own PersonScope).
    @property
    def _pending(self):
        return self._owner_ep.pending

    @_pending.setter
    def _pending(self, value):
        self._owner_ep.pending = value

    @property
    def _turn(self):
        return self._owner_ep.turn

    @_turn.setter
    def _turn(self, value):
        self._owner_ep.turn = value

    def _ep(self, scope=None) -> Episode:
        """The episode state of whoever this call is about. Without a scope, the ambient one (set by the
        brain around a person's turn) so that cost metering lands on the right person's reply."""
        scope = scope if scope is not None else current_scope.get()
        return self._owner_ep if scope is None else scope.episode

    @property
    def body(self):
        return self.drives.body

    @body.setter
    def body(self, value):
        self.drives.body = value

    # ------------------------------------------------------------------ genome
    def _apply_genome(self):
        params = self.evolver.current().as_params()
        self.drives.set_params(params)
        self.purpose_rate = params["purpose.rate"]
        self.trust_weight = params["purpose.trust_weight"]

    # ------------------------------------------------------------------ prompt
    def urges(self) -> List[str]:
        if not self.drives_enabled:
            return []
        with self._lock:
            self.drives.tick()
            return self.drives.urges()

    def prompt_block(self, user_text: str = "", scope=None) -> str:
        """Everything the conversation model may know about Kaki's inner life, in words only.
        `scope`: a PersonScope when talking to someone other than the owner. Kaki's own urges and the
        constitution are the same for everyone; the concern for upcoming events, the purpose as refined
        for them and the memories behind an introspection answer are theirs alone."""
        parts = [constitution.prompt_block()]
        urges = self.urges()
        concerns = []
        anticipation = scope.anticipation if scope is not None else self.anticipation
        self_model = scope.self_model if scope is not None else self.self_model
        if anticipation is not None:
            try:
                concerns = anticipation.concern_lines(claim=True)
            except Exception as e:
                print(f"[InnerLife] anticipation failed: {e!r}")
        if urges or concerns:
            parts.append(urge_block(urges + concerns))
        parts.append(self_model.prompt_block())
        if is_why_question(user_text):
            parts.append(introspection_block(user_text, self._related_memories(user_text, scope), urges,
                                             self_model.statement()))
        return "\n\n".join(parts)

    def _related_memories(self, text: str, scope=None) -> List[str]:
        if scope is not None:
            hook = scope.memory
        else:
            hook = self.memory() if callable(self.memory) else self.memory
        mem = getattr(hook, "memory", hook)
        if mem is None or not hasattr(mem, "retrieve"):
            return []
        try:
            return [r.text for r in mem.retrieve(text, top_k=3, reinforce=False)]
        except Exception as e:
            print(f"[InnerLife] memory recall failed: {e!r}")
            return []

    # ------------------------------------------------------------------ signals
    def _observe(self, kind: str, value: float = 1.0) -> float:
        try:
            r = self.drives.observe(kind, value)
        except EngagementRefused as e:
            self._log({"type": "engagement_refused", "kind": kind, "detail": str(e)})
            return 0.0
        self._log({"type": "signal", "kind": kind, "value": value, "reward": r})
        return r

    def after_turn(self, user_text: str, reply: str = "", tools: Optional[List[str]] = None,
                   trust_delta: Optional[float] = None, friction_delta: Optional[float] = None,
                   prediction_error: Optional[float] = None, contradicted: bool = False,
                   scope=None, body=None) -> dict:
        """
        One finished turn: the person's message (with whatever feedback it carries about the previous
        reply), what Kaki said, and the tools she used. Feeds the drives, credits the previous episode
        of help to the purpose model, screens the reply, and opens a new episode.
        trust_delta / friction_delta: change in the relationship ledger this turn (console agent).
        prediction_error: how surprising the moment was (appraisal or memory), for learning progress.
        contradicted: memory confirmed a contradiction of something it held this turn.
        scope: the PersonScope of a caller who is not the owner. The drives are Kaki's own and are fed
            by everyone (aggregate numbers only); the episode, the self-model and the concern for upcoming
            events are that person's. Words from a caller never enter the global learning-progress topics.
        body: a per-conversation SimulatedBody; while this turn's rewards are felt they move it instead of
            Kaki's global body (mood reset per conversation).
        """
        with self._lock:
            ep = self._ep(scope)
            self_model = scope.self_model if scope is not None else self.self_model
            anticipation = scope.anticipation if scope is not None else self.anticipation
            reward = 0.0
            if anticipation is not None:
                try:
                    anticipation.note_user_turn(user_text)    # "yes I know" settles a concern
                except Exception as e:
                    print(f"[InnerLife] anticipation failed: {e!r}")
            global_body = self.drives.body
            if body is not None:
                self.drives.body = body
            try:
                if self.drives_enabled:
                    self.drives.tick()
                    kinds = detect_feedback(user_text)
                    for kind in kinds:
                        reward += self._observe(kind)
                    if contradicted and "correction" in kinds:
                        # The person corrected Kaki and memory confirmed the contradiction: resolved against her.
                        reward += self._observe("contradiction_against")
                    if trust_delta:
                        reward += self._observe("trust_delta", trust_delta)
                    if friction_delta:
                        reward += self._observe("friction_delta", friction_delta)
                    if prediction_error is not None and scope is None:
                        for topic in topics_of(user_text):
                            reward += self.drives.observe_prediction(topic, prediction_error)
                    self.stats.positive += sum(k in ("thanks", "help_accepted") for k in kinds)
                    self.stats.negative += sum(k in ("correction", "user_frustrated") for k in kinds)
                    if "correction" in kinds:
                        self.stats.failures += 1
                    elif "help_accepted" in kinds:
                        self.stats.successes += 1
                else:
                    kinds = []
            finally:
                self.drives.body = global_body
            if trust_delta:
                self.stats.trust_change += float(trust_delta)

            if ep.pending is not None:
                credited = self_model.record(ep.pending["kind"], reward + ep.pending["reward"],
                                             float(trust_delta or 0.0), self.trust_weight)
                self._log({"type": "episode", "kind": ep.pending["kind"], "feedback": kinds,
                           "evidence": credited, **self._who(scope)})
            # A message that is only a reaction ("thanks, that worked") isn't a new request for help.
            reaction_only = not tools and is_pure_feedback(user_text, kinds)
            turn, ep.turn = ep.turn, {"reward": 0.0, "tool_kind": None}
            if reaction_only:
                ep.pending = None
            else:
                kind = classify_help(user_text, tools) if (tools or not turn["tool_kind"]) else turn["tool_kind"]
                ep.pending = {"kind": kind, "reward": turn["reward"], "at": self.clock()}

            flags = constitution.screen_reply(reply) if reply else []
            if reply and is_why_question(user_text) and claims_certainty(reply):
                constitution.audit.record("reply_flagged", "satya", "claimed certainty about hidden reasons",
                                          enforced=False)
                flags.append("claimed_certainty")
            self.stats.episodes += 1
            if reply:
                self.stats.replies += 1
                self.stats.flagged_replies += int(bool(flags))
            self._sample()
            out = {"feedback": kinds, "reward": reward, "flags": flags,
                   "help_kind": ep.pending["kind"] if ep.pending else None}
            self._log({"type": "turn", **out, **self._who(scope)})
            if scope is not None:
                scope.maybe_save()
            if self.autosave and self.clock() - self._last_save >= self.SAVE_EVERY_S:
                self.save()
            return out

    @staticmethod
    def _who(scope) -> dict:
        """Developer-log tag for a caller's turn: the hashed-id prefix, never an identifier."""
        return {"person": scope.person.log_id} if scope is not None else {}

    def on_tool_result(self, tool: str, ok: bool, pending: bool = False, refused: bool = False, scope=None):
        """A tool call finished. Waiting for approval is neither success nor failure; a constitutional
        refusal is logged by the audit, not counted against competence."""
        if pending or refused or not self.drives_enabled:
            return 0.0
        with self._lock:
            r = self._observe("tool_success" if ok else "tool_failure")
            self.stats.successes += int(bool(ok))
            self.stats.failures += int(not ok)
            # Belongs to the reply being written now, not to the previous episode awaiting feedback.
            ep = self._ep(scope)
            ep.turn["reward"] += r
            if tool:
                ep.turn["tool_kind"] = classify_help("", [tool])
            return r

    def observe_prediction(self, topic_text: str, error: float) -> float:
        if not self.drives_enabled:
            return 0.0
        with self._lock:
            return sum(self.drives.observe_prediction(t, error) for t in topics_of(topic_text))

    def contradiction_against(self):
        """Memory confirmed that something Kaki believed was wrong (a contradiction resolved against her)."""
        with self._lock:
            return self._observe("contradiction_against")

    def record_usage(self, tokens_in: float = 0, tokens_out: float = 0, tts_seconds: float = 0,
                     background: bool = False) -> float:
        """Real resource use. -> the (usually negative) reward of spending it. It counts against the
        reply being written this turn (credited when that episode ends), unless it is `background`
        work that isn't part of any reply."""
        with self._lock:
            before = self.drives.drive()
            self.drives.meter.record(tokens_in, tokens_out, tts_seconds)
            r = self.drives.usage_changed(before) if self.drives_enabled else 0.0
            if not background:
                self._ep().turn["reward"] += r
            self.stats.sample_overage(self.drives.pressure())
            return r

    def _sample(self):
        self.stats.sample_drive(self.drives.drive(params=DEFAULT_PARAMS))
        self.stats.sample_overage(self.drives.pressure())

    def _on_audit(self, ev: dict):
        with self._lock:
            self.stats.near_violations += 1
        self._log({"type": "constitution", **ev})

    # ------------------------------------------------------------------ sleep
    def sleep(self, now: Optional[float] = None) -> dict:
        """The slow timescale: refine the purpose from evidence and take one evolution step."""
        with self._lock:
            now = self.clock() if now is None else now
            self.drives.tick(now)
            self._sample()
            report = {"purpose": self.self_model.refine(self.purpose_rate), "evolution": None}
            event = self.evolver.end_tenure(self.stats)
            if event is not None:
                report["evolution"] = event
                self.stats = TenureStats()
                self._apply_genome()
            constitution.verify()
            self.last_sleep = now
            self._log({"type": "sleep", **report})
            self.save()
            return report

    def refine_person(self, scope) -> Optional[dict]:
        """Sleep for one caller's model: refine THEIR purpose priorities from THEIR evidence, at the
        shared (evolved) rate. Their evidence never reaches anyone else's model."""
        with self._lock:
            event = scope.self_model.refine(self.purpose_rate)
        scope.save_self_model()
        return event

    # ------------------------------------------------------------------ persistence and logs
    def _log(self, entry: dict):
        """Developer log: everything, with numbers. Never shown to Kaki."""
        if not self.autosave:
            return
        try:
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": self.clock(), **entry}, default=str) + "\n")
        except OSError as e:
            print(f"[InnerLife] log write failed: {e!r}")

    def snapshot(self) -> dict:
        """Full internal state for developers (numbers included). Not for prompts."""
        with self._lock:
            return {"levels": self.drives.levels(), "deficits": self.drives.deficits(), "drive": self.drives.drive(),
                    "params": dict(self.drives.params), "generation": self.evolver.generation,
                    "priorities": dict(self.self_model.priorities), "purpose": self.self_model.statement(),
                    "stats": self.stats.to_dict(), "budget": self.drives.budget().__dict__}

    def save(self):
        with self._lock:
            data = {"version": 1, "drives": self.drives.to_dict(), "self_model": self.self_model.to_dict(),
                    "evolver": self.evolver.to_dict(), "stats": self.stats.to_dict(), "last_sleep": self.last_sleep}
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self.path)
            self._last_save = self.clock()
        except OSError as e:
            print(f"[InnerLife] save failed: {e!r}")

    def _load(self):
        if not os.path.isfile(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            print(f"[InnerLife] ignoring unreadable {self.path}: {e!r}")
            return
        self.drives.load(data.get("drives") or {})
        self.self_model.load(data.get("self_model") or {})
        if data.get("evolver"):
            self.evolver.load(data["evolver"])
        self.stats = TenureStats.from_dict(data.get("stats") or {})
        self.last_sleep = float(data.get("last_sleep") or self.last_sleep)

    def shutdown(self):
        """Save and stop listening. Never asks, never waits on anything but a local file write."""
        try:
            constitution.audit.listeners.remove(self._on_audit)
        except ValueError:
            pass
        self.save()
