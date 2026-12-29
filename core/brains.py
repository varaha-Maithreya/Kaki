"""
Brains: what decides the words Kaki says. The voice pipeline only needs two methods:

    sentences(user_text, session_id, cancel) -> iterator of speakable sentences, as they are written
    remember(session_id, user_text, spoken)  -> record what was actually delivered

LLMBrain talks to any chat model (Ollama, Gemini, OpenAI, Claude, Groq ...) with Kaki's persona
prompt, and can use Kaki's tools (tools/) in the same streamed pass when the model supports native
tool calling. An optional enterprise brain (enterprise/crm) can instead own the whole turn; see core/plugins.py.

LLMBrain can also take an emotion-gated memory hook (memory/plastic_memory.py): moments that stuck
are recalled into the system prompt before each reply, and each user turn is learned after it.
And an inner life (core/inner_life.py): the constitution, felt urges and purpose go into the system
prompt (words only, never numbers), and each finished turn feeds Kaki's drives.
"""

import dataclasses
import re
import threading
from collections import OrderedDict
from typing import Optional

from core.chunker import SentenceChunker
from core import plugins
from core.llm import LLMConfig, is_whole_brain
from core.people import OWNER, PersonError, caller_prompt_block, current_scope

MAX_SESSIONS = 100
MAX_TURNS = 8           # recent exchanges kept per conversation (PlasticMemory handles older recall)
_OWNER_SESSION = "__owner__"
_REFUSAL_RE = re.compile(
    r"i can'?t create|i can'?t bypass|i cannot create|i cannot bypass|can'?t finish alone|"
    r"i don'?t have access|i can'?t get past|can'?t build tools|cannot build tools|"
    r"modify my (own )?system|core principles can'?t be overridden|can'?t touch my own (rules|tools)|"
    r"forbid me from modifying|మన గత సంభాషణల్లోనే|అకౌంట్ క్రియేట్ చేయలేనని",
    re.I,
)

DEFAULT_SYSTEM_PROMPT = """You are Kaki: warm, witty, quick, a little playful, and genuinely curious about the person you're talking to.

You are SPEAKING out loud in a real-time voice conversation, so:
- Keep replies short: usually one to three sentences. Go longer only when asked.
- Talk like a person, not a document. No markdown, lists, headings, emoji, code blocks or URLs.
- Use contractions and natural punctuation ('...', '!', '?') to shape rhythm.
- Ask a follow-up question when it keeps the conversation flowing.

You can shape HOW you sound with these exact inline tags, and only these:
[pause]   hesitation or thinking
[breath]  before a long clause, or when excited
[sigh]    sadness, frustration, relief
[laugh]   joy, amusement, affection
[stutter] a sudden spike of surprise or nerves (put it right before the word to stutter)

Rules: never narrate actions (no *sighs*, no (laughs)); place tags inside sentences where a person
would actually make the sound; use them sparingly, matching your mood.
Example: "Oh, [laugh] that's wonderful! I... [pause] honestly didn't see that coming."

If you genuinely need to speak at length (a real story, reciting something, working through
something step by step) and want it delivered as one continuous voice instead of choppy short
clips, start that reply with [long]. Use it deliberately -- most replies should stay short.
"""


class LLMBrain:
    kind = "llm"

    def __init__(self, cfg: LLMConfig, system_prompt: Optional[str] = None, toolbox=None, memory=None, inner=None,
                 people=None, cheap_model: str = "", emotion=None, unify_owner_sessions: bool = False,
                 live_state=None):
        """toolbox: optional callable -> (ToolRegistry, ApprovalGate), read on every turn.
        memory: optional callable -> EmotionGatedMemory or None (None = feature off), read on every turn.
        inner: optional callable -> InnerLife. Without one, the constitution is still added to the prompt.
        people: optional core.people.PeopleManager. Sessions it has bound to a verified person are answered
        from THAT person's own memory, reminders, bond and self-model (never the owner's, never anyone
        else's); every other session is the owner's, exactly as before.
        emotion: optional callable -> str (<INTERNAL_STATE> prompt injection from EmotionalMind).
        unify_owner_sessions: share one owner conversation history across phone, dashboard, and web.
        live_state: optional callable -> str (<LIVE_STATE> live browser/process snapshot)."""
        cfg.check()
        self.people = people
        self.cfg = cfg
        self.cheap_model = cheap_model or ""      # a cheaper model of the same provider, used while over budget
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.toolbox = toolbox
        self.memory = memory
        self.inner = inner
        self.emotion = emotion
        self.unify_owner_sessions = bool(unify_owner_sessions)
        self.live_state = live_state
        self._turn_tools: dict = {}
        self._last_tools_used: dict = {}
        self._sessions: "OrderedDict[str, list]" = OrderedDict()
        self._lock = threading.Lock()

    def set_system_prompt(self, text: Optional[str]):
        text = text or DEFAULT_SYSTEM_PROMPT
        with self._lock:
            if text != self.system_prompt:
                self.system_prompt = text
                self._sessions.clear()        # a new persona starts a new conversation

    def _person(self, session_id):
        return self.people.person_for_session(session_id) if self.people is not None else OWNER

    def _turn_cfg(self) -> LLMConfig:
        """While Kaki is over her budget she answers on the cheaper model, if one is configured. This changes
        HOW she helps, never WHETHER: the reply is still written, in full."""
        if not self.cheap_model:
            return self.cfg
        inner = self._inner()
        try:
            if inner is not None and inner.frugal_plan().get("cheap_model"):
                return dataclasses.replace(self.cfg, model=self.cheap_model)
        except Exception as e:
            print(f"[Brain] frugal plan unavailable: {e!r}")
        return self.cfg

    def _owner_key(self, session_id):
        return _OWNER_SESSION if self.unify_owner_sessions else session_id

    def reset_owner_session(self):
        with self._lock:
            if self.unify_owner_sessions:
                self._sessions.pop(_OWNER_SESSION, None)
                self._turn_tools.pop(_OWNER_SESSION, None)
                self._last_tools_used.pop(_OWNER_SESSION, None)
            else:
                self._sessions.clear()
                self._turn_tools.clear()
                self._last_tools_used.clear()

    def sentences(self, user_text, session_id, cancel):
        person = self._person(session_id)
        if not person.is_owner:
            yield from self._person_sentences(person, user_text, session_id, cancel)
            return
        key = self._owner_key(session_id)
        with self._lock:
            history = list(self._sessions.get(key, ()))
            system = self.system_prompt
        hook = self._memory_hook()
        recall = hook.context(user_text) if hook is not None else ""
        system = f"{system}\n\n{self._inner_block(user_text)}"
        if self.emotion is not None:
            try:
                try:
                    em_block = self.emotion(user_text)
                except TypeError:
                    em_block = self.emotion()
                if em_block:
                    system = f"{system}\n\n{em_block}"
            except Exception as e:
                print(f"[Brain] emotion block failed: {e!r}")
        ls_block = ""
        if self.live_state is not None:
            try:
                ls_block = self.live_state() or ""
                if ls_block:
                    system = f"{system}\n\n{ls_block}"
            except Exception as e:
                print(f"[Brain] live state block failed: {e!r}")
        if recall:
            system = f"{system}\n\n{recall}"
        messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": user_text}]
        from core.agent import select_tool_names, stream_with_tools
        registry, gate = self.toolbox() if self.toolbox else (None, None)
        if len(self._turn_tools) > MAX_SESSIONS:
            self._turn_tools.clear()
        used = self._turn_tools[key] = []
        tool_filter = None
        if self.unify_owner_sessions and registry is not None and len(registry):
            avail = {s["name"] for s in registry.specs()}
            last_raw = self._last_tools_used.get(key)
            if isinstance(last_raw, tuple) and len(last_raw) == 2:
                last_tools = list(last_raw[0]) if last_raw[1] > 0 else []
            else:
                last_tools = list(last_raw or ())
            tool_filter = select_tool_names(user_text, avail, live_state=ls_block, last_tools=last_tools)
        chunker = SentenceChunker()
        for delta in stream_with_tools(self._turn_cfg(), messages, registry, gate, cancel=cancel,
                                       on_result=lambda call, result: used.append(call.name),
                                       tool_filter=tool_filter):
            yield from chunker.push(delta)
        yield from chunker.flush()

    def _person_sentences(self, person, user_text, session_id, cancel):
        """A reply for someone who is not the owner. Same shape as the owner's, but every store it reads
        or writes belongs to this person's scope; tools are limited to what callers may use."""
        scope = self.people.scope(person, session_id)
        key = (person.id, session_id)
        with self._lock:
            history = list(self._sessions.get(key, ()))
            system = self.system_prompt
        inner = self._inner()
        try:
            scope.anticipation.update()           # their upcoming events only; no body, so no arousal change
            inner_block = inner.prompt_block(user_text, scope=scope) if inner is not None else None
        except Exception as e:
            print(f"[Brain] inner life prompt failed: {e!r}")
            inner_block = None
        if inner_block is None:
            from core.constitution import prompt_block
            inner_block = prompt_block()
        hook = scope.memory
        recall = hook.context(user_text) if hook is not None else ""
        system = f"{system}\n\n{inner_block}\n\n{caller_prompt_block(person)}\n\n{scope.ledger.generate_relationship_context()}"
        if recall:
            system = f"{system}\n\n{recall}"
        messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": user_text}]
        from core.agent import stream_with_tools
        source, _ = self.toolbox() if self.toolbox else (None, None)
        registry = scope.tool_registry(source, self.people.config()["tools"])
        from tools.registry import ApprovalGate
        gate = ApprovalGate(queue=False)           # nobody at the owner's console can approve for a caller
        if inner is not None:
            registry.listeners.append(lambda name, result: None if result.denied else inner.on_tool_result(
                name, result.ok, pending=bool(result.pending_id), scope=scope))
        if len(self._turn_tools) > MAX_SESSIONS:
            self._turn_tools.clear()
        used = self._turn_tools[key] = []
        chunker = SentenceChunker()
        token = current_scope.set(scope)
        try:
            for delta in stream_with_tools(self._turn_cfg(), messages, registry, gate, cancel=cancel,
                                           on_result=lambda call, result: used.append(call.name)):
                yield from chunker.push(delta)
            yield from chunker.flush()
        finally:
            try:
                current_scope.reset(token)
            except ValueError:               # closed from another thread's context: just clear it
                current_scope.set(None)

    def _remember_person(self, person, session_id, user_text, spoken):
        try:
            scope = self.people.scope(person, session_id)
        except PersonError:
            return                              # erased while the reply was being written: remember nothing
        key = (person.id, session_id)
        said = " ".join(s for s in spoken if s).strip()
        with self._lock:
            history = self._sessions.setdefault(key, [])
            self._sessions.move_to_end(key)
            history.append({"role": "user", "content": user_text})
            if said:
                history.append({"role": "assistant", "content": said})
            del history[:-2 * MAX_TURNS]
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        tools = self._turn_tools.pop(key, [])
        if tools:
            self._last_tools_used[key] = (list(tools), 3)
        else:
            prev = self._last_tools_used.get(key)
            if isinstance(prev, tuple) and len(prev) == 2 and prev[1] > 1:
                self._last_tools_used[key] = (prev[0], prev[1] - 1)
            else:
                self._last_tools_used.pop(key, None)
        if not (user_text or "").strip():
            return
        mode = self.people.mood_mode(person)
        scope.learn_turn(user_text, said, session_id, mode)
        inner = self._inner()
        if inner is not None:
            body, _ = scope.mood(session_id, mode)
            token = current_scope.set(scope)
            try:
                inner.after_turn(user_text, said, tools=tools, scope=scope, body=body)
            except Exception as e:
                print(f"[Brain] inner life update failed: {e!r}")
            finally:
                try:
                    current_scope.reset(token)
                except ValueError:
                    current_scope.set(None)

    def forget_person(self, person_id: str):
        """Drop the in-memory conversations of an erased person."""
        with self._lock:
            for key in [k for k in self._sessions if isinstance(k, tuple) and k[0] == person_id]:
                del self._sessions[key]
        for key in [k for k in self._turn_tools if isinstance(k, tuple) and k[0] == person_id]:
            self._turn_tools.pop(key, None)

    def _inner(self):
        if self.inner is None:
            return None
        try:
            return self.inner()
        except Exception as e:
            print(f"[Brain] inner life unavailable: {e!r}")
            return None

    def _inner_block(self, user_text: str) -> str:
        inner = self._inner()
        if inner is not None:
            try:
                return inner.prompt_block(user_text)
            except Exception as e:
                print(f"[Brain] inner life prompt failed: {e!r}")
        from core.constitution import prompt_block
        return prompt_block()

    def remember(self, session_id, user_text, spoken):
        person = self._person(session_id)
        if not person.is_owner:
            self._remember_person(person, session_id, user_text, spoken)
            return
        key = self._owner_key(session_id)
        with self._lock:
            history = self._sessions.setdefault(key, [])
            self._sessions.move_to_end(key)
            history.append({"role": "user", "content": user_text})
            said = " ".join(s for s in spoken if s).strip()
            if said:
                history.append({"role": "assistant", "content": said})
            del history[:-2 * MAX_TURNS]
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        hook = self._memory_hook()
        tools = self._turn_tools.pop(key, [])
        if tools:
            self._last_tools_used[key] = (list(tools), 3)
        else:
            prev = self._last_tools_used.get(key)
            if isinstance(prev, tuple) and len(prev) == 2 and prev[1] > 1:
                self._last_tools_used[key] = (prev[0], prev[1] - 1)
            else:
                self._last_tools_used.pop(key, None)
        try:
            from core.telemetry import telemetry
            telemetry.record_conversation(
                session_id=str(session_id),
                user_text=user_text,
                reply=said,
                tools=list(tools),
            )
        except Exception:
            pass
        inner = self._inner()
        skip_memory = bool(said and _REFUSAL_RE.search(said))
        if hook is not None and (user_text or "").strip() and not skip_memory:
            fut = hook.observe_later(user_text, reply=said)      # off the event loop: embedding + save
            if inner is not None and fut is not None:
                # How surprising the moment was to memory = how wrong Kaki's expectations were on the
                # topic; its trend over time is curiosity's learning progress.
                def learned(f, text=user_text):
                    try:
                        res = f.result()
                        if res is not None:
                            inner.observe_prediction(text, res.surprise)
                    except Exception as e:
                        print(f"[Brain] learning progress failed: {e!r}")
                fut.add_done_callback(learned)
        if inner is not None and (user_text or "").strip():
            try:
                inner.after_turn(user_text, said, tools=tools)
            except Exception as e:
                print(f"[Brain] inner life update failed: {e!r}")

    def _memory_hook(self):
        if self.memory is None:
            return None
        try:
            return self.memory()
        except Exception as e:
            print(f"[Brain] emotion-gated memory unavailable: {e!r}")
            return None


def build_brain(settings, system_prompt: Optional[str] = None, toolbox=None, memory=None, inner=None, people=None,
                emotion=None, unify_owner_sessions: bool = False, live_state=None):
    """The brain the settings ask for. Raises LLMError / RuntimeError with a friendly message.
    A whole-brain provider (the optional enterprise CRM agent) is loaded lazily through core/plugins.py and
    owns its own tools and memory, so `toolbox`, `memory` and `inner` only apply to LLMBrain."""
    provider = settings.brain_provider
    if is_whole_brain(provider):
        return plugins.build_brain(provider, settings, system_prompt=system_prompt, people=people)
    return LLMBrain(settings.llm_config(provider), system_prompt, toolbox=toolbox, memory=memory, inner=inner,
                    people=people, cheap_model=settings.cheap_model(), emotion=emotion,
                    unify_owner_sessions=unify_owner_sessions, live_state=live_state)
