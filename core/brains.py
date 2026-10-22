"""
Brains: what decides the words Kaki says. The voice pipeline only needs two methods:

    sentences(user_text, session_id, cancel) -> iterator of speakable sentences, as they are written
    remember(session_id, user_text, spoken)  -> record what was actually delivered

LLMBrain talks to any chat model (Ollama, Gemini, OpenAI, Claude, Groq ...) with Kaki's persona
prompt, and can use Kaki's tools (tools/) in the same streamed pass when the model supports native
tool calling. CrmBrain hands the whole turn to the CRM eve agent, which owns persona, memory and tools.

LLMBrain can also take an emotion-gated memory hook (memory/plastic_memory.py): moments that stuck
are recalled into the system prompt before each reply, and each user turn is learned after it.
And an inner life (core/inner_life.py): the constitution, felt urges and purpose go into the system
prompt (words only, never numbers), and each finished turn feeds Kaki's drives.
"""

import dataclasses
import threading
from collections import OrderedDict
from typing import Optional

from core.chunker import SentenceChunker
from core.config import get_env, require_env
from core.llm import LLMConfig
from core.people import (OWNER, PersonError, caller_attributes, caller_context_line, caller_prompt_block, current_scope,
                         defang)

MAX_SESSIONS = 100
MAX_TURNS = 16          # exchanges of history kept per conversation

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
                 people=None, cheap_model: str = ""):
        """toolbox: optional callable -> (ToolRegistry, ApprovalGate), read on every turn.
        memory: optional callable -> EmotionGatedMemory or None (None = feature off), read on every turn.
        inner: optional callable -> InnerLife. Without one, the constitution is still added to the prompt.
        people: optional core.people.PeopleManager. Sessions it has bound to a verified person are answered
        from THAT person's own memory, reminders, bond and self-model (never the owner's, never anyone
        else's); every other session is the owner's, exactly as before."""
        cfg.check()
        self.people = people
        self.cfg = cfg
        self.cheap_model = cheap_model or ""      # a cheaper model of the same provider, used while over budget
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.toolbox = toolbox
        self.memory = memory
        self.inner = inner
        self._turn_tools: dict = {}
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

    def sentences(self, user_text, session_id, cancel):
        person = self._person(session_id)
        if not person.is_owner:
            yield from self._person_sentences(person, user_text, session_id, cancel)
            return
        with self._lock:
            history = list(self._sessions.get(session_id, ()))
            system = self.system_prompt
        hook = self._memory_hook()
        recall = hook.context(user_text) if hook is not None else ""
        if recall:
            system = f"{system}\n\n{recall}"
        system = f"{system}\n\n{self._inner_block(user_text)}"
        messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": user_text}]
        from core.agent import stream_with_tools
        registry, gate = self.toolbox() if self.toolbox else (None, None)
        if len(self._turn_tools) > MAX_SESSIONS:
            self._turn_tools.clear()
        used = self._turn_tools[session_id] = []
        chunker = SentenceChunker()
        for delta in stream_with_tools(self._turn_cfg(), messages, registry, gate, cancel=cancel,
                                       on_result=lambda call, result: used.append(call.name)):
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
        system = f"{system}\n\n{caller_prompt_block(person)}"
        hook = scope.memory
        recall = hook.context(user_text) if hook is not None else ""
        if recall:
            system = f"{system}\n\n{recall}"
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
        system = f"{system}\n\n{inner_block}\n\n{scope.ledger.generate_relationship_context()}"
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
        with self._lock:
            history = self._sessions.setdefault(session_id, [])
            self._sessions.move_to_end(session_id)
            history.append({"role": "user", "content": user_text})
            said = " ".join(s for s in spoken if s).strip()
            if said:
                history.append({"role": "assistant", "content": said})
            del history[:-2 * MAX_TURNS]
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        hook = self._memory_hook()
        tools = self._turn_tools.pop(session_id, [])
        inner = self._inner()
        if hook is not None and (user_text or "").strip():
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


class CrmBrain:
    """
    The CRM eve agent as Kaki's mind: it owns the persona, memory, tools and emotional delivery.
    There is no local fallback: if the agent is unreachable or misconfigured, the turn fails rather
    than answering out of character from a bare model.

    With a PeopleManager, each (person, session) gets its own agent session. The owner's sessions are
    exactly what they always were (principal "kaki-web"). A verified caller's sessions are signed as the
    integration principal (CRM_BRIDGE_SUBJECT, default "kaki-bridge"), with the caller described in the
    JWT `attributes` claim (see integrations/crm_client.py) and in a factual line on the first turn.
    """

    kind = "crm"

    def __init__(self, base_url: Optional[str] = None, secret: Optional[str] = None, system_prompt: Optional[str] = None,
                 people=None):
        from integrations.crm_client import CrmAgentClient  # noqa: F401  (fail early if misconfigured)
        self._secret = secret or require_env("AGENT_BRIDGE_SECRET")
        self._base_url = base_url
        self.people = people
        self._clients = OrderedDict()     # session_id (owner) or (person_id, session_id) -> client
        self._fresh = set()               # sessions whose first turn still has to carry the brief
        self._brief = system_prompt
        self._lock = threading.Lock()

    def set_system_prompt(self, text: Optional[str]):
        """
        The eve protocol has no system slot, so a persona brief is sent as a preface on each new
        session's first turn. Changing it starts fresh agent sessions.
        """
        with self._lock:
            if text != self._brief:
                self._brief = text
                self._clients.clear()
                self._fresh.clear()

    def _person(self, session_id):
        return self.people.person_for_session(session_id) if self.people is not None else OWNER

    def _client(self, session_id, person=OWNER):
        from integrations.crm_client import CrmAgentClient
        key = session_id if person.is_owner else (person.id, session_id)
        with self._lock:
            c = self._clients.get(key)
            if c is None:
                if person.is_owner:
                    c = CrmAgentClient(base_url=self._base_url, secret=self._secret, user_id="kaki-web", name="Kaki")
                else:
                    c = CrmAgentClient(
                        base_url=self._base_url, secret=self._secret,
                        user_id=get_env("CRM_BRIDGE_SUBJECT", "kaki-bridge") or "kaki-bridge",
                        email=get_env("CRM_BRIDGE_EMAIL", "kaki-bridge@local") or "kaki-bridge@local",
                        name="Kaki", attributes=caller_attributes(person))
                self._clients[key] = c
                self._fresh.add(key)
                while len(self._clients) > MAX_SESSIONS:
                    old, _ = self._clients.popitem(last=False)
                    self._fresh.discard(old)
            else:
                self._clients.move_to_end(key)
            brief = None
            if key in self._fresh:
                # The constitution travels with every new agent session, before any persona brief.
                from core.constitution import prompt_block
                from core.identity import core_block
                brief = (prompt_block() + "\n\n" + core_block(multi_person=not person.is_owner)
                         + (f"\n\n{self._brief}" if self._brief else ""))
                if not person.is_owner:
                    brief += f"\n\n{caller_context_line(person)}"
            self._fresh.discard(key)
            return c, brief

    def sentences(self, user_text, session_id, cancel):
        person = self._person(session_id)
        client, brief = self._client(session_id, person)
        if not person.is_owner:
            user_text = defang(user_text)         # a caller can't pass off their words as the identity line
        message = f"{brief.strip()}\n\n---\n\n{user_text}" if brief else user_text
        chunker = SentenceChunker()
        for delta in client.stream_reply(message, cancel=cancel):
            yield from chunker.push(delta)
        yield from chunker.flush()

    def remember(self, session_id, user_text, spoken):
        pass  # the agent's durable session already holds the conversation

    def forget_person(self, person_id: str):
        """Drop Kaki's side of an erased person's agent sessions. (The CRM keeps its own records of the
        conversation: erasing those is the CRM operator's job.)"""
        with self._lock:
            keys = [k for k in self._clients if isinstance(k, tuple) and k[0] == person_id]
            dropped = [self._clients.pop(k) for k in keys]
            for k in keys:
                self._fresh.discard(k)
        for c in dropped:
            c.cancel()


def build_brain(settings, system_prompt: Optional[str] = None, toolbox=None, memory=None, inner=None, people=None):
    """The brain the settings ask for. Raises LLMError / RuntimeError with a friendly message.
    The CRM agent owns its own tools and memory, so `toolbox`, `memory` and `inner` only apply to
    LLMBrain (the CRM agent still gets the constitution on every new session)."""
    provider = settings.brain_provider
    if provider == "crm":
        cfg = settings.llm_config("crm")
        # An unset URL lets the client fall back to CRM_AGENT_URL, then the default port.
        return CrmBrain(base_url=cfg.base_url or None, secret=cfg.api_key or None, system_prompt=system_prompt,
                        people=people)
    return LLMBrain(settings.llm_config(provider), system_prompt, toolbox=toolbox, memory=memory, inner=inner,
                    people=people, cheap_model=settings.cheap_model())
