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

import threading
from collections import OrderedDict
from typing import Optional

from core.chunker import SentenceChunker
from core.config import require_env
from core.llm import LLMConfig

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

    def __init__(self, cfg: LLMConfig, system_prompt: Optional[str] = None, toolbox=None, memory=None, inner=None):
        """toolbox: optional callable -> (ToolRegistry, ApprovalGate), read on every turn.
        memory: optional callable -> EmotionGatedMemory or None (None = feature off), read on every turn.
        inner: optional callable -> InnerLife. Without one, the constitution is still added to the prompt."""
        cfg.check()
        self.cfg = cfg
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

    def sentences(self, user_text, session_id, cancel):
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
        for delta in stream_with_tools(self.cfg, messages, registry, gate, cancel=cancel,
                                       on_result=lambda call, result: used.append(call.name)):
            yield from chunker.push(delta)
        yield from chunker.flush()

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
    """

    kind = "crm"

    def __init__(self, base_url: Optional[str] = None, secret: Optional[str] = None, system_prompt: Optional[str] = None):
        from integrations.crm_client import CrmAgentClient  # noqa: F401  (fail early if misconfigured)
        self._secret = secret or require_env("AGENT_BRIDGE_SECRET")
        self._base_url = base_url
        self._clients = OrderedDict()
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

    def _client(self, session_id):
        from integrations.crm_client import CrmAgentClient
        with self._lock:
            c = self._clients.get(session_id)
            if c is None:
                c = self._clients[session_id] = CrmAgentClient(
                    base_url=self._base_url, secret=self._secret, user_id="kaki-web", name="Kaki")
                self._fresh.add(session_id)
                while len(self._clients) > MAX_SESSIONS:
                    old, _ = self._clients.popitem(last=False)
                    self._fresh.discard(old)
            else:
                self._clients.move_to_end(session_id)
            brief = None
            if session_id in self._fresh:
                # The constitution travels with every new agent session, before any persona brief.
                from core.constitution import prompt_block
                brief = prompt_block() + (f"\n\n{self._brief}" if self._brief else "")
            self._fresh.discard(session_id)
            return c, brief

    def sentences(self, user_text, session_id, cancel):
        client, brief = self._client(session_id)
        message = f"{brief.strip()}\n\n---\n\n{user_text}" if brief else user_text
        chunker = SentenceChunker()
        for delta in client.stream_reply(message, cancel=cancel):
            yield from chunker.push(delta)
        yield from chunker.flush()

    def remember(self, session_id, user_text, spoken):
        pass  # the agent's durable session already holds the conversation


def build_brain(settings, system_prompt: Optional[str] = None, toolbox=None, memory=None, inner=None):
    """The brain the settings ask for. Raises LLMError / RuntimeError with a friendly message.
    The CRM agent owns its own tools and memory, so `toolbox`, `memory` and `inner` only apply to
    LLMBrain (the CRM agent still gets the constitution on every new session)."""
    provider = settings.brain_provider
    if provider == "crm":
        cfg = settings.llm_config("crm")
        # An unset URL lets the client fall back to CRM_AGENT_URL, then the default port.
        return CrmBrain(base_url=cfg.base_url or None, secret=cfg.api_key or None, system_prompt=system_prompt)
    return LLMBrain(settings.llm_config(provider), system_prompt, toolbox=toolbox, memory=memory, inner=inner)
