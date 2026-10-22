"""CrmBrain: the CRM eve agent as Kaki's mind. It owns the persona, memory, tools and emotional delivery."""
import threading
from collections import OrderedDict
from typing import Optional

from core.chunker import SentenceChunker
from core.config import get_env
from core.llm import LLMError
from core.people import OWNER, caller_context_line, defang
from enterprise.crm.client import CrmAgentClient
from enterprise.crm.identity import caller_attributes

MAX_SESSIONS = 100


class CrmBrain:
    """
    The CRM eve agent as Kaki's mind: it owns the persona, memory, tools and emotional delivery.
    There is no local fallback: if the agent is unreachable or misconfigured, the turn fails rather
    than answering out of character from a bare model.

    With a PeopleManager, each (person, session) gets its own agent session. The owner's sessions are
    exactly what they always were (principal "kaki-web"). A verified caller's sessions are signed as the
    integration principal (CRM_BRIDGE_SUBJECT, default "kaki-bridge"), with the caller described in the
    JWT `attributes` claim (see enterprise/crm/client.py) and in a factual line on the first turn.
    """

    kind = "crm"

    def __init__(self, base_url: Optional[str] = None, secret: Optional[str] = None, system_prompt: Optional[str] = None,
                 people=None):
        self._secret = secret or get_env("AGENT_BRIDGE_SECRET")
        if not self._secret:
            raise LLMError("The CRM agent needs its bridge secret.",
                           "Paste AGENT_BRIDGE_SECRET under Settings > Brain > CRM agent.")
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
