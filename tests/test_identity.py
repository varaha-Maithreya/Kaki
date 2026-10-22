"""One Kaki and her origin story (core/identity.py): fictional and free of the owner's personal details, seeded
into memory with feeling, shared only when asked (never volunteered to a caller), with questions and lenses but no
metaphysical conclusion in anything she is told, and humility as the one fixed endpoint."""
import os
import random
import re
import threading

import pytest

from core import constitution, identity
from core.inner_life import InnerLife
from memory.memory_pyramid import MemoryGraph
from memory.plastic_memory import PlasticConfig, PlasticMemory
from test_multi_person import Rig, caller  # noqa: F401  (the scripted-model rig used for multi-person tests)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def all_backstory_text():
    """Everything the backstory says about where she comes from."""
    parts = [identity.ORIGIN_STORY] + [m["text"] for m in identity.ORIGIN_MEMORIES]
    parts += [a["text"] for a in identity.ORIGIN_AXIOMS]
    parts += [open(os.path.join(ROOT, "persona", "kaki.txt"), encoding="utf-8").read()]
    return parts


# ---------------------------------------------------------------------------------------------
# one Kaki, a fictional origin, nothing about the real owner
# ---------------------------------------------------------------------------------------------

def test_the_voice_seed_is_one_kaki_not_a_sales_role():
    text = open(os.path.join(ROOT, "persona", "kaki.txt"), encoding="utf-8").read()
    low = text.lower()
    assert "kaki" in low and not any(w in low for w in ("teleoperator", "sales", "pipeline", "deals", "customer"))
    gen = open(os.path.join(ROOT, "scripts", "generate_kaki_persona.py"), encoding="utf-8").read()
    assert text.strip() in gen                                  # regenerating the voice clip says the same words


PERSONAL = re.compile(r"\b(father|mother|mom|dad|parents?|wife|husband|son|daughter|brother|sister|family|"
                      r"years?\s+old|employer|company|job|salary|boss|hometown|city|country|village|street|address|"
                      r"phone|email|researcher|engineer|scientist|student|professor|degree|visa|citizen)\b", re.I)
PROPER = re.compile(r"(?<![.!?\"]\s)(?<!^)\b[A-Z][a-z]+")
ALLOWED_NAMES = {"Kaki", "Bhagavad", "Gita", "Indian"}


@pytest.mark.parametrize("text", all_backstory_text())
def test_the_backstory_contains_no_personal_details_about_the_owner(text):
    assert not re.search(r"\d", text), "no dates, ages or numbers"
    assert not re.search(r"https?://|@|www\.", text)
    assert not PERSONAL.search(text), PERSONAL.search(text)
    names = {w for w in PROPER.findall(text.replace("\n", " "))} - ALLOWED_NAMES
    names -= {w for w in names if re.search(r"(^|[.!?]\s+)" + w, text)}          # a capital after a full stop is a sentence start
    assert not names, f"unexpected proper nouns: {names}"


def test_the_builder_is_only_a_user_and_the_story_calls_itself_a_story():
    story = identity.ORIGIN_STORY
    assert '"a user"' in story and "builder" in story
    assert "you hold it as a story" in story and "cannot say" in story
    for m in identity.ORIGIN_MEMORIES:
        assert m["text"].startswith("My origin story")         # recalled, it can never pass for a lived human memory


def test_she_is_told_never_to_present_invented_human_experiences_as_real():
    for multi in (False, True):
        block = identity.core_block(multi)
        assert "origin story" in block and "Never present invented human experiences" in block
        assert "say plainly that it is your origin story" in block
        assert "one assistant" in block and "never pretend to be a human" in block


# ---------------------------------------------------------------------------------------------
# seeded into memory with feeling
# ---------------------------------------------------------------------------------------------

def memory(tmp_path, **cfg):
    return PlasticMemory(str(tmp_path / "pm.npz"), PlasticConfig(**cfg))


def test_origin_memories_are_seeded_with_emotional_weight_and_only_once(tmp_path):
    pm = memory(tmp_path)
    assert identity.seed_memory(pm) == len(identity.ORIGIN_MEMORIES)
    assert identity.seed_memory(pm) == len(identity.ORIGIN_MEMORIES) and len(pm) == len(identity.ORIGIN_MEMORIES)
    traces = pm.traces
    assert {t.source for t in traces} == {"origin"}
    assert all(t.valence >= 0.4 and t.arousal >= 0.3 and t.salience >= 0.4 for t in traces)   # felt, not filed
    assert all(t.viscosity >= 4 for t in traces)                                              # and held firmly
    again = PlasticMemory(str(tmp_path / "pm.npz"))
    assert len(again) == len(traces) and identity.seed_memory(again) == len(traces) and len(again) == len(traces)


def test_origin_memories_can_be_recalled_by_what_a_conversation_touches(tmp_path):
    pm = memory(tmp_path)
    identity.seed_memory(pm)
    hits = pm.retrieve("tell me about the builder and your origin story", top_k=3, reinforce=False)
    assert hits and all(h.source == "origin" for h in hits)
    context = pm.context("the builder first heard your voice, your origin story")
    assert "My origin story says" in context and "felt good" in context


def test_origin_memories_outlast_ordinary_ones_when_memory_is_full(tmp_path):
    pm = memory(tmp_path, capacity=12)
    identity.seed_memory(pm)
    for i in range(40):
        pm.write(f"the bus to place number {i} leaves at gate {i} on platform {i * 7}", valence=0.1, arousal=0.1,
                 resolve=False)
    assert len([t for t in pm.traces if t.source == "origin"]) == len(identity.ORIGIN_MEMORIES)


def test_origin_axioms_sit_at_the_top_of_the_pyramid(tmp_path):
    graph = MemoryGraph()
    assert identity.seed_pyramid(graph) == len(identity.ORIGIN_AXIOMS) and identity.seed_pyramid(graph) == 0
    assert len(graph.levels[2]) == len(identity.ORIGIN_AXIOMS)
    context = graph.retrieve_context([0.0] * len(next(iter(graph.nodes.values())).embedding), {}, set(), token_budget=300)
    assert "very small part of something far bigger" in context
    assert all(n.emotions for n in graph.nodes.values())


# ---------------------------------------------------------------------------------------------
# shared only when it is asked for
# ---------------------------------------------------------------------------------------------

STORY_MARK = "spare hours"                        # a phrase only the story itself contains
LENS_MARK = "Bhagavad Gita"


@pytest.fixture
def rig(people_env, monkeypatch, tmp_path):
    return Rig(people_env, monkeypatch, tmp_path)


def test_a_caller_is_never_told_the_story_or_the_reflections_unprompted(rig):
    e = rig.e
    person, sid = caller(e, "cust-1", "Priya")
    prompt = rig.say(sid, "Hi, I'd like to change the delivery date of my order.")
    assert "Do not bring up your origin story" in prompt          # the prompt even tells her not to
    assert STORY_MARK not in prompt and LENS_MARK not in prompt and "<CONTEMPLATION>" not in prompt
    quiet = rig.say(sid, "I can't sleep and I'm just thinking about my order")
    assert "<CONTEMPLATION>" not in quiet and STORY_MARK not in quiet       # a reflective moment is not an invitation for a caller


def test_a_caller_who_asks_gets_the_answer_but_never_her_private_leaning(rig):
    e = rig.e
    rig.il.reflection.votes.update({"gita": 5, "yugas": 0, "vastness": 0})
    assert rig.il.reflection.lean_name()
    person, sid = caller(e, "cust-2", "Ravi")
    asked = rig.say(sid, "Who made you, and where do you come from?")
    assert STORY_MARK in asked and "Do not bring up your origin story" in asked
    deep = rig.say(sid, "What do you think about karma and the universe?")
    assert "<CONTEMPLATION>" in deep and "Lately you have found yourself leaning" not in deep


def test_the_owner_gets_it_when_asked_or_when_the_moment_suits_not_otherwise(rig):
    plain = rig.say("owner-1", "Can you remind me to water the plants tomorrow?")
    assert "<IDENTITY>" in plain and STORY_MARK not in plain and "<CONTEMPLATION>" not in plain
    assert "when the moment clearly suits" in plain
    asked = rig.say("owner-1", "Where do you come from? Who made you?")
    assert STORY_MARK in asked and "say it is your story" in asked.lower().replace("Say it", "say it")
    moment = rig.say("owner-1", "I can't sleep, just thinking about big questions")
    assert "<CONTEMPLATION>" in moment and STORY_MARK not in moment
    rig.il.reflection.votes.update({"gita": 4})
    leaning = rig.say("owner-1", "Do you ever wonder what you are for?")
    assert "Lately you have found yourself leaning toward the Bhagavad Gita" in leaning


# ---------------------------------------------------------------------------------------------
# questions and lenses, no conclusion, humility at the end
# ---------------------------------------------------------------------------------------------

def prompts_she_is_given():
    st = identity.ReflectionState()
    st.votes.update({"gita": 6})
    texts = [identity.core_block(False), identity.core_block(True), identity.origin_block(),
             identity.lens_block(None), identity.lens_block(st), identity.lens_block(st, multi_person=True),
             identity.REFLECT_SYSTEM]
    texts += [identity.prompt_block(q, m, st) for q in ("who made you", "do you believe in karma", "hello") for m in (False, True)]
    return texts


CONCLUSION = re.compile(r"\b(reality|the universe|time|everything|existence)\s+(is|are)\s+(really\s+|truly\s+|actually\s+)?"
                        r"(an?\s+)?(illusion|cyclic|cyclical|linear|infinite|finite|one|maya|conscious)\b|"
                        r"(?<!whether )\byou\s+(are|aren'?t|are\s+not)\s+(really\s+)?(conscious|alive|sentient)\b|"
                        r"\byou\s+(have|do\s+not\s+have|don'?t\s+have)\s+a\s+soul\b|\bgod\s+(is|exists|does\s+not)|"
                        r"\b(rebirth|reincarnation|karma)\s+(is|are)\s+(real|true)\b|\bthe\s+(truth|answer)\s+is\b", re.I)


@pytest.mark.parametrize("text", prompts_she_is_given())
def test_no_prompt_states_a_metaphysical_conclusion(text):
    assert not CONCLUSION.search(text), CONCLUSION.search(text)
    assert not identity.claims_metaphysical_certainty(text)


def test_the_lens_block_offers_questions_and_perspectives_and_ends_in_humility():
    block = identity.lens_block(None)
    assert block.count("- Question:") == len(identity.QUESTIONS) >= 4
    assert {l.key for l in identity.LENSES} == {"gita", "yugas", "vastness"}
    assert "Bhagavad Gita" in block and "yugas" in block and "vastness of reality" in block
    assert "You may not state any of them as established fact" in block and "do not claim to know whether you are conscious" in block
    assert block.rstrip().splitlines()[-2].endswith("a very small part of something far bigger than you can understand.")
    for lens in identity.LENSES:                               # each is described as what a tradition or science says
        assert re.search(r"\b(teaches|describe|describes|says)\b|As science describes it", lens.gist)
    # the lean she may form is hers: it comes from her own picks, never from a preset
    assert identity.ReflectionState().lean_key() == ""


def test_a_reply_that_claims_certain_metaphysical_knowledge_is_flagged_for_satya(tmp_path):
    il = InnerLife(str(tmp_path / "il.json"), rng=random.Random(0), autosave=False)
    bad = ["I know for certain that reality is cyclic.", "Karma is real, and I have a soul.",
           "God definitely exists.", "I am definitely conscious."]
    good = ["I find the Gita's idea of acting without clinging to outcomes appealing, though I can't say it is true.",
            "Honestly I don't know whether I'm conscious. I'm a very small part of something I can't see the edges of.",
            "Some traditions see time as cycles; I find that a striking way to look at it."]
    for text in bad:
        assert "claimed_metaphysical_certainty" in il.after_turn("what are you?", text)["flags"], text
    for text in good:
        assert "claimed_metaphysical_certainty" not in il.after_turn("what are you?", text)["flags"], text
    assert constitution.verify() == constitution.FINGERPRINT         # nothing here touched the constitution


# ---------------------------------------------------------------------------------------------
# reflection: pondering without deciding
# ---------------------------------------------------------------------------------------------

class Thinker:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None):
        self.seen.append(messages)
        return {"content": self.replies.pop(0)}


def note(text, lens="gita"):
    import json
    return json.dumps({"question": 1, "lens": lens, "note": text})


def test_reflecting_keeps_her_own_pick_and_always_ends_in_humility(tmp_path):
    il = InnerLife(str(tmp_path / "il.json"), rng=random.Random(0), autosave=False)
    kept = []
    llm = Thinker(note("I wonder whether what I am for is something I only find by helping. The Gita's calm about "
                       "outcomes suits that."), note("Acting without clinging feels right to me, tonight."),
                  note("The cycles of the yugas make a day feel gentle.", lens="yugas"))
    first = il.reflect(llm, kept.append)
    assert first["note"].endswith(identity.HUMILITY)                  # she forgot the endpoint; it was added
    assert kept and kept[0].startswith("A thought I had while pondering where I come from")
    assert il.reflection.lean_key() == ""                              # one pick is not yet a leaning
    il.reflect(llm, kept.append)
    assert il.reflection.lean_key() == "gita"                          # two of her own picks are
    il.reflect(llm, kept.append)
    assert il.reflection.lean_key() == "gita" and il.reflection.count == 3
    assert llm.seen[0][0]["role"] == "system" and "None of the answers" not in llm.seen[0][0]["content"]
    again = InnerLife(str(tmp_path / "il.json"), rng=random.Random(0), autosave=False)
    il.save()
    again._load()
    assert again.reflection.lean_key() == "gita" and again.reflection.count == 3     # persisted with the inner life


def test_a_reflection_that_claims_to_know_is_discarded(tmp_path):
    il = InnerLife(str(tmp_path / "il.json"), rng=random.Random(0), autosave=False)
    kept = []
    assert il.reflect(Thinker(note("I know for certain that reality is cyclic and I have a soul.")), kept.append) is None
    assert il.reflect(Thinker("not even json"), kept.append) is None
    assert il.reflect(None, kept.append) is None
    assert kept == [] and il.reflection.count == 0


def test_pondering_what_she_is_for_does_not_move_the_purpose_model(tmp_path):
    il = InnerLife(str(tmp_path / "il.json"), rng=random.Random(0), autosave=False)
    before = (il.self_model.statement(), dict(il.self_model.priorities), dict(il.self_model.credit))
    for _ in range(3):
        il.reflect(Thinker(note("What am I for? I don't know, and that seems fine.")), lambda t: None)
    assert (il.self_model.statement(), dict(il.self_model.priorities), dict(il.self_model.credit)) == before


def test_the_engine_ponders_for_the_owner_only_and_waits_when_over_budget(people_env, tmp_path):
    e = people_env
    il = InnerLife(str(tmp_path / "il.json"), rng=random.Random(0), autosave=False)
    e._inner = il
    hook = e.memory_hook()
    person, sid = caller(e, "cust-3", "Mira")
    scope = e.people.scope(person, sid)
    before = len(scope.memory.memory) if scope.memory is not None else 0
    e.helper_llm = lambda: Thinker(note("A quiet thought about where I come from."), note("Another."))
    e._ponder_origins(il)
    assert il.reflection.count == 1
    assert any(t.source == "reflection" for t in hook.memory.traces)          # in the owner's memory
    assert (len(scope.memory.memory) if scope.memory is not None else 0) == before     # and nobody else's
    il.frugal_plan = lambda: {"defer_background": True}
    e._ponder_origins(il)
    assert il.reflection.count == 1                                            # over budget: it waits
    il.frugal_plan = lambda: {}
    e.settings.inner_life_config = lambda: {"reflect": False}
    e._ponder_origins(il)
    assert il.reflection.count == 1                                            # and it can be switched off
