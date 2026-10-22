"""Importance without emotion: goal_relevance x urgency in memory salience, retention, anticipatory concern,
rate-limited mentions, the fallback date parser, and calendar events through the same path."""
import math
import re
from datetime import datetime, timedelta

import pytest

from emotion import anticipation as ant
from emotion.anticipation import Anticipation, parse_event_time, urgency, when_phrase
from emotion.appraisal_engine import Appraisal, AppraisalEngine, fallback_appraisal
from memory.embeddings import HashingEmbedder
from memory.plastic_memory import EmotionGatedMemory, PlasticConfig, PlasticMemory

H = 3600.0
NOW = datetime(2026, 10, 22, 10, 0).timestamp()          # a Thursday morning


def memory(clock, **cfg):
    return PlasticMemory(config=PlasticConfig(**cfg), embedder=HashingEmbedder(), clock=lambda: clock[0])


# ---------------------------------------------------------------------------------------------
# urgency over time
# ---------------------------------------------------------------------------------------------

def test_urgency_rises_to_the_event_and_falls_after_it():
    t = NOW + 3 * 86400
    path = [urgency(t, NOW + h * H) for h in range(0, 73, 6)]
    assert all(b >= a for a, b in zip(path, path[1:]))                  # rising as the event approaches
    assert urgency(t, t) == pytest.approx(1.0)
    assert urgency(t, t - 24 * H) == pytest.approx(math.exp(-24 / 72))
    assert urgency(t, t + 1 * H) < 1.0 and urgency(t, t + 24 * H) < 0.05   # it has passed: fades within hours
    assert urgency(None, NOW) == 0.0 and urgency(0, NOW) == 0.0


def test_salience_is_the_max_of_emotion_surprise_and_goal_times_urgency():
    clock = [NOW]
    m = memory(clock)
    event = NOW + 24 * H
    calm = m.salience(0.0, 0.0)
    assert calm == pytest.approx(m.cfg.salience_floor)
    near = m.salience(0.0, 0.0, goal_relevance=0.9, event_time=event, now=NOW)
    assert near == pytest.approx(0.9 * math.exp(-24 / 72)) and near > calm
    assert m.salience(0.9, 0.0, goal_relevance=0.9, event_time=event, now=NOW) >= 0.9 * 0.9 + 0.1   # emotion still counts
    assert m.salience(0.0, 0.0, goal_relevance=0.0, event_time=event, now=NOW) == pytest.approx(calm)
    far = m.salience(0.0, 0.0, goal_relevance=0.9, event_time=NOW + 30 * 86400, now=NOW)
    assert far == pytest.approx(calm)                                   # too far away to matter yet


def test_a_stored_traces_salience_follows_the_clock_not_the_write_time():
    clock = [NOW]
    m = memory(clock)
    res = m.write("Ravi's dentist appointment is tomorrow at 3pm", key="Ravi's dentist", goal_relevance=0.8,
                  event_time=NOW + 29 * H)
    tr = m.get(res.id)
    start = m.current_salience(tr, NOW)
    assert tr.salience == pytest.approx(m.cfg.salience_floor)           # nothing emotional was stored
    later = m.current_salience(tr, NOW + 20 * H)
    at_event = m.current_salience(tr, NOW + 29 * H)
    after = m.current_salience(tr, NOW + 29 * H + 24 * H)
    assert start < later < at_event == pytest.approx(0.8)
    assert after == pytest.approx(tr.salience)                          # back to the floor once it has passed


def test_goal_fields_survive_save_and_load(tmp_path):
    clock = [NOW]
    path = str(tmp_path / "pm.npz")
    m = PlasticMemory(path, embedder=HashingEmbedder(), clock=lambda: clock[0])
    res = m.write("visa interview in 4 days", goal_relevance=0.7, event_time=NOW + 96 * H)
    m.get(res.id).mentions = 2
    m.save()
    m2 = PlasticMemory(path, embedder=HashingEmbedder(), clock=lambda: clock[0])
    tr = m2.traces[0]
    assert (tr.goal_relevance, tr.event_time, tr.mentions) == (0.7, NOW + 96 * H, 2)


def test_old_files_without_the_new_fields_still_load(tmp_path):
    import json
    import numpy as np
    clock = [NOW]
    path = str(tmp_path / "pm.npz")
    m = PlasticMemory(path, embedder=HashingEmbedder(), clock=lambda: clock[0])
    m.write("a plain old memory")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    for t in meta["traces"]:
        for k in ("goal_relevance", "event_time", "mentions", "last_mention", "acked", "silenced"):
            t.pop(k, None)
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    m2 = PlasticMemory(path, embedder=HashingEmbedder(), clock=lambda: clock[0])
    assert len(m2) == 1 and m2.traces[0].goal_relevance == 0.0 and m2.traces[0].event_time == 0.0


# ---------------------------------------------------------------------------------------------
# retention: upcoming commitments are not evicted by chit-chat
# ---------------------------------------------------------------------------------------------

def stream_chitchat(m, clock, n, start=0):
    for i in range(n):
        clock[0] += 600
        m.write(f"we chatted about topic{start + i} and thing{(start + i) * 7} blue river {i}", valence=0.0, arousal=-0.2)


def test_upcoming_commitment_survives_a_flood_of_chitchat_and_a_plain_fact_does_not():
    clock = [NOW]
    m = memory(clock, capacity=40)
    appt = m.write("Divya's passport renewal appointment is on friday at 9am", key="Divya's passport appointment",
                   goal_relevance=0.5, event_time=NOW + 40 * H)
    plain = m.write("Kiran's favourite sweet is jalebi", key="Kiran's favourite sweet")
    stream_chitchat(m, clock, 150)
    assert m.get(appt.id) is not None, "an upcoming relevant fact was evicted"
    assert m.get(plain.id) is None                                   # the same neutral fact without relevance is gone
    got = m.retrieve("Divya's passport appointment", top_k=1, reinforce=False)
    assert got and "passport renewal" in got[0].text


def test_commitments_resist_decay_for_days_but_only_until_the_event_has_passed():
    clock = [NOW]
    m = memory(clock)
    a = m.write("dentist appointment in 5 days", key="dentist", goal_relevance=0.5, event_time=NOW + 120 * H)
    b = m.write("some neutral remark about socks", key="socks")
    clock[0] = NOW + 100 * H
    m._decay(clock[0])
    assert m.get(a.id) is not None and m.strength(a.id) > 0.1
    assert m.strength(b.id) < 0.3 * m.strength(a.id)                  # unprotected: has mostly faded by now
    clock[0] = NOW + 120 * H + 6 * H + 60 * 24 * H                   # long after the event
    m._decay(clock[0])
    assert m.get(a.id) is None                                       # no longer shielded: ordinary forgetting


def test_eviction_uses_current_salience_so_a_nearer_commitment_outranks_a_further_one():
    clock = [NOW]
    m = memory(clock)
    near = m.write("exam in 1 day", key="exam", goal_relevance=0.6, event_time=NOW + 24 * H)
    far = m.write("flight in 12 days", key="flight", goal_relevance=0.6, event_time=NOW + 288 * H)
    m.write("unrelated chatter about socks", key="socks")
    r = m._retention(NOW)
    idx = {t.id: i for i, t in enumerate(m.traces)}
    assert r[idx[near.id]] > r[idx[far.id]] > r[idx[m.traces[2].id]]


def test_restating_a_commitment_updates_its_time():
    clock = [NOW]
    m = memory(clock)
    first = m.write("dentist appointment is friday at 9", key="dentist", goal_relevance=0.5, event_time=NOW + 48 * H)
    again = m.write("dentist appointment is friday at 9", key="dentist", goal_relevance=0.8, event_time=NOW + 49 * H)
    tr = m.get(first.id)
    assert again.id == first.id and tr.goal_relevance == 0.8 and tr.event_time == NOW + 49 * H


def test_emotion_gating_off_ignores_goal_fields_like_everything_else():
    clock = [NOW]
    m = memory(clock, emotion_gating=False, hardening=False)
    res = m.write("dentist in 2 days", goal_relevance=0.9, event_time=NOW + 48 * H)
    assert m.salience(0, 0, 0.9, NOW + 48 * H, NOW) == 1.0 and m.get(res.id) is not None


# ---------------------------------------------------------------------------------------------
# anticipatory concern: arousal and words
# ---------------------------------------------------------------------------------------------

class FakeMemoryHook:
    def __init__(self, m):
        self.memory = m


def setup_concern(tmp_path, n_events=1, relevance=0.8, hours_ahead=20.0, **kw):
    from emotion.simulated_body import SimulatedBody
    clock = [NOW]
    m = memory(clock)
    body = SimulatedBody(state_file=str(tmp_path / "affect.json"))
    for i in range(n_events):
        m.write(f"Priya's dentist appointment number{i} is tomorrow", key=f"dentist{i}", goal_relevance=relevance,
                event_time=NOW + hours_ahead * H)
    a = Anticipation(lambda: FakeMemoryHook(m), body=body, clock=lambda: clock[0], **kw)
    return a, m, body, clock


def test_concern_grows_as_the_event_approaches_and_ends_when_it_happens(tmp_path):
    a, m, body, clock = setup_concern(tmp_path, hours_ahead=60)
    levels = []
    for h in (0, 20, 40, 55, 59.9):
        clock[0] = NOW + h * H
        levels.append(a.update(clock[0])["level"])
    assert all(b > x for x, b in zip(levels, levels[1:]))
    clock[0] = NOW + 61 * H
    a.update(clock[0])
    assert a.level == 0.0 and not a.items                              # it has happened: no more worry about it


def test_arousal_rise_is_gentle_and_capped_however_much_is_coming_up(tmp_path):
    a, m, body, clock = setup_concern(tmp_path, n_events=25, relevance=1.0, hours_ahead=1.0)
    base = body.get_affect()["arousal"]
    a.update(NOW)
    assert a.level <= 1.0
    after = body.get_affect()["arousal"]
    assert base < after <= base + body.ANTICIPATION_MAX_RISE + 1e-6
    assert after - base <= 0.3 + 1e-6
    (tmp_path / "x").mkdir()
    one, *_ = setup_concern(tmp_path / "x", n_events=1, relevance=0.5, hours_ahead=48)
    one.update(NOW)
    assert one.level < a.level                                          # a distant, modest event is a smaller worry


def test_anticipation_does_not_touch_valence_or_the_prediction_error_record(tmp_path):
    a, m, body, clock = setup_concern(tmp_path)
    v0, errors0 = body.get_affect()["valence"], list(getattr(body, "prediction_errors", []))
    a.update(NOW)
    assert body.get_affect()["valence"] == v0 and list(getattr(body, "prediction_errors", [])) == errors0


def test_body_anticipation_fades_if_the_ticks_stop(tmp_path, monkeypatch):
    import time as _t
    from emotion.simulated_body import SimulatedBody
    body = SimulatedBody(state_file=str(tmp_path / "a.json"))
    base = body.get_affect()["arousal"]
    body.anticipate(1.0)
    peak = body.get_affect()["arousal"]
    real = _t.time()
    monkeypatch.setattr("emotion.simulated_body.time.time", lambda: real + 10 * 3600)
    assert peak > base and body.get_affect()["arousal"] <= base + 0.01


def test_felt_concern_is_in_words_about_the_user_and_never_about_kaki(tmp_path):
    a, m, body, clock = setup_concern(tmp_path, hours_ahead=20)
    a.update(NOW)
    lines = a.concern_lines(now=NOW)
    text = " ".join(lines)
    assert "concern" in text and "tomorrow" in text and "dentist" in text
    assert not re.search(r"\b(urgency|relevance|arousal|level|score|0\.\d)", text, re.I)
    assert "their wellbeing, not yours" in text
    assert not re.search(r"\b(my|me|myself)\b", text.lower().replace("you feel", ""))   # no self-focus


def test_concern_reaches_the_prompt_through_the_inner_life_and_respects_the_constitution(tmp_path):
    import random
    from core.inner_life import InnerLife
    a, m, body, clock = setup_concern(tmp_path, hours_ahead=20)
    a.update(NOW)
    il = InnerLife(path=str(tmp_path / "il.json"), rng=random.Random(0), autosave=False, clock=lambda: NOW,
                   anticipation=a)
    block = il.prompt_block("hello")
    assert "<FELT_SENSE>" in block and "growing concern" in block and "<CONSTITUTION>" in block
    assert "mention it once" in block                                   # the first time, one gentle invitation
    assert "mention it once" not in il.prompt_block("hello again")      # and not on the very next turn


# ---------------------------------------------------------------------------------------------
# no nagging
# ---------------------------------------------------------------------------------------------

def mentions(lines):
    return sum("mention it once" in l for l in lines)


def test_mentions_are_rate_limited_overall_and_per_item(tmp_path):
    a, m, body, clock = setup_concern(tmp_path, n_events=1, hours_ahead=30)
    a.update(NOW)
    assert mentions(a.concern_lines(claim=True, now=NOW)) == 1
    for minutes in (1, 30, 120, 230):                                   # inside the 4 h gap: quiet
        t = NOW + minutes * 60
        a.update(t)
        assert mentions(a.concern_lines(claim=True, now=t)) == 0
    t = NOW + 5 * H                                                     # gap over, but the item's own 12 h gap isn't
    a.update(t)
    assert mentions(a.concern_lines(claim=True, now=t)) == 0
    t = NOW + 13 * H
    a.update(t)
    assert mentions(a.concern_lines(claim=True, now=t)) == 1            # second and last chances are spaced out
    t = NOW + 26 * H
    a.update(t)
    assert mentions(a.concern_lines(claim=True, now=t)) == 1
    t = NOW + 28 * H
    a.update(t)
    assert mentions(a.concern_lines(claim=True, now=t)) == 0            # max_mentions reached: never again
    assert m.traces[0].mentions == 3


def test_ten_pending_events_do_not_produce_a_stream_of_reminders(tmp_path):
    a, m, body, clock = setup_concern(tmp_path, n_events=10, hours_ahead=10)
    total = 0
    for step in range(0, 10 * 12):                                      # ten hours of five-minute turns
        t = NOW + step * 300
        a.update(t)
        total += mentions(a.concern_lines(claim=True, now=t))
    assert total <= 3


def test_acknowledgement_settles_the_concern_and_it_recovers_only_slowly(tmp_path):
    a, m, body, clock = setup_concern(tmp_path, hours_ahead=30)
    a.update(NOW)
    before = a.items[0]["concern"]
    a.concern_lines(claim=True, now=NOW)
    assert a.note_user_turn("yes I know, thanks", now=NOW + 60) == m.traces[0].id
    a.update(NOW + 120)
    assert a.level < 0.5 * (1 - (1 - before))                            # settled: far less than the concern it had
    t = NOW + 24 * H
    a.update(t)
    fresh = m.traces[0].goal_relevance * urgency(m.traces[0].event_time, t)
    assert a.effective_concern(m.traces[0], t) < fresh                    # still below an un-acknowledged one
    assert mentions(a.concern_lines(claim=True, now=NOW + 2 * H)) == 0


def test_an_unrelated_reply_is_not_an_acknowledgement_and_old_mentions_expire(tmp_path):
    a, m, body, clock = setup_concern(tmp_path, hours_ahead=30)
    a.update(NOW)
    a.concern_lines(claim=True, now=NOW)
    assert a.note_user_turn("what's the weather like?", now=NOW + 60) is None
    assert a.note_user_turn("got it", now=NOW + 5 * H) is None            # far too late to be about that mention


def test_asking_to_stop_silences_it_for_good(tmp_path):
    a, m, body, clock = setup_concern(tmp_path, hours_ahead=30)
    a.update(NOW)
    a.concern_lines(claim=True, now=NOW)
    a.note_user_turn("please stop reminding me about that", now=NOW + 60)
    a.update(NOW + 20 * H)
    assert a.items == [] and a.level == 0.0


# ---------------------------------------------------------------------------------------------
# the fallback parser
# ---------------------------------------------------------------------------------------------

def at(text, now=NOW):
    ts = parse_event_time(text, now)
    return datetime.fromtimestamp(ts) if ts else None


@pytest.mark.parametrize("text,expected", [
    ("my dentist appointment is tomorrow at 9", datetime(2026, 10, 23, 9, 0)),
    ("my dentist appointment is tomorrow at 3pm", datetime(2026, 10, 23, 15, 0)),
    ("meeting on friday at 3pm", datetime(2026, 10, 23, 15, 0)),
    ("visa interview next monday", datetime(2026, 11, 2, 9, 0)),
    ("pay rent in 3 days", datetime(2026, 10, 25, 9, 0)),
    ("renewal in two weeks", datetime(2026, 11, 5, 9, 0)),
    ("flight on 2026-11-12 at 17:30", datetime(2026, 11, 12, 17, 30)),
    ("exam on nov 12", datetime(2026, 11, 12, 9, 0)),
    ("exam 12 November at 10am", datetime(2026, 11, 12, 10, 0)),
    ("tonight at 8pm dinner with Sam", datetime(2026, 10, 22, 20, 0)),
    ("take the pills at noon today", datetime(2026, 10, 22, 12, 0)),
    ("remind me in 2 hours", datetime(2026, 10, 22, 12, 0)),
    ("deadline is next week", datetime(2026, 10, 29, 9, 0)),
    ("the day after tomorrow is the interview", datetime(2026, 10, 24, 9, 0)),
    ("doctor on 25/10", datetime(2026, 10, 25, 9, 0)),
    ("refill due on jan 5", datetime(2027, 1, 5, 9, 0)),
])
def test_parser_finds_future_times(text, expected):
    assert at(text) == expected


@pytest.mark.parametrize("text", [
    "I went to the dentist yesterday", "that was last friday", "3 days ago I called him", "the bus was a bit late",
    "I love fridays", "lol friday was great", "I had 5 coffees", "", "we talked about the weather",
    "it costs 12 dollars", "I am 30 years old",
])
def test_parser_ignores_the_past_and_chit_chat(text):
    assert parse_event_time(text, NOW) is None


def test_parser_works_without_dateutil(monkeypatch):
    monkeypatch.setattr(ant, "_dateutil_parser", None)
    assert at("doctor on 25/10") == datetime(2026, 10, 25, 9, 0)
    assert at("dentist 3/11 at 4pm") == datetime(2027, 3, 11, 16, 0)       # ambiguous d/m or m/d: read as month/day, next occurrence
    assert at("meeting on friday at 3pm") == datetime(2026, 10, 23, 15, 0)


def test_parser_works_with_dateutil_when_installed():
    pytest.importorskip("dateutil")
    assert at("doctor on 25/10/2026") == datetime(2026, 10, 25, 9, 0)


def test_when_phrases_have_no_digits():
    for hours in (0.5, 5, 20, 40, 60, 100, 200, 800):
        assert not re.search(r"\d", when_phrase(NOW + hours * H, NOW))
    assert when_phrase(NOW + 20 * H, NOW) == "tomorrow"


# ---------------------------------------------------------------------------------------------
# appraisal dimensions
# ---------------------------------------------------------------------------------------------

class FakeLLM:
    def __init__(self, content):
        self.content, self.calls = content, 0

    def chat(self, messages):
        self.calls += 1
        if isinstance(self.content, Exception):
            raise self.content
        return {"content": self.content}


def test_evaluate_input_keeps_its_old_contract():
    llm = FakeLLM('{"emotions": {"joy": 0.7}, "entities": ["Ravi"]}')
    emotions, entities = AppraisalEngine(llm).evaluate_input("Ravi got the job!")
    assert emotions == {"joy": 0.7} and entities == ["Ravi"]
    emotions, entities = AppraisalEngine(FakeLLM(RuntimeError("down"))).evaluate_input("hello")
    assert set(emotions.values()) == {0.0} and entities == []


def test_llm_appraisal_returns_goal_relevance_and_event_time():
    iso = datetime.fromtimestamp(NOW + 30 * H).replace(microsecond=0).isoformat()
    llm = FakeLLM('```json\n{"emotions": {"fear": 0.1}, "entities": ["dentist"], "goal_relevance": 0.9, '
                  f'"event_time": "{iso}"}}\n```')
    ap = AppraisalEngine(llm).appraise("dentist tomorrow at 3", now=NOW)
    assert ap.goal_relevance == 0.9 and ap.event_epoch == pytest.approx(NOW + 30 * H)
    assert ap.emotions == {"fear": 0.1} and ap.entities == ["dentist"]


def test_llm_that_omits_the_new_fields_still_gets_the_parser_and_default_relevance():
    ap = AppraisalEngine(FakeLLM('{"emotions": {}, "entities": []}')).appraise("my flight is tomorrow at 6pm", now=NOW)
    assert ap.goal_relevance == 0.5 and ap.event_epoch == datetime(2026, 10, 23, 18, 0).timestamp()
    chat = AppraisalEngine(FakeLLM('{"emotions": {}, "entities": [], "goal_relevance": 0.0}')).appraise("nice weather", now=NOW)
    assert chat.goal_relevance == 0.0 and chat.event_time is None


def test_a_judged_low_relevance_is_respected_and_past_or_bad_times_are_dropped():
    low = AppraisalEngine(FakeLLM('{"emotions": {}, "entities": [], "goal_relevance": 0.1, "event_time": null}'))
    ap = low.appraise("I might watch a film tomorrow", now=NOW)
    assert ap.goal_relevance == 0.1 and ap.event_time is not None
    past = AppraisalEngine(FakeLLM('{"emotions": {}, "entities": [], "goal_relevance": 0.9, "event_time": "2020-01-01T10:00:00"}'))
    assert past.appraise("it was a long time ago", now=NOW).event_time is None
    junk = AppraisalEngine(FakeLLM('{"emotions": {}, "entities": [], "goal_relevance": 0.9, "event_time": "soon"}'))
    assert junk.appraise("nothing dated here", now=NOW).event_time is None


def test_no_llm_fallback_uses_the_parser_and_default_relevance():
    ap = AppraisalEngine(None).appraise("visa appointment next monday at 10am", now=NOW)
    assert ap.goal_relevance == 0.5 and ap.event_epoch == datetime(2026, 11, 2, 10, 0).timestamp()
    broken = AppraisalEngine(FakeLLM(RuntimeError("down"))).appraise("rent is due in 3 days", now=NOW)
    assert broken.goal_relevance == 0.5 and broken.event_time
    none = AppraisalEngine(FakeLLM(RuntimeError("down"))).appraise("the bus was late", now=NOW)
    assert none.goal_relevance == 0.0 and none.event_time is None and set(none.emotions.values()) == {0.0}


def test_relevance_follows_the_purpose_models_priorities_a_little():
    base = AppraisalEngine(None).appraise("remind me about the dentist tomorrow at 9", now=NOW).goal_relevance
    favoured = AppraisalEngine(None, priorities=lambda: {"planning": 0.4, "explaining": 0.1, "practical_tasks": 0.1,
                                                         "emotional_support": 0.1, "home_and_devices": 0.1,
                                                         "advice_and_feedback": 0.1, "companionship": 0.1})
    disfavoured = AppraisalEngine(None, priorities=lambda: {"planning": 0.04, "explaining": 0.2, "practical_tasks": 0.2,
                                                            "emotional_support": 0.2, "home_and_devices": 0.12,
                                                            "advice_and_feedback": 0.12, "companionship": 0.12})
    hi = favoured.appraise("remind me about the dentist tomorrow at 9", now=NOW).goal_relevance
    lo = disfavoured.appraise("remind me about the dentist tomorrow at 9", now=NOW).goal_relevance
    assert lo < base < hi <= 1.0 and hi / base <= 1.25 + 1e-9 and lo / base >= 0.8 - 1e-9


def test_a_known_event_time_skips_the_llm_and_uses_the_same_rule():
    llm = FakeLLM("{}")
    ap = AppraisalEngine(llm).appraise("Dentist", now=NOW, event_time=NOW + 26 * H)
    assert llm.calls == 0 and ap.goal_relevance == 0.5 and ap.event_epoch == pytest.approx(NOW + 26 * H)
    assert fallback_appraisal("Dentist", NOW, NOW - 5 * H).event_time is None       # an event in the past is nothing


# ---------------------------------------------------------------------------------------------
# paths into memory
# ---------------------------------------------------------------------------------------------

def test_memory_hook_notices_commitments_even_with_no_appraisal_at_all():
    clock = [NOW]
    m = memory(clock)
    hook = EmotionGatedMemory(m, affect=lambda: {"valence": 0.0, "arousal": -0.2})
    res = hook.observe("my passport appointment is on friday at 10am")
    tr = m.get(res.id)
    assert tr.goal_relevance == 0.5 and tr.event_time == datetime(2026, 10, 23, 10, 0).timestamp()
    chat = hook.observe("the bus was a bit late today")
    assert m.get(chat.id).goal_relevance == 0.0 and m.get(chat.id).event_time == 0.0


def test_an_explicit_appraisal_overrides_the_fallback():
    clock = [NOW]
    m = memory(clock)
    hook = EmotionGatedMemory(m, affect=lambda: {})
    res = hook.observe("my passport appointment is on friday at 10am", goal_relevance=0.95, event_time=NOW + 50 * H)
    tr = m.get(res.id)
    assert tr.goal_relevance == 0.95 and tr.event_time == NOW + 50 * H


def test_calendar_events_flow_through_the_same_appraisal_and_urgency_path(tmp_path, monkeypatch):
    from core.engine import Engine
    from core.settings import Settings
    from tools.registry import Tool, ToolRegistry
    clock = [NOW]
    m = memory(clock)
    hook = EmotionGatedMemory(m, affect=lambda: {})
    start = datetime.fromtimestamp(NOW + 26 * H).replace(second=0, microsecond=0)
    events = [{"summary": "Dentist with Dr Rao", "start": start.isoformat(), "end": (start + timedelta(hours=1)).isoformat()},
              {"summary": "Old event", "start": (datetime.fromtimestamp(NOW) - timedelta(days=2)).isoformat()}]
    reg = ToolRegistry()
    reg.register(Tool("calendar_list_events", "list", lambda a: events, {"type": "object", "properties": {}},
                      requires_approval=False))
    e = Engine(Settings())
    e.tools = reg
    monkeypatch.setattr(e, "memory_hook", lambda: hook)
    assert e.sync_calendar(NOW) == 1                                     # the past event is skipped
    tr = m.traces[0]
    assert tr.source == "calendar" and "Dentist with Dr Rao" in tr.text
    assert tr.goal_relevance == 0.5 and tr.event_time == pytest.approx(start.timestamp())
    assert m.current_salience(tr, NOW + 20 * H) > m.current_salience(tr, NOW)      # same urgency curve as spoken facts
    assert e.sync_calendar(NOW + 600) == 1 and len(m) == 1                          # re-syncing doesn't duplicate it


def test_engine_tick_feeds_the_body_and_the_inner_lifes_concern(tmp_path, monkeypatch):
    import random
    from core.engine import Engine
    from core.inner_life import InnerLife
    from core.settings import Settings
    clock = [NOW]
    m = memory(clock)
    hook = EmotionGatedMemory(m, affect=lambda: {})
    m.write("dentist appointment is tomorrow at 9", key="dentist", goal_relevance=0.8, event_time=NOW + 20 * H)
    a = Anticipation(lambda: hook, body=None, clock=lambda: NOW)
    e = Engine(Settings())
    e._inner = InnerLife(path=str(tmp_path / "il.json"), rng=random.Random(0), autosave=False, anticipation=a)
    monkeypatch.setattr(e, "sync_calendar", lambda now=None: 0)
    out = e.maybe_anticipate(NOW)
    assert out["items"] == 1 and "dentist" in " ".join(a.concern_lines(now=NOW))
