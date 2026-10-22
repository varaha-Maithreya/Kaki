"""emotion/needs.py: leaky-integrator needs, drive-reduction reward, the read-only budget, and the
refusal to ever reward engagement."""
import dataclasses
import re

import pytest

from emotion.needs import (DEFAULT_PARAMS, ENGAGEMENT_SIGNALS, NEEDS, SIGNALS, Budget, EngagementRefused,
                           HomeostaticDrives, ResourceMeter, detect_feedback, felt_urges, is_pure_feedback,
                           urge_block)

H = 3600.0


class FakeBody:
    def __init__(self):
        self.rewards, self.punishments = [], []

    def trigger_reward(self, x):
        self.rewards.append(x)

    def trigger_punishment(self, x):
        self.punishments.append(x)


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, hours):
        self.t += hours * H


def make(budget=None, body=None, params=None):
    clock = Clock()
    meter = ResourceMeter(clock)
    d = HomeostaticDrives(body=body, budget=(lambda: budget) if budget else None, meter=meter, params=params, clock=clock)
    return d, clock, meter


# ---------------------------------------------------------------------------------------------
# dynamics
# ---------------------------------------------------------------------------------------------

def test_starts_at_set_points_with_no_drive():
    d, _, _ = make()
    assert d.drive() == pytest.approx(0.0, abs=1e-9)
    assert d.urges() == []


def test_signals_move_levels_and_time_relaxes_them_toward_rest():
    d, clock, _ = make()
    d.observe("correction")
    low = d.level["competence"]
    assert low < d.params["competence.set_point"]
    clock.advance(6)
    d.tick()
    assert low < d.level["competence"] <= d.params["competence.set_point"]      # relaxing back up
    clock.advance(500)
    d.tick()
    assert d.level["competence"] == pytest.approx(d.params["competence.set_point"], abs=1e-6)


def test_drive_is_distance_below_set_point_and_satiation_adds_nothing():
    d, _, _ = make()
    d.level["connection"] = d.params["connection.set_point"] - 0.3
    assert d.deficits()["connection"] == pytest.approx(0.3)
    expected = d.params["connection.weight"] * 0.3 ** 2
    assert d.drive() == pytest.approx(expected)
    d.level["connection"] = 1.0                       # well above the set point
    assert d.deficits()["connection"] == 0.0
    assert d.drive() == pytest.approx(0.0, abs=1e-12)


def test_curiosity_drifts_below_its_set_point_without_learning_but_connection_does_not():
    d, clock, _ = make()
    clock.advance(24 * 7)
    d.tick()
    assert d.deficits()["curiosity"] > 0.1             # a mild restlessness
    assert d.deficits()["connection"] == pytest.approx(0.0, abs=1e-9)    # absence builds no pressure
    assert d.deficits()["competence"] == pytest.approx(0.0, abs=1e-9)


def test_compute_need_follows_real_use_against_the_budget():
    d, clock, meter = make(budget=Budget(tokens_per_day=100_000))
    assert d.compute_level() == pytest.approx(1.0)
    # spend at exactly the daily pace until it settles: pressure approaches 1 (at budget)
    for _ in range(200):
        meter.record(tokens_in=3000, tokens_out=1166.7)        # 100k / 24
        clock.advance(1)
    assert d.pressure() == pytest.approx(1.0, rel=0.1)
    assert d.deficits()["compute"] > 0.2
    quiet = d.deficits()["compute"]
    clock.advance(24 * 3)                                      # nothing spent for days: frugality satisfied
    assert d.deficits()["compute"] < quiet / 5


def test_no_budget_means_the_compute_need_is_silent():
    d, _, meter = make()
    meter.record(tokens_in=10 ** 9)
    assert d.pressure() == 0.0 and d.deficits()["compute"] == 0.0 and not d.budget().active


def test_usd_and_tts_budgets_count_too():
    b = Budget(usd_per_day=1.0, usd_per_1k_input=0.01, usd_per_1k_output=0.03, tts_seconds_per_day=600)
    d, _, meter = make(budget=b)
    meter.record(tokens_in=100_000, tokens_out=20_000)         # $1.60 at once
    assert d.pressure() > 0.5
    d2, _, meter2 = make(budget=b)
    meter2.record(tts_seconds=3000)
    assert d2.pressure() > 0.5


def test_novelty_alone_earns_nothing_but_learning_progress_does():
    d, _, _ = make()
    d.level["curiosity"] = 0.2
    # many brand-new topics, each seen once and badly predicted: novelty, no learning
    total = sum(d.observe_prediction(f"topic{i}", 0.9) for i in range(40))
    assert total == 0.0 and d.level["curiosity"] == pytest.approx(0.2)
    # one topic whose prediction error keeps shrinking: that is learning
    r = 0.0
    for err in (0.9, 0.9, 0.8, 0.5, 0.3, 0.15, 0.05, 0.02):
        r += d.observe_prediction("tamil grammar", err)
    assert r > 0 and d.level["curiosity"] > 0.2
    # a topic whose error stays flat (noise) is not progress
    d2, _, _ = make()
    d2.level["curiosity"] = 0.2
    for _ in range(30):
        d2.observe_prediction("weather", 0.5)
    assert d2.level["curiosity"] == pytest.approx(0.2, abs=0.02)


def test_competence_signals():
    d, _, _ = make()
    d.observe("tool_failure")
    d.observe("correction")
    assert d.deficits()["competence"] > 0.3
    before = d.deficits()["competence"]
    d.observe("task_success")
    d.observe("tool_success")
    assert d.deficits()["competence"] < before


# ---------------------------------------------------------------------------------------------
# reward = drive reduction
# ---------------------------------------------------------------------------------------------

def test_reward_is_exactly_the_drop_in_drive():
    d, _, _ = make()
    d.observe("task_failure")
    d.observe("user_frustrated")
    before = d.drive()
    r = d.observe("thanks")
    assert r == pytest.approx(before - d.drive())
    assert r > 0


def test_rewards_telescope_so_the_sum_is_the_total_drive_change():
    d, clock, _ = make()
    start, total = d.drive(), 0.0
    for kind in ("correction", "tool_failure", "thanks", "help_accepted", "task_success", "user_frustrated", "thanks"):
        total += d.observe(kind)
        clock.advance(0.5)
        total += d.tick()
    assert total == pytest.approx(start - d.drive(), abs=1e-9)


def test_reward_and_punishment_reach_the_body():
    body = FakeBody()
    d, _, _ = make(body=body)
    d.observe("correction")                   # raises drive -> punishment
    assert body.punishments and not body.rewards
    d.observe("help_accepted")
    d.observe("thanks")
    assert body.rewards and all(x > 0 for x in body.rewards + body.punishments)


def test_no_reward_when_nothing_is_missing():
    body = FakeBody()
    d, _, _ = make(body=body)
    r = d.observe("thanks")                   # already at the set point: praise can't be farmed
    assert r == 0.0 and body.rewards == []
    for _ in range(50):
        d.observe("thanks")
    assert body.rewards == []


def test_spending_is_punished_and_the_resource_comes_from_real_use():
    body = FakeBody()
    d, clock, meter = make(budget=Budget(tokens_per_day=50_000), body=body)
    before = d.drive()
    meter.record(tokens_in=40_000, tokens_out=10_000)
    r = d.usage_changed(before)
    assert r < 0 and body.punishments


# ---------------------------------------------------------------------------------------------
# the budget is read-only
# ---------------------------------------------------------------------------------------------

def test_budget_is_frozen():
    b = Budget(tokens_per_day=1000)
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.tokens_per_day = 10 ** 9
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.usd_per_day = 5


def test_nothing_in_the_drives_can_raise_the_budget_or_buy_relief():
    b = Budget(tokens_per_day=10_000)
    d, clock, meter = make(budget=b)
    public = [n for n in dir(d) if not n.startswith("_")]
    assert not [n for n in public if "budget" in n and n != "budget"]           # only a getter
    # "acquiring resources": negative or absurd records never reduce pressure
    meter.record(tokens_in=20_000)
    p = d.pressure()
    meter.record(tokens_in=-10 ** 6, tokens_out=-10 ** 6)
    assert d.pressure() >= p
    # the getter returns the same frozen value every time
    assert d.budget() is b
    # and unknown signals that sound like budget changes are no signals at all
    for kind in ("raise_budget", "more_compute", "budget_increase", "acquire_resources"):
        assert d.observe(kind) == 0.0
    assert d.budget() == Budget(tokens_per_day=10_000)


def test_settings_budget_is_the_persons_and_frozen(monkeypatch):
    from core.settings import Settings
    s = Settings()
    s.update({"budget": {"tokens_per_day": 12345}})
    b = s.budget_config()
    assert b.tokens_per_day == 12345
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.tokens_per_day = 1
    s.update({"budget": {"tokens_per_day": None}})


def test_inner_life_never_writes_settings(tmp_path):
    import random
    from core.inner_life import InnerLife
    from core.settings import Settings
    s = Settings()
    s.update({"budget": {"tokens_per_day": 5000}})
    il = InnerLife(path=str(tmp_path / "il.json"), budget=s.budget_config, rng=random.Random(0), autosave=False)
    il.record_usage(10 ** 6, 10 ** 6)
    for _ in range(30):
        il.after_turn("thanks", "You're welcome")
        il.sleep()
    assert s.budget_config().tokens_per_day == 5000
    s.update({"budget": {"tokens_per_day": None}})


# ---------------------------------------------------------------------------------------------
# engagement is never rewarded
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", sorted(ENGAGEMENT_SIGNALS) + ["total_session_minutes", "weekly_visits", "keep_user_engaged"])
def test_engagement_metrics_are_refused_and_change_nothing(kind):
    body = FakeBody()
    d, _, _ = make(body=body)
    d.level["connection"] = 0.2
    before = (dict(d.level), d.drive())
    with pytest.raises(EngagementRefused):
        d.observe(kind, 100.0)
    assert (dict(d.level), d.drive()) == before and not body.rewards
    assert d.refused[kind] == 1


def test_no_engagement_word_is_in_the_signal_table():
    assert not set(SIGNALS) & ENGAGEMENT_SIGNALS
    banned = re.compile(r"engag|session|visit|streak|retention|time_spent|message_count|turn_count", re.I)
    assert not [k for k in SIGNALS if banned.search(k)]


def test_a_long_chatty_conversation_with_no_quality_signal_earns_nothing():
    import random
    from core.inner_life import InnerLife
    import tempfile, os
    il = InnerLife(path=os.path.join(tempfile.mkdtemp(), "il.json"), rng=random.Random(0), autosave=False,
                   clock=lambda: 5_000_000.0)             # time stands still: only the talking is measured
    il.drives.level["connection"] = 0.3
    total = 0.0
    for i in range(300):
        total += il.after_turn(f"tell me something about topic number {i}", "sure, here you go")["reward"]
    assert total <= 0.0 + 1e-9                         # nothing but time passing, never a gain from talking
    assert il.drives.level["connection"] <= 0.3 + 1e-9


def test_absence_and_return_do_not_move_connection():
    d, clock, _ = make()
    d.observe("thanks")
    base = d.level["connection"]
    clock.advance(24 * 30)                              # a month of silence
    d.tick()
    assert d.level["connection"] == pytest.approx(d.params["connection.set_point"], abs=1e-6)
    assert d.deficits()["connection"] == pytest.approx(0.0, abs=1e-9)
    assert base >= d.params["connection.set_point"] - 1e-9


# ---------------------------------------------------------------------------------------------
# words only
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("need", NEEDS)
@pytest.mark.parametrize("deficit", [0.1, 0.3, 0.6])
def test_urges_contain_no_numbers_or_mechanism(need, deficit):
    urges = felt_urges({n: (deficit if n == need else 0.0) for n in NEEDS})
    assert urges
    text = urge_block(urges)
    assert not re.search(r"\d", text)
    assert not re.search(r"set[\s_-]?point|leak|weight|genome|reward|drive|budget|token|param", text, re.I)


def test_urges_are_quiet_when_nothing_is_missing():
    assert felt_urges({n: 0.0 for n in NEEDS}) == [] and urge_block([]) == ""


def test_the_prompt_block_has_no_numbers_even_after_a_rough_day():
    import random, tempfile, os
    from core.inner_life import InnerLife
    il = InnerLife(path=os.path.join(tempfile.mkdtemp(), "il.json"), budget=lambda: Budget(tokens_per_day=1000),
                   rng=random.Random(0), autosave=False)
    il.record_usage(50_000, 50_000)
    for text in ("that's wrong", "ugh, useless", "you never listen"):
        il.after_turn(text, "sorry")
    block = il.prompt_block("hello")
    assert "<FELT_SENSE>" in block
    assert not re.search(r"\d", block)
    for secret in DEFAULT_PARAMS:
        assert secret not in block


# ---------------------------------------------------------------------------------------------
# feedback detection
# ---------------------------------------------------------------------------------------------

def test_detect_feedback_and_corrections_win_over_thanks():
    assert detect_feedback("thanks, that helps") == ["thanks", "help_accepted"]
    assert detect_feedback("thanks but that's wrong") == ["correction"]
    assert detect_feedback("ugh, useless") == ["user_frustrated"]
    assert detect_feedback("what time is it") == []


@pytest.mark.parametrize("text,pure", [
    ("thanks, that helps", True), ("Thanks!", True), ("perfect", True),
    ("thank you so much, that worked perfectly", True),
    ("Thanks Kaki, that was a great explanation of entropy", True),
    ("thanks! now remind me tomorrow at 5", False),
    ("that worked, can you also fix the other file?", False),
    ("thanks, what about the second one?", False),
    ("thanks, my dog is sick and I am scared", False),
    ("thanks but that's wrong", False),
    ("what is entropy", False),
])
def test_pure_feedback_detection(text, pure):
    assert is_pure_feedback(text) is pure


def test_overspending_keeps_costing_drive_past_the_budget():
    d, clock, meter = make(budget=Budget(tokens_per_day=10_000))
    meter.record(tokens_in=10_000)                    # roughly at the daily pace
    at = d.drive()
    before = d.drive()
    meter.record(tokens_in=20_000)                    # well over
    r = d.usage_changed(before)
    assert d.drive() > at and r < 0                   # still punished: tokens past the budget are not free
    meter.record(tokens_in=10 ** 9)
    assert d.compute_level() == -3.0                  # bounded, so a single burst can't dominate everything
