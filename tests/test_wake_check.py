from server import _match_wake_phrase


def test_wake_match_exact_and_phonetic():
    assert _match_wake_phrase("Hey Jasmine", "jasmine", "") == (True, "")
    assert _match_wake_phrase("Hey Yasmine", "jasmine", "") == (True, "")
    assert _match_wake_phrase("Hey Jasmin turn on the living room lights", "jasmine", "") == (
        True,
        "turn on the living room lights",
    )
    assert _match_wake_phrase("OK jazmine, what time is it?", "jasmine", "") == (
        True,
        "what time is it",
    )


def test_wake_match_rejects_bare_name_and_noise():
    assert _match_wake_phrase("Jasmine", "jasmine", "") == (False, "")
    assert _match_wake_phrase("jasmine", "jasmine", "") == (False, "")
    assert _match_wake_phrase("<noise>", "jasmine", "") == (False, "")
    assert _match_wake_phrase("00:00:01", "jasmine", "") == (False, "")
    assert _match_wake_phrase("NONE", "jasmine", "") == (False, "")
    assert _match_wake_phrase("Turn on my living room lights", "jasmine", "") == (False, "")
    assert _match_wake_phrase("Mmm.", "jasmine", "") == (False, "")
