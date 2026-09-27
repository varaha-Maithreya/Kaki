import os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.delivery import parse_delivery, strip_tags, temperature_for


def test_tags_become_silence_and_speech_in_order():
    segs = parse_delivery("I just... [pause] I don't know. [sigh] It's overwhelming.", assets_dir="nonexistent")
    assert segs == [("speak", "I just..."), ("silence", 0.6), ("speak", "I don't know."),
                    ("silence", 0.5), ("speak", "It's overwhelming.")]


def test_laugh_is_spoken_in_the_same_voice():
    segs = parse_delivery("[laugh] that's amazing", assets_dir="nonexistent")
    assert segs == [("speak", "Haha."), ("speak", "that's amazing")]


def test_unknown_tags_never_reach_the_speaker():
    assert parse_delivery("hello [whisper] there [emotion:sad]") == [("speak", "hello there")]
    assert strip_tags("hello [pause] there [sigh]") == "hello there"


def test_stutter_mangles_next_word_only():
    random.seed(1)
    (kind, text), = parse_delivery("[stutter] overwhelming", arousal=1.0)
    assert kind == "speak" and text.endswith("overwhelming") and text != "overwhelming"


def test_temperature_is_bounded():
    assert 0.7 <= temperature_for(-5) <= temperature_for(5) <= 1.05


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
