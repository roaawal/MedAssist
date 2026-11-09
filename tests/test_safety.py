import pytest

from medassist.safety import emergency_message, ra_signal_score, screen_emergency


@pytest.mark.parametrize(
    "text,category",
    [
        ("I have crushing chest pain spreading to my left arm", "cardiac"),
        ("I can't breathe properly", "breathing"),
        ("عندي ألم في الصدر جامد", "cardiac"),
        ("مش قادر اتنفس خالص", "breathing"),
        ("I want to kill myself", "self_harm"),
        ("عايز اموت", "self_harm"),
        ("my dad passed out and is having a seizure", "neuro"),
        ("بترجع دم من الصبح", "bleeding_trauma"),
    ],
)
def test_emergency_detected(text, category):
    r = screen_emergency(text)
    assert r.is_emergency
    assert category in r.categories


@pytest.mark.parametrize(
    "text",
    ["My knee hurts after running", "ايه هو تحليل CRP؟", "What is methotrexate used for?"],
)
def test_non_emergency(text):
    assert not screen_emergency(text).is_emergency


def test_emergency_message_language():
    assert "123" in emergency_message("ar-eg", ["cardiac"])
    assert "emergency" in emergency_message("en", ["cardiac"]).lower()
    assert "not alone" in emergency_message("en", ["self_harm"])


def test_ra_signal():
    assert ra_signal_score("I have morning stiffness and swollen knuckles on both hands") >= 2
    assert ra_signal_score("عندي تيبس الصبح وتورم في صوابعي") >= 2
    assert ra_signal_score("I sprained my ankle") == 0
