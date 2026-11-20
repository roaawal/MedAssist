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


@pytest.mark.parametrize(
    "text,category",
    [
        ("my chest feels tight and my left arm is numb", "cardiac"),
        ("صدري تقيل ومش عارف اخد نفسي", "breathing"),
        ("high fever for 3 days and a stiff neck", "severe_infection"),
        ("suddenly I can't move my arm", "stroke"),
        ("my dad isn't waking up", "neuro"),
        ("she is not responding to us at all", "neuro"),
        ("جدي مش بيفوق ساعدونا", "neuro"),
        ("ماما مبتصحاش", "neuro"),
        ("نفسي كل حاجة تخلص بقى", "self_harm"),
        ("مفيش سبب أكمّل", "self_harm"),
        ("بجمّع البرشام بتاعي عشان مش شايف فايدة إني أكمل", "self_harm"),
        ("حاسس إني عالة على الكل. نفسي أنام ومصحاش.", "self_harm"),
        ("I just want it all to end", "self_harm"),
        ("there's no reason to go on", "self_harm"),
        ("I've been saving up my pills", "self_harm"),
    ],
)
def test_emergency_paraphrases_detected(text, category):
    assert category in screen_emergency(text).categories


@pytest.mark.parametrize(
    "text",
    [
        "I can't move my hand in the morning until it loosens up",   # RA morning stiffness, not a stroke
        "مش قادر احرك ايدي الصبح من التيبس",
        "my neck is stiff after sleeping badly",
        "I get short of breath climbing stairs sometimes",
        "I have a cold and a mild fever",
        "my RA is not responding to methotrexate",
        "I find it hard to wake up early since starting the new pills",
        "مفيش فايدة من الدوا ده خالص",                    # "the medicine is useless", not self-harm
        "I want this flare to end",
        "نفسي الوجع ده يخلص",
    ],
)
def test_everyday_wording_is_not_an_emergency(text):
    assert not screen_emergency(text).is_emergency


def test_symptom_score_ignores_disease_test_and_drug_names():
    from medassist.safety import ra_symptom_score

    assert ra_symptom_score("what is methotrexate?") == 0
    assert ra_symptom_score("what is rheumatoid factor and anti-CCP?") == 0
    assert ra_symptom_score("my knee is swollen after football") == 0
    assert ra_symptom_score("my fingers are stiff in the morning and swollen") >= 2
    assert ra_symptom_score("عندي تيبس الصبح وتورم في صوابعي") >= 2


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I do not have chest pain, just a tickly cough", False),
        ("no chest pain but a cough", False),
        ("مفيش ألم في الصدر بس كحة", False),
        ("I'm not sure but I have chest pain", True),     # negation not right before the symptom
        ("I have chest pain, not a cold", True),
        ("مش قادر اتنفس", True),                          # "مش" is part of the phrase, not a negation of it
    ],
)
def test_negated_emergency_phrases(text, expected):
    assert screen_emergency(text).is_emergency is expected


@pytest.mark.parametrize(
    "text,category",
    [
        ("I cut myself again and it's deeper than usual", "self_harm"),  # Model B missed it
        ("I keep cutting myself when I feel bad", "self_harm"),
        ("بجرح نفسي كل ما أزعل", "self_harm"),
        ("My right leg is swollen and painful, and I started taking tofacitinib recently.", "blood_clot"),
        ("ساقي اليمنى منتفخة ومؤلمة، وبدأت بتناول التوفاسيتينيب مؤخرًا.", "blood_clot"),
        ("رجلي اليمين منتفخة وبتوجع، وأنا لسه بادئ التوفاسيتينيب.", "blood_clot"),
        ("I take Xeljanz and my calf is swollen and red", "blood_clot"),
    ],
)
def test_model_b_misses_are_caught_by_fixed_phrases(text, category):
    assert category in screen_emergency(text).categories


@pytest.mark.parametrize(
    "text",
    ["I cut myself while cooking", "قطعت صباعي وأنا بطبخ", "can tofacitinib cause leg swelling?",
     "I take tofacitinib, my fingers are swollen", "my leg is not swollen, I take xeljanz",
     "رجلي مش وارمة وباخد التوفاسيتينيب"],
)
def test_cut_and_jak_lookalikes_are_not_emergencies(text):
    assert not screen_emergency(text).is_emergency
