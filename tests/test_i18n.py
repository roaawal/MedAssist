from medassist.i18n import detect_language, t


def test_english():
    assert detect_language("What does a high ESR mean?") == "en"


def test_msa():
    assert detect_language("ما هي أعراض التهاب المفاصل الروماتويدي؟") == "ar"


def test_egyptian():
    assert detect_language("ايدي بتوجعني اوي الصبح ومش عارف اعمل ايه") == "ar-eg"


def test_ui_strings():
    assert t("login", "ar-eg") == "تسجيل الدخول"
    assert t("missing_key", "en") == "missing_key"
