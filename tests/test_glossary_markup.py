"""Glossary terms in chat answers: bold with the meaning on hover (glossary_markup.py)."""

from medassist.glossary_markup import annotate
from medassist.tools.glossary import load_glossary


def _marked(html: str) -> list[str]:
    import re

    return re.findall(r'<span class="gl"[^>]*><b>(.*?)</b></span>', html)


def test_terms_are_bold_with_meaning_first_mention_only():
    out = annotate("Methotrexate is a DMARD. Take methotrexate weekly; check your CRP.")
    assert _marked(out) == ["Methotrexate", "DMARD", "CRP"]
    assert 'data-tip="Methotrexate: A DMARD taken once a week' in out


def test_aliases_and_brand_names_show_the_main_entry():
    out = annotate("Ibuprofen and Humira")
    assert _marked(out) == ["Ibuprofen", "Humira"]
    assert 'data-tip="NSAIDs:' in out and 'data-tip="TNF inhibitors:' in out


def test_short_abbreviations_only_in_capitals_and_whole_words():
    assert _marked(annotate("Ra was a sun god; drama; brave")) == []
    assert _marked(annotate("Your RA and your CRP")) == ["RA", "CRP"]


def test_arabic_terms_with_attached_prefixes_and_arabic_meaning():
    out = annotate("يؤخذ والميثوتريكسات مع حمض الفوليك", "ar")
    assert _marked(out) == ["والميثوتريكسات", "حمض الفوليك"]
    assert 'data-tip="ميثوتريكسات: دواء من مجموعة DMARD' in out


def test_longest_name_wins():
    assert _marked(annotate("Rheumatoid arthritis and morning stiffness")) == ["Rheumatoid arthritis", "morning stiffness"]


def test_links_code_and_urls_are_left_alone():
    text = "See [CRP guide](https://example.org/crp) or `CRP` at https://example.org/esr-crp"
    assert annotate(text) == text


def test_model_html_is_neutralised_and_meaning_is_escaped():
    out = annotate('<img src=x onerror="alert(1)"> CRP < 5')
    assert "<img" not in out and "&lt;img" in out and "CRP</b></span> &lt; 5" in out
    assert '"' not in out.split('data-tip="')[1].split('">')[0]


def test_every_entry_is_complete():
    for entry in load_glossary():
        assert entry["term_en"] and entry["term_ar"] and entry["definition_en"] and entry["definition_ar"], entry


# ---------------- meanings written by the answer model ----------------
from medassist.glossary_markup import TERMS_MARKER, split_terms  # noqa: E402

BLOCK = TERMS_MARKER + ' [{"term": "Sjögren syndrome", "meaning": "An immune condition that dries the eyes and mouth."}]'


def test_split_terms_cuts_the_block_off_and_keeps_meanings():
    answer, terms = split_terms("Dry eyes can come with Sjögren syndrome.\n\n" + BLOCK)
    assert answer == "Dry eyes can come with Sjögren syndrome."
    assert terms == [{"term": "Sjögren syndrome", "meaning": "An immune condition that dries the eyes and mouth."}]


def test_split_terms_survives_a_missing_or_broken_block():
    assert split_terms("Plain answer.") == ("Plain answer.", [])
    assert split_terms("Answer.\n" + TERMS_MARKER + " [not json") == ("Answer.", [])
    assert split_terms("Answer.\n" + TERMS_MARKER) == ("Answer.", [])


def test_split_terms_drops_terms_not_in_the_answer_and_bad_items():
    raw = ("Rest helps.\n" + TERMS_MARKER + ' [{"term": "lupus", "meaning": "An immune disease of many organs."},'
           ' "junk", {"term": "Rest", "meaning": "short"}, {"term": "rest", "meaning": "Taking a break from activity."}]')
    assert split_terms(raw)[1] == [{"term": "rest", "meaning": "Taking a break from activity."}]


def test_model_terms_are_marked_and_the_glossary_wins():
    terms = [{"term": "Sjögren syndrome", "meaning": "Dries the eyes and mouth."},
             {"term": "methotrexate", "meaning": "MODEL MEANING"}]
    out = annotate("Sjögren syndrome; methotrexate weekly.", "en", terms)
    assert _marked(out) == ["Sjögren syndrome", "methotrexate"]
    assert 'data-tip="Sjögren syndrome: Dries the eyes and mouth."' in out
    assert "MODEL MEANING" not in out and 'data-tip="Methotrexate: A DMARD' in out


def test_arabic_model_meaning_is_shown_as_written():
    terms = [{"term": "متلازمة شوغرن", "meaning": "مرض مناعي يسبب جفاف العين والفم."}]
    out = annotate("قد يكون السبب متلازمة شوغرن.", "ar", terms)
    assert _marked(out) == ["متلازمة شوغرن"] and "جفاف العين والفم" in out
