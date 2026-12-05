"""Egyptian medicine brand names → generic names (data/egypt_brands.json)."""
import json

import pytest

from medassist import brands


@pytest.mark.parametrize("text,generic", [
    ("I take Cataflam for the pain", "diclofenac potassium"),
    ("باخد كتافلام للوجع", "diclofenac potassium"),
    ("is brufen safe with methotrexate?", "ibuprofen"),
    ("الدكتور كتبلي بلاكونيل", "hydroxychloroquine"),
    ("started TAGRISSO last month", "osimertinib"),
    ("جرعة كيترودا كل 3 أسابيع", "pembrolizumab"),
])
def test_brand_is_mapped_to_its_generic(text, generic):
    assert generic in brands.generic_names(text)


def test_the_longest_name_wins():
    assert brands.generic_names("Depo-Medrol injection") == ["methylprednisolone acetate (injection)"]
    assert brands.generic_names("depo medrol") == ["methylprednisolone acetate (injection)"]
    assert brands.generic_names("Panadol Extra") == ["paracetamol + caffeine"]
    assert brands.generic_names("Panadol") == ["paracetamol (acetaminophen)"]


def test_no_match_inside_other_words_or_plain_text():
    assert brands.find_brands("I feel medrolling") == []
    assert brands.find_brands("my knee hurts") == []
    assert brands.hint_block("my knee hurts") == ""


def test_hint_says_usually_and_pharmacist_while_unverified():
    hint = brands.hint_block("I take Arava")
    assert "leflunomide" in hint and "usually" in hint and "pharmacist" in hint
    assert "not yet checked by a pharmacist" in hint


def test_profile_medicines_are_annotated():
    assert brands.annotate(["Humira 40 mg", "vitamin D"]) == ["Humira 40 mg (usually adalimumab)", "vitamin D"]


def test_brand_file_is_well_formed():
    data = json.loads(brands.BRANDS_FILE.read_text(encoding="utf-8"))
    names = [e["brand"].lower() for e in data["brands"]]
    assert len(names) == len(set(names))
    for e in data["brands"]:
        assert e["generic"] and e["class"] and isinstance(e.get("ar", []), list)
        assert e["verified"] is False  # nothing is verified until a pharmacist checks it
