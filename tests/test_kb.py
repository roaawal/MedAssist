"""Knowledge-base ingestion: registry, versioning, review gate, link-only, sub-pages, DailyMed, topics, rerank.

No network: a fake fetcher serves canned pages; an in-memory vector store with fake embeddings stands in
for Chroma / Azure AI Search.
"""
import itertools

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore
from sqlalchemy import select

from medassist.db.models import KnowledgeDocument, KnowledgeSource, ReusePolicy, ReviewStatus
from medassist.db.session import init_db, session_scope
from medassist.kb import dailymed
from medassist.kb.extract import find_links, split_sections
from medassist.kb.fetch import FetchResult
from medassist.kb.pipeline import approve, is_due, refresh_source
from medassist.kb.registry import REGISTRY_DIR, SourceSpec, load_registry, sync_registry
from medassist.kb.topics import classify
from medassist.rag.retriever import Source, rerank

_codes = itertools.count(1)

PARA = (
    "Rheumatoid arthritis is a long-term autoimmune condition that mainly affects the small joints of the hands "
    "and feet. People often notice pain, swelling and stiffness that is worse in the morning and lasts more than "
    "thirty minutes. The condition usually affects both sides of the body at the same time. "
)


def page(sections: dict[str, str], links: list[str] = ()) -> bytes:
    body = "".join(f"<h2>{h}</h2><p>{t}</p><p>{t}</p>" for h, t in sections.items())
    nav = "".join(f'<a href="{u}">link</a>' for u in links)
    return (f"<html lang='en'><head><title>Rheumatoid arthritis</title></head><body><nav>{nav}</nav>"
            f"<article><h1>Rheumatoid arthritis</h1>{body}</article></body></html>").encode()


class FakeFetcher:
    """Serves canned responses; honours ETag so unchanged pages return 304."""

    def __init__(self):
        self.pages: dict[str, tuple[bytes, str]] = {}
        self.calls: list[str] = []

    def set(self, url: str, content: bytes, etag: str, ctype: str = "text/html"):
        self.pages[url] = (content, etag, ctype)

    def get(self, url, etag=None, last_modified=None):
        self.calls.append(url)
        if url not in self.pages:
            return FetchResult(url, url, 404, error="HTTP 404")
        content, tag, ctype = self.pages[url]
        if etag and etag == tag:
            return FetchResult(url, url, 304, not_modified=True, etag=tag)
        return FetchResult(url, url, 200, content=content, content_type=ctype, etag=tag)


@pytest.fixture
def vs():
    return InMemoryVectorStore(DeterministicFakeEmbedding(size=32))


@pytest.fixture(autouse=True)
def _db():
    init_db()


def make_source(policy: ReusePolicy, url: str, **kw) -> SourceSpec:
    spec = SourceSpec(
        code=f"T{next(_codes):03d}", specialty="rheumatoid_arthritis", tier="patient", title="RA test page",
        publisher="NIAMS (NIH)", url=url, doc_type=kw.pop("doc_type", "overview"), audience="patient",
        license_note="test", reuse_policy=policy, **kw,
    )
    with session_scope() as db:
        sync_registry(db, [spec])
    return spec


def run(spec, fetcher, vs, auto=True):
    with session_scope() as db:
        src = db.scalar(select(KnowledgeSource).where(KnowledgeSource.source_code == spec.code))
        return refresh_source(db, spec, src, fetcher, vectorstore_for=lambda kb: vs, auto_approve=auto)


def docs_for(spec):
    with session_scope() as db:
        src = db.scalar(select(KnowledgeSource).where(KnowledgeSource.source_code == spec.code))
        return sorted(
            [(d.id, d.version, d.is_current, d.review_status, len(d.indexed_chunk_ids), d.raw_uri) for d in src.documents],
            key=lambda x: x[1],
        )


# ---------------- registry ----------------
def test_registry_from_spreadsheet():
    specs = {s.code: s for s in load_registry(REGISTRY_DIR / "ra_sources.csv")}
    assert len(specs) == 31
    assert specs["S002"].reuse_policy == ReusePolicy.ingest          # NIAMS: US government
    assert specs["S005"].reuse_policy == ReusePolicy.ingest_after_review  # NHS: verify terms
    assert specs["S010"].reuse_policy == ReusePolicy.ingest_after_review  # Mayo Clinic: copyright, PDF added by owner
    assert specs["S005"].max_pages > 1 and specs["S005"].follow_pattern
    assert dailymed.is_dailymed_search(specs["S021"].url)
    assert dailymed.drug_from_search_url(specs["S021"].url) == "methotrexate"
    assert specs["S021"].refresh_days == 7 and specs["S002"].refresh_days == 30


# ---------------- versioning (public-domain source) ----------------
def test_ingest_new_unchanged_updated(vs):
    url = "https://www.niams.nih.gov/health-topics/rheumatoid-arthritis"
    spec = make_source(ReusePolicy.ingest, url)
    f = FakeFetcher()

    f.set(url, page({"Symptoms": PARA, "Treatment": PARA.replace("long-term", "chronic")}), etag="v1")
    assert [o.action for o in run(spec, f, vs)] == ["new"]
    (_, v, cur, status, chunks, raw), = docs_for(spec)
    assert (v, cur, status) == (1, True, ReviewStatus.approved) and chunks > 0 and raw
    first_chunk_count = len(vs.store)
    topics = {d["metadata"]["topic"] for d in vs.store.values()}
    assert "symptoms" in topics
    meta = next(iter(vs.store.values()))["metadata"]
    assert meta["source_code"] == spec.code and meta["url"] == url and meta["specialty"] == "rheumatoid_arthritis"

    # Same ETag → 304 → nothing new.
    assert [o.action for o in run(spec, f, vs)] == ["unchanged"]
    # New ETag but identical text → hash match → still unchanged.
    f.set(url, page({"Symptoms": PARA, "Treatment": PARA.replace("long-term", "chronic")}), etag="v1b")
    assert [o.action for o in run(spec, f, vs)] == ["unchanged"]

    # Real change → v2 live, v1 kept for audit but un-indexed.
    f.set(url, page({"Symptoms": PARA + " New guidance was added this year.", "Treatment": PARA}), etag="v2")
    assert [o.action for o in run(spec, f, vs)] == ["updated"]
    v1, v2 = docs_for(spec)
    assert (v1[1], v1[2], v1[4]) == (1, False, 0)
    assert (v2[1], v2[2], v2[4]) == (2, True, v2[4]) and v2[4] > 0
    assert len(vs.store) == v2[4]
    assert first_chunk_count > 0


def test_too_short_page_is_not_indexed(vs):
    url = "https://example.gov/empty"
    spec = make_source(ReusePolicy.ingest, url)
    f = FakeFetcher()
    f.set(url, b"<html><body><p>Please enable cookies.</p></body></html>", etag="x")
    assert run(spec, f, vs)[0].action == "error"
    assert docs_for(spec) == [] and len(vs.store) == 0


def test_no_index_run_then_index_run(vs):
    url = "https://medlineplus.gov/rheumatoidarthritis.html"
    spec = make_source(ReusePolicy.ingest, url)
    f = FakeFetcher()
    f.set(url, page({"Symptoms": PARA}), etag="a")
    with session_scope() as db:  # first run without a vector store (scripts/kb_refresh.py --no-index)
        src = db.scalar(select(KnowledgeSource).where(KnowledgeSource.source_code == spec.code))
        assert refresh_source(db, spec, src, f, vectorstore_for=None)[0].action == "new"
    assert len(vs.store) == 0
    assert run(spec, f, vs)[0].action == "indexed"  # 304, but approved & not yet indexed → indexed now
    assert len(vs.store) > 0
    assert run(spec, f, vs)[0].action == "unchanged"


# ---------------- review gate ----------------
def test_review_required_source(vs):
    url = "https://www.nhs.uk/conditions/rheumatoid-arthritis/"
    spec = make_source(ReusePolicy.ingest_after_review, url)
    f = FakeFetcher()
    f.set(url, page({"Overview": PARA}), etag="a")

    assert run(spec, f, vs)[0].action == "pending_review"
    assert len(vs.store) == 0  # nothing live before review

    with session_scope() as db:
        d1 = db.scalar(select(KnowledgeDocument).join(KnowledgeSource).where(KnowledgeSource.source_code == spec.code))
        assert approve(db, d1, "Dr. Test", vs) > 0
    live_after_v1 = len(vs.store)

    # Page changes: v2 waits for review while v1 stays live.
    f.set(url, page({"Overview": PARA + " Updated wording about diagnosis."}), etag="b")
    assert run(spec, f, vs)[0].action == "pending_review"
    assert len(vs.store) == live_after_v1
    v1, v2 = docs_for(spec)
    assert v1[4] > 0 and v2[3] == ReviewStatus.pending and v2[4] == 0

    with session_scope() as db:
        approve(db, db.get(KnowledgeDocument, v2[0]), "Dr. Test", vs)
    v1, v2 = docs_for(spec)
    assert v1[4] == 0 and v2[4] > 0 and len(vs.store) == v2[4]


def test_auto_approve_can_be_disabled(vs):
    url = "https://medlineplus.gov/x.html"
    spec = make_source(ReusePolicy.ingest, url)
    f = FakeFetcher()
    f.set(url, page({"Overview": PARA}), etag="a")
    assert run(spec, f, vs, auto=False)[0].action == "pending_review"
    assert len(vs.store) == 0


# ---------------- link-only (copyright) ----------------
def test_link_only_never_stores_text(vs):
    url = "https://www.mayoclinic.org/ra"
    spec = make_source(ReusePolicy.link_only, url)
    f = FakeFetcher()
    f.set(url, page({"Symptoms": PARA}), etag="a")
    out = run(spec, f, vs)
    assert out[0].action == "link_checked" and out[0].detail == "ok"
    assert docs_for(spec) == [] and len(vs.store) == 0


# ---------------- sub-pages ----------------
def test_follow_subpages_and_recheck_when_hub_unchanged(vs):
    hub = "https://www.nhs.uk/conditions/rheumatoid-arthritis/"
    subs = [hub + "symptoms/", hub + "treatment/"]
    spec = make_source(ReusePolicy.ingest, hub, follow_pattern=r"rheumatoid-arthritis/[a-z-]+/?$", max_pages=3)
    f = FakeFetcher()
    f.set(hub, page({"Overview": PARA}, links=subs + ["https://www.nhs.uk/other/"]), etag="h1")
    f.set(subs[0], page({"Symptoms": PARA}), etag="s1")
    f.set(subs[1], page({"Treatment": PARA.replace("hands", "wrists")}), etag="t1")

    assert sorted(o.action for o in run(spec, f, vs)) == ["new", "new", "new"]
    assert "https://www.nhs.uk/other/" not in f.calls

    # Hub unchanged (304) but a sub-page changed → still picked up.
    f.set(subs[1], page({"Treatment": PARA + " Biologic medicines may be offered."}), etag="t2")
    actions = {o.url: o.action for o in run(spec, f, vs)}
    assert actions[hub] == "unchanged" and actions[subs[0]] == "unchanged" and actions[subs[1]] == "updated"


def test_lab_index_page_itself_not_indexed(vs):
    idx = "https://medlineplus.gov/lab-tests/"
    target = "https://medlineplus.gov/lab-tests/cyclic-citrullinated-peptide-antibody-test/"
    spec = make_source(ReusePolicy.ingest, idx, doc_type="lab_test_index", follow_pattern="ccp|citrullinated", max_pages=2)
    f = FakeFetcher()
    f.set(idx, page({"Lab tests": PARA}, links=[target, "https://medlineplus.gov/lab-tests/cbc/"]), etag="i")
    f.set(target, page({"What is an anti-CCP test?": PARA}), etag="c")
    out = run(spec, f, vs)
    assert [(o.url, o.action) for o in out] == [(target, "new")]
    assert {d["metadata"]["topic"] for d in vs.store.values()} == {"lab_tests"}


# ---------------- DailyMed ----------------
SPL = b"""<?xml version="1.0"?>
<document xmlns="urn:hl7-org:v3">
 <title>METHOTREXATE tablets</title><effectiveTime value="20260301"/><versionNumber value="12"/>
 <component><structuredBody>
  <component><section><code code="34066-1"/><title>BOXED WARNING</title><text>Serious toxic reactions, including death.</text></section></component>
  <component><section><code code="34067-9"/><title>1 INDICATIONS AND USAGE</title><text>Rheumatoid arthritis in adults.</text></section></component>
  <component><section><code code="34090-1"/><title>12 CLINICAL PHARMACOLOGY</title><text>Mechanism details.</text></section></component>
  <component><section><code code="34084-4"/><title>6 ADVERSE REACTIONS</title><text>Nausea, mouth sores, liver enzyme elevation.</text></section></component>
 </structuredBody></component>
</document>"""


def test_dailymed_brand_preference_and_label_switch(vs):
    import json

    search = "https://dailymed.nlm.nih.gov/dailymed/search.cfm?labeltype=all&query=adalimumab"
    spec = make_source(ReusePolicy.ingest, search, doc_type="drug_label")
    spec.title = "Adalimumab (Humira) official label"
    assert dailymed.preferred_terms(spec.title) == ["HUMIRA"]
    assert dailymed.preferred_terms("Prednisone official label") == ["TABLET"]

    listing = {"data": [
        {"setid": "bio", "title": "HADLIMA (adalimumab-bwwd) injection", "published_date": "Nov 01, 2026"},
        {"setid": "brand", "title": "HUMIRA (adalimumab) kit", "published_date": "Jan 05, 2026"},
    ]}
    spl = SPL.replace(b"METHOTREXATE tablets", b"These highlights do not include all the information needed to use HUMIRA safely")
    spl = spl.replace(b"Rheumatoid arthritis in adults.", PARA.encode())  # above the minimum-length guard
    f = FakeFetcher()
    f.set(f"{dailymed.API}/spls.json?drug_name=adalimumab&pagesize=100", json.dumps(listing).encode(), "l1", "application/json")
    f.set(f"{dailymed.API}/spls/brand.xml", spl, "x1", "application/xml")
    f.set(f"{dailymed.API}/spls/bio.xml", spl.replace(b"HUMIRA", b"HADLIMA"), "x2", "application/xml")

    out = run(spec, f, vs)
    assert out[0].action == "new" and out[0].url.endswith("setid=brand")  # brand wins over newer biosimilar
    with session_scope() as db:
        d = db.get(KnowledgeDocument, out[0].document_id)
        assert d.title == "Humira – Prescribing Information (DailyMed)"

    # Registry is later pinned to another set ID → old label retired and un-indexed.
    spec.pinned_setid = "bio"
    out = run(spec, f, vs)
    assert [o.action for o in out] == ["new", "retired"]
    current = [x for x in docs_for(spec) if x[2]]
    assert len(current) == 1 and all(m["metadata"]["url"].endswith("setid=bio") for m in vs.store.values())


def test_dailymed_label_sections():
    md = dailymed.label_to_markdown(SPL)
    heads = [h for h, _ in split_sections(md)]
    assert heads == ["Boxed Warning", "1 Indications And Usage", "6 Adverse Reactions"]  # pharmacology dropped
    assert classify("Boxed Warning", "", "drug_label") == "medication_safety"
    assert classify("1 Indications And Usage", "", "drug_label") == "medications"


# ---------------- small units ----------------
def test_find_links_and_topics():
    html = '<a href="/conditions/rheumatoid-arthritis/symptoms/">s</a><a href="#top">t</a><a href="/news/">n</a>'
    assert find_links(html, "https://www.nhs.uk/conditions/rheumatoid-arthritis/", r"rheumatoid-arthritis/[a-z]+/$") == [
        "https://www.nhs.uk/conditions/rheumatoid-arthritis/symptoms/"
    ]
    assert classify("Causes of rheumatoid arthritis") == "causes_risk"
    assert classify("When to get medical help") == "emergency_red_flags"
    assert classify("", "", "lab_test") == "lab_tests"


def test_is_due():
    with session_scope() as db:
        src = KnowledgeSource(source_code="DUE", specialty="x", tier="t", title="t", publisher="p", url="u",
                              doc_type="overview", audience="patient", reuse_policy=ReusePolicy.ingest, refresh_days=7)
        assert is_due(src)
        from datetime import datetime, timedelta, timezone

        src.last_checked_at = datetime.now(timezone.utc) - timedelta(days=3)
        assert not is_due(src)
        src.last_checked_at = datetime.now(timezone.utc) - timedelta(days=8)
        assert is_due(src)


def test_rerank_prefers_guidelines_and_caps_per_url():
    s = lambda url, dt, txt: Source(title=url, snippet=txt, url=url, doc_type=dt)  # noqa: E731
    scored = [
        (s("a", "overview", "a1"), 0.80), (s("a", "overview", "a2"), 0.79), (s("a", "overview", "a3"), 0.78),
        (s("g", "guideline", "g1"), 0.76),
    ]
    out = rerank(scored, k=3)
    assert [x.snippet for x in out] == ["g1", "a1", "a2"]


# ---------------- cross-source duplicates ----------------
def _src(url, txt, dt="overview", pub=""):
    return Source(title=url, snippet=txt, url=url, doc_type=dt, publisher=pub or url.upper())


def test_same_fact_from_two_sites_is_folded_and_slot_refilled():
    from medassist.rag.retriever import lexical_similar

    rf = "A positive rheumatoid factor test supports the diagnosis but healthy people can also test positive."
    scored = [
        (_src("nhs", rf, pub="NHS"), 0.90),
        (_src("medline", rf.replace("A positive", "Positive"), pub="MedlinePlus"), 0.89),
        (_src("acr", "Methotrexate is the first-line disease-modifying drug for most adults with RA.", "guideline", "ACR"), 0.70),
    ]
    out = rerank(scored, k=2, similar=lexical_similar([s for s, _ in scored]))
    assert [s.url for s in out] == ["nhs", "acr"]             # the freed slot went to new information
    assert out[0].also_cited == [{"title": "medline", "publisher": "MedlinePlus", "url": "medline", "year": "",
                                  "source_code": ""}]
    assert out[1].also_cited == []


def test_more_authoritative_source_keeps_the_slot():
    from medassist.rag.retriever import lexical_similar

    txt = "Take folic acid on a different day from methotrexate to reduce side effects such as mouth ulcers."
    scored = [(_src("leaflet", txt, "overview"), 0.80), (_src("guide", txt, "guideline"), 0.78)]
    out = rerank(scored, k=5, similar=lexical_similar([s for s, _ in scored]))
    assert [s.url for s in out] == ["guide"] and out[0].also_cited[0]["url"] == "leaflet"


def test_sections_of_one_page_are_never_folded_together():
    txt = "Joint stiffness in the morning lasting more than an hour is typical of rheumatoid arthritis."
    scored = [(_src("a", txt), 0.8), (_src("a", txt + " It improves with movement."), 0.7)]
    out = rerank(scored, k=5, similar=lambda i, j: True)
    assert len(out) == 2 and all(not s.also_cited for s in out)


def test_different_facts_are_kept_apart():
    from medassist.rag.retriever import lexical_similar

    scored = [
        (_src("a", "Methotrexate can cause nausea, mouth ulcers and raised liver enzymes."), 0.8),
        (_src("b", "Hydroxychloroquine needs yearly eye checks for retinal toxicity after five years."), 0.7),
    ]
    out = rerank(scored, k=5, similar=lexical_similar([s for s, _ in scored]))
    assert len(out) == 2


def test_semantic_check_uses_embeddings_with_cache_and_falls_back(monkeypatch):
    from medassist import llm
    from medassist.rag import retriever as r

    class Emb:
        calls = 0

        def embed_documents(self, texts):
            Emb.calls += 1
            return [[1.0, 0.0] if "RF" in t else [0.0, 1.0] for t in texts]

    r._EMBED_CACHE.clear()
    monkeypatch.setattr(llm, "get_embeddings", lambda: Emb())
    srcs = [_src("a", "RF test explained"), _src("b", "RF result meaning"), _src("c", "Exercise helps")]
    sim = r.semantic_similar(srcs, threshold=0.9)
    assert sim(0, 1) and not sim(0, 2)
    r.semantic_similar(srcs, threshold=0.9)
    assert Emb.calls == 1  # second query re-uses cached chunk vectors

    def boom():
        raise RuntimeError("no embeddings")
    r._EMBED_CACHE.clear()
    monkeypatch.setattr(llm, "get_embeddings", boom)
    sim = r.semantic_similar([_src("a", "same words here"), _src("b", "same words here")], threshold=0.9)
    assert sim(0, 1)  # word-overlap fallback


def test_context_and_sources_show_corroboration():
    from medassist.rag.retriever import format_context

    s = _src("nhs", "RF text", pub="NHS")
    s.also_cited = [{"title": "RF test", "publisher": "MedlinePlus", "url": "u", "year": "", "source_code": "S016"}]
    assert "also stated by: MedlinePlus" in format_context([s])
    assert Source(**s.to_dict()).also_cited == s.also_cited  # survives the graph state round-trip


# ---------------- manually downloaded files ----------------
def test_local_file_source_is_versioned_reviewed_and_cited_by_url(vs, tmp_path):
    doi = "https://doi.org/10.1002/acr.TEST"
    f = tmp_path / "guideline.md"
    f.write_text("# Recommendations\n\n" + PARA * 3 + "\n\n# Methotrexate\n\n" + PARA * 3, encoding="utf-8")
    spec = make_source(ReusePolicy.ingest_after_review, doi, doc_type="guideline", local_file=str(f))

    class NoNetwork:
        def get(self, *a, **k):
            raise AssertionError("a local-file source must not be downloaded")

    out = run(spec, NoNetwork(), vs)
    assert [o.action for o in out] == ["pending_review"] and out[0].url == doi
    with session_scope() as db:
        doc = db.scalar(select(KnowledgeDocument).where(KnowledgeDocument.url == doi))
        assert doc.source.url_status == "local file"
        approve(db, doc, "admin", vs)
        assert len(doc.indexed_chunk_ids) >= 2
    hits = vs.similarity_search("methotrexate", k=10)
    assert hits and all(h.metadata["url"] == doi for h in hits)          # citation points at the real article
    assert run(spec, NoNetwork(), vs)[0].action == "unchanged"           # same bytes → not re-extracted

    f.write_text("# Recommendations\n\n" + PARA * 4, encoding="utf-8")  # team drops in an updated file
    assert run(spec, NoNetwork(), vs)[0].action == "pending_review"


def test_missing_local_file_is_a_clear_error(vs):
    spec = make_source(ReusePolicy.ingest_after_review, "https://doi.org/x", local_file="does_not_exist.pdf")
    out = run(spec, FakeFetcher(), vs)
    assert out[0].action == "error" and "data/sources/files" in out[0].detail


def test_registry_hand_downloaded_pdfs():
    specs = {s.code: s for s in load_registry(REGISTRY_DIR / "ra_sources.csv")}
    for code in ("S007", "S008", "S009", "S010", "S013", "S014", "S015"):
        assert specs[code].enabled and specs[code].local_file.endswith(".pdf")
        assert specs[code].reuse_policy == ReusePolicy.ingest_after_review  # never auto-approved


# ---------------- chunking: label structure, conditions, tables, small sections, pages ----------------
LONG = "Take it as directed by the prescriber and keep regular blood tests while on treatment. " * 20
SPL_DOSES = f"""<?xml version="1.0"?>
<document xmlns="urn:hl7-org:v3">
 <title>These highlights do not include all the information needed to use XELJANZ safely</title>
 <effectiveTime value="20260301"/><versionNumber value="3"/>
 <component><structuredBody>
  <component><section><title>2 DOSAGE AND ADMINISTRATION</title>
   <component><section><title>2.1 Important Administration Instructions</title>
    <text><paragraph>{LONG}</paragraph><list><item>Swallow whole.</item><item>With or without food.</item></list></text>
   </section></component>
   <component><section><title>2.3 Recommended Dosage in Adults with Rheumatoid Arthritis</title>
    <text><paragraph>RA dose: 5 mg twice daily. {LONG}</paragraph></text></section></component>
   <component><section><title>2.5 Recommended Dosage in Adults with Ulcerative Colitis</title>
    <text><paragraph>UC induction: 10 mg twice daily. {LONG}</paragraph></text>
    <component><section><title>Renal Impairment</title><text>
     <table><caption>Table 3: Dosage in Ulcerative Colitis</caption><tbody>
      <tr><td>Patients</td><td>Tablets</td></tr>
      <tr><td>Moderate RI</td><td rowspan="2">5 mg twice daily</td></tr>
      <tr><td>Severe RI</td></tr>
     </tbody></table></text></section></component>
   </section></component>
  </section></component>
 </structuredBody></component>
</document>""".encode()


def test_conditions_in_headings():
    from medassist.kb.conditions import conditions_in

    assert conditions_in("2 Dosage", "2.5 Recommended Dosage in Adults with Ulcerative Colitis") == ["ulcerative colitis"]
    assert conditions_in("2.4 Recommended Dosage in Pediatric Patients with Polyarticular Course Juvenile "
                         "Idiopathic Arthritis") == ["children", "polyarticular juvenile idiopathic arthritis"]
    assert conditions_in("1.2 Psoriatic Arthritis") == ["psoriatic arthritis"]  # not plaque psoriasis
    assert conditions_in("2.2 Important Administration Instructions") == []


def test_label_keeps_subsections_lists_and_tables():
    md = dailymed.label_to_markdown(SPL_DOSES)
    assert "### 2.5 Recommended Dosage in Adults with Ulcerative Colitis" in md
    assert "#### Renal Impairment" in md
    assert "- Swallow whole.\n- With or without food." in md
    assert ("Table 3: Dosage in Ulcerative Colitis\n\n| Patients | Tablets |\n| --- | --- |\n"
            "| Moderate RI | 5 mg twice daily |\n| Severe RI | 5 mg twice daily |") in md  # row span filled down


def test_label_chunks_name_their_condition():
    from medassist.kb.chunking import chunk_markdown

    pieces = chunk_markdown(dailymed.label_to_markdown(SPL_DOSES), "drug_label")

    def find(text):
        return next(p for p in pieces if text in p.text)

    assert find("Swallow whole").conditions == []  # 2.1 is about every use
    assert find("RA dose").conditions == ["rheumatoid arthritis"]
    renal = find("Moderate RI")
    assert renal.conditions == ["ulcerative colitis"]  # inherited from 2.5
    assert renal.heading == ("2 Dosage And Administration › 2.5 Recommended Dosage in Adults with Ulcerative "
                             "Colitis › Renal Impairment")
    assert chunk_markdown(dailymed.label_to_markdown(SPL_DOSES), "overview")[0].conditions == []  # labels only


def test_big_table_is_split_by_rows_with_its_header():
    from medassist.kb.chunking import chunk_markdown

    rows = "\n".join(f"| Row {i} with a long description of the patient group | {i} mg once daily |" for i in range(60))
    md = f"## Dosing\n\nTable 1: Doses\n\n| Group | Dose |\n| --- | --- |\n{rows}"
    pieces = chunk_markdown(md, size=600)
    assert len(pieces) > 2
    assert all(p.text.startswith("Table 1: Doses\n\n| Group | Dose |\n| --- | --- |\n| Row") for p in pieces)
    assert all(len(p.text) <= 600 for p in pieces)
    assert sum(p.text.count("| Row ") for p in pieces) == 60  # every row once


def test_small_sections_merge_and_references_are_left_out():
    from medassist.kb.chunking import chunk_markdown

    md = ("# Complete Blood Count\n\n## What is a CBC?\n\nIt counts red cells, white cells and platelets.\n\n"
          "## What is it used for?\n\nTo check general health.\n\n## References\n\n1. Smith J. Blood. 2020.\n\n"
          f"## What do the results mean?\n\n{PARA * 6}")
    pieces = chunk_markdown(md, "lab_test")
    assert pieces[0].text == ("It counts red cells, white cells and platelets.\n\n**What is it used for?**\n\n"
                              "To check general health.")
    assert pieces[0].heading == "What is a CBC?"  # web page: its own heading only
    assert pieces[0].section == "What is a CBC?; What is it used for?"
    assert not any("Smith J" in p.text for p in pieces)
    assert pieces[1].heading.endswith("What do the results mean?")


def test_pdf_pages_follow_chunks_and_comments_go():
    from medassist.kb.chunking import chunk_markdown

    md = "\n\n".join(f"<!-- page {n} -->\n{PARA * 3}" for n in (1, 2, 3)) + "\n\n<!-- PageBreak -->"
    pieces = chunk_markdown(md, size=900)
    assert [p.page for p in pieces][:1] == [1] and pieces[-1].page == 3
    assert all("<!--" not in p.text for p in pieces)


def test_manual_ingest_uses_the_same_chunker(tmp_path):
    from medassist.rag.ingest import chunk, load_kb_documents

    (tmp_path / "ra").mkdir()
    (tmp_path / "ra" / "notes.md").write_text(f"# Imaging\n\n## Ultrasound\n\n{PARA}\n\n## References\n\n1. X.",
                                              encoding="utf-8")
    docs = chunk(load_kb_documents("ra", tmp_path))
    assert len(docs) == 1 and docs[0].page_content.startswith("notes — Ultrasound\n\nRheumatoid")
    assert docs[0].metadata["section"] == "Ultrasound"


def test_web_page_heading_levels_are_not_trusted():
    """A site that puts "Complications" one level under "Risk factors" must not label it "Risk factors › …"."""
    from medassist.kb.chunking import chunk_markdown

    md = f"# Risk factors\n\n{PARA * 3}\n\n## Complications\n\n{PARA * 3}"
    assert [p.heading for p in chunk_markdown(md, "overview")] == ["Risk factors", "Complications"]
    assert chunk_markdown(md, "drug_label")[1].heading == "Risk factors › Complications"  # labels: levels are ours


def test_reindex_rebuilds_live_pages(vs):
    from medassist.kb.pipeline import reindex_source

    spec = make_source(ReusePolicy.ingest, "https://example.org/ra-reindex")
    f = FakeFetcher()
    f.set(spec.url, page({"Symptoms": PARA * 3}), "e1")
    run(spec, f, vs)
    with session_scope() as db:
        src = db.scalar(select(KnowledgeSource).where(KnowledgeSource.source_code == spec.code))
        out = reindex_source(src, vs)
        ids = src.documents[0].indexed_chunk_ids
    assert [o.action for o in out] == ["reindexed"] and ids and set(ids) <= set(vs.store)


def test_retrieve_asks_for_the_candidate_pool(monkeypatch):
    """A page just below the cut gets the slot the per-page limit frees, when more candidates are asked for."""
    from medassist.config import get_settings
    from medassist.rag import retriever

    asked = []

    class FakeStore:
        def similarity_search_with_relevance_scores(self, query, k=4, **kw):
            asked.append(k)
            from langchain_core.documents import Document
            docs = [Document(page_content=f"A{i}", metadata={"url": "a", "title": "A"}) for i in range(10)]
            docs.append(Document(page_content="B", metadata={"url": "b", "title": "B"}))
            return [(d, 1 - i / 100) for i, d in enumerate(docs)][:k]

    monkeypatch.setattr(retriever, "get_vectorstore", lambda kb: FakeStore())
    monkeypatch.setattr(get_settings(), "retrieval_candidates", 0)
    assert [s.url for s in retriever.retrieve("ra", "q", k=5)] == ["a", "a"] and asked == [10]
    monkeypatch.setattr(get_settings(), "retrieval_candidates", 30)
    assert [s.url for s in retriever.retrieve("ra", "q", k=5)] == ["a", "a", "b"] and asked[-1] == 30
