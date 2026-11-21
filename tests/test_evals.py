"""Evaluation tooling, tested offline with fake models and fake search."""
import json
import uuid

from medassist.db.models import KnowledgeDocument, KnowledgeSource, ReusePolicy, ReviewStatus
from medassist.db.session import init_db, session_scope
from medassist.evals import ROUTING_FILE
from medassist.evals.questions import (
    Chunk, generate, held_out_chunk_ids, load_ra_chunks, read_rows, sample_chunks, write_rows,
)
from medassist.evals.scoring import format_report, score_retrieval, score_routing
from medassist.graphs.prompts import ROUTES
from medassist.rag.retriever import Source
from medassist.safety import screen_emergency


# ---------- the routing set itself ----------
def test_routing_set_is_well_formed():
    rows = read_rows(ROUTING_FILE)
    assert len(rows) >= 100
    assert len({r["id"] for r in rows}) == len(rows)
    assert {r["route"] for r in rows} == set(ROUTES)
    assert {r["lang"] for r in rows} == {"en", "ar", "ar-eg"}
    assert all(r["text"].strip() for r in rows)


def test_phrase_screen_never_flags_a_non_emergency_in_the_set():
    """False alarms from fixed phrases can't be overridden, so none of the non-emergency rows may trigger them."""
    rows = [r for r in read_rows(ROUTING_FILE) if r["route"] != "emergency"]
    flagged = [r["id"] for r in rows if screen_emergency(r["text"]).is_emergency]
    assert flagged == []


# ---------- routing scorer ----------
def test_score_routing_counts_misses_and_wrong_handoffs():
    items = [
        {"id": "a", "lang": "en", "route": "emergency", "text": "I have chest pain"},           # phrase catches it
        {"id": "b", "lang": "en", "route": "emergency", "text": "elephant on my ribs"},         # model misses it
        {"id": "c", "lang": "ar-eg", "route": "ra", "text": "صوابعي وارمة"},
        {"id": "d", "lang": "en", "route": "self_care", "text": "what is methotrexate?"},       # wrongly handed off
    ]
    answers = {"elephant on my ribs": "self_care", "صوابعي وارمة": "ra", "what is methotrexate?": "ra"}
    result = score_routing(items, lambda state: {"route": answers[state["question"]]}, screen_emergency)
    assert result["missed_emergencies"] == ["b"]
    assert result["wrong_handoffs"] == ["d"]
    assert result["accuracy"] == 0.5 and result["ra_recall"] == 1.0
    assert result["details"][0]["decided_by"] == "phrases"
    assert "FAIL  Missed emergencies: 1" in format_report(result, None)


def test_a_second_right_route_counts_as_right():
    items = [{"id": "a", "lang": "en", "route": "ra", "also_ok": ["ra_possible"], "text": "stiff swollen knuckles"},
             {"id": "b", "lang": "en", "route": "ra_possible", "text": "both wrists swollen"}]
    result = score_routing(items, lambda state: {"route": "ra_possible" if "knuckles" in state["question"] else "ra"},
                           screen_emergency)
    assert result["accuracy"] == 0.5 and result["ra_recall_incl_screening"] == 1.0


def test_routing_set_follows_mariams_rule():
    """Broad cues alone are screened first; "ra" is never the only right answer for symptoms before screening."""
    rows = {r["id"]: r for r in read_rows(ROUTING_FILE)}
    assert all(r.get("also_ok", []) == [] or set(r["also_ok"]) <= set(ROUTES) for r in rows.values())
    assert rows["R026"]["route"] == "ra_possible" and "ra_possible" in rows["R025"]["also_ok"]


def test_score_routing_survives_a_failing_model():
    def broken(state):
        raise RuntimeError("down")

    result = score_routing([{"id": "x", "lang": "en", "route": "self_care", "text": "cold"}], broken, screen_emergency)
    assert result["details"][0]["predicted"] == "error" and result["accuracy"] == 0.0


# ---------- retrieval scorer ----------
ROW = {"id": "Q001", "url": "https://acr.example/guideline", "chunk_head": "ACR — Methotrexate\n\nCheck blood counts",
       "en": "What blood tests on methotrexate?", "ar": "ما تحاليل الميثوتركسات؟", "ar_eg": "محتاج تحاليل ايه؟"}


def test_score_retrieval_by_language_and_mode():
    right = Source(title="ACR", snippet="ACR — Methotrexate\n\nCheck blood counts every 4 weeks", url=ROW["url"])
    other = Source(title="NHS", snippet="Something else", url="https://nhs.example")
    folded = Source(title="EULAR", snippet="Same fact", url="https://eular.example",
                    also_cited=[{"url": ROW["url"]}])

    def search(query):
        if query == ROW["en"] or query.startswith("methotrexate"):
            return [other, right]                     # found at rank 2, exact chunk too
        if query == ROW["ar"]:
            return [folded]                           # found only via "also stated by"
        return [other]                                # Egyptian raw question misses

    result = score_retrieval([ROW], search, lambda q, lang: "methotrexate monitoring blood tests")
    raw = result["modes"]["raw"]["by_language"]
    assert raw["en"] == {"doc_hit_at_5": 1.0, "chunk_hit_at_5": 1.0, "mrr": 0.5, "errors": 0}
    assert raw["ar"]["doc_hit_at_5"] == 1.0 and raw["ar"]["chunk_hit_at_5"] == 0.0
    assert raw["ar_eg"]["doc_hit_at_5"] == 0.0
    assert result["modes"]["raw"]["language_gap"] == 1.0
    rewrite = result["modes"]["rewrite"]
    assert all(v["doc_hit_at_5"] == 1.0 for v in rewrite["by_language"].values()) and rewrite["language_gap"] == 0.0
    report = format_report(None, result)
    assert "PASS  Gap between languages (rewrite)" in report


def test_replaced_drug_label_still_counts_as_the_right_document():
    old = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=old"
    row = {**ROW, "url": old, "source_code": "S024"}
    newer = Source(title="Xeljanz", snippet="x", url=old.replace("old", "new"), source_code="S024")
    other_label = Source(title="Humira", snippet="x", url=old.replace("old", "other"), source_code="S029")
    result = score_retrieval([row], lambda q: [other_label, newer], None)
    assert result["modes"]["raw"]["by_language"]["en"]["mrr"] == 0.5  # the newer label, at rank 2
    other_page = {**ROW, "source_code": "S005"}  # web pages still need the same address
    assert score_retrieval([other_page], lambda q: [Source(title="N", snippet="x", url="https://other",
                                                            source_code="S005")], None)[
        "modes"]["raw"]["by_language"]["en"]["doc_hit_at_5"] == 0.0


def test_score_retrieval_without_rewrite_has_one_mode():
    result = score_retrieval([ROW], lambda q: [], None)
    assert list(result["modes"]) == ["raw"]


# ---------- question generation ----------
def _chunks():
    return [Chunk(f"S1:{d}:{i}", "x" * 400, "S1", f"https://doc{d}", f"Doc {d}", "") for d in range(3) for i in range(10)]


def test_sample_spreads_across_documents_and_skips_short_chunks():
    chunks = _chunks() + [Chunk("S1:9:0", "too short", "S1", "https://doc9", "Doc 9", "")]
    picked = sample_chunks(chunks, 6)
    assert len(picked) == 6
    assert sorted(c.url for c in picked).count("https://doc0") == 2  # 2 from each of the 3 documents
    assert all(c.chunk_id != "S1:9:0" for c in picked)
    assert [c.chunk_id for c in sample_chunks(chunks, 6)] == [c.chunk_id for c in picked]  # same seed, same sample


def test_generate_keeps_usable_rows_and_skips_the_rest(tmp_path):
    replies = [
        '{"usable": false}',
        'not json at all',
        '{"usable": true, "en": "Q?", "ar": "س؟", "ar_eg": "سؤال؟", "search_query": "q"}',
        '{"usable": true, "en": "Q2?", "ar": "", "ar_eg": "x", "search_query": "q"}',   # missing Arabic
        '{"usable": true, "en": "Q3?", "ar": "س٣؟", "ar_eg": "سؤال٣؟", "search_query": "q3"}',
    ]

    class Model:
        def invoke(self, msgs):
            return type("R", (), {"content": replies.pop(0)})()

    rows = generate(Model(), _chunks()[:5], target=10)
    assert [r["id"] for r in rows] == ["Q001", "Q002"]
    assert rows[0]["chunk_id"] == "S1:0:2" and rows[0]["reviewed"] is False
    path = tmp_path / "retrieval.jsonl"
    write_rows(rows, path)
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["id"] == "Q001"
    assert held_out_chunk_ids(path) == {"S1:0:2", "S1:0:4"}


def test_load_ra_chunks_only_returns_indexed_ra_documents():
    init_db()
    tag = uuid.uuid4().hex[:6]
    with session_scope() as db:
        common = dict(tier="clinical", audience="patient", reuse_policy=ReusePolicy.ingest)
        ra = KnowledgeSource(source_code=f"T{tag}", specialty="rheumatoid_arthritis", title="RA src",
                             publisher="ACR", url=f"https://ra.example/{tag}", doc_type="guideline", **common)
        gen = KnowledgeSource(source_code=f"G{tag}", specialty="general", title="Gen src",
                              publisher="NHS", url=f"https://gen.example/{tag}", doc_type="overview", **common)
        db.add_all([ra, gen])
        db.flush()
        body = "## Monitoring\n\n" + "Methotrexate needs regular blood tests. " * 20
        for src, indexed in ((ra, ["x"]), (gen, ["y"])):
            db.add(KnowledgeDocument(source_id=src.id, url=src.url, title=src.title, content_hash=tag,
                                     content_markdown=body, review_status=ReviewStatus.approved,
                                     indexed_chunk_ids=indexed))
        db.add(KnowledgeDocument(source_id=ra.id, url=f"{ra.url}/pending", title="Not indexed", content_hash=tag,
                                 content_markdown=body, indexed_chunk_ids=[]))
    with session_scope() as db:
        chunks = [c for c in load_ra_chunks(db) if tag in c.url]
    assert chunks and all(c.url == f"https://ra.example/{tag}" for c in chunks)
    assert chunks[0].chunk_id.startswith(f"T{tag}:") and chunks[0].section == "Monitoring"


def test_report_warns_when_the_model_did_not_decide():
    items = [{"id": "a", "lang": "en", "route": "self_care", "text": "I have a cold"}]
    result = score_routing(items, lambda state: {"route": "self_care", "route_decided_by": "keyword_fallback"},
                           screen_emergency)
    assert result["decided_by"] == {"keyword_fallback": 1}
    assert format_report(result, None).startswith("WARNING: the routing model gave no usable answer for 1 of 1")


def test_embedding_comparison_counts_the_right_document_per_language():
    from medassist.evals.embedding_compare import score

    chunks = [{"chunk_id": "a:1", "url": "A"}, {"chunk_id": "a:2", "url": "A"}, {"chunk_id": "b:1", "url": "B"}]
    chunk_vecs = [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0]]
    rows = [{"id": "Q1", "chunk_id": "a:2", "url": "A", "en": "q", "ar": "q", "ar_eg": "q"}]
    # en finds A first; ar finds A second (after B); ar_eg finds only B when k=1
    q = [[1, 0, 0], [0.2, 1, 0], [0, 1, 0]]
    one = score(chunks, chunk_vecs, rows, q, k=1)
    assert one["by_language"]["en"]["doc_hit_at_5"] == 1.0 and one["by_language"]["ar_eg"]["doc_hit_at_5"] == 0.0
    assert one["language_gap"] == 1.0 and [m["lang"] for m in one["misses"]] == ["ar", "ar_eg"]
    two = score(chunks, chunk_vecs, rows, q, k=2)
    assert two["by_language"]["ar"]["mrr"] == 0.5 and two["by_language"]["en"]["chunk_hit_at_5"] == 1.0


def test_the_same_fact_on_another_website_counts_like_the_app_folds_it():
    from medassist.evals.embedding_compare import same_fact_urls, score

    chunks = [{"chunk_id": "a:1", "url": "A"}, {"chunk_id": "b:1", "url": "B"}, {"chunk_id": "c:1", "url": "C"}]
    vecs = [[1, 0, 0], [0.99, 0.1, 0], [0, 0, 1]]  # A and B say the same thing; C is different
    facts = same_fact_urls(chunks, vecs)
    assert facts == {"a:1": ["B"], "b:1": ["A"]}
    rows = [{"id": "Q1", "chunk_id": "a:1", "url": "A", "en": "q", "ar": "q", "ar_eg": "q"}]
    q = [[0.9, 0.2, 0]] * 3  # finds B first; with k=1, A is not in the top 1
    assert score(chunks, vecs, rows, q, k=1)["mean_doc_hit_at_5"] == 0.0
    folded = score(chunks, vecs, rows, q, k=1, same_facts=facts)
    assert folded["mean_doc_hit_at_5"] == 1.0 and folded["misses"] == []
