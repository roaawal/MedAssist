"""Azure integrations, tested offline with fake SDK clients (no Azure account needed)."""
import io
import logging
from types import SimpleNamespace

import pytest
from azure.core.exceptions import ResourceNotFoundError
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from medassist import observability
from medassist.config import get_settings
from medassist.documents import docintel, processing, storage
from medassist.rag.azure_search import SEMANTIC_CONFIG, AzureAISearchStore, build_index, to_key


@pytest.fixture
def settings(monkeypatch):
    s = get_settings()

    def clear():
        for fn in (docintel._client, storage._service_client):
            if hasattr(fn, "cache_clear"):  # may have been replaced by a fake in the test
                fn.cache_clear()

    def set_(**kw):
        for k, v in kw.items():
            monkeypatch.setattr(s, k, v)
        clear()

    yield set_
    clear()


# ---------------- AI Search ----------------
def test_index_definition_is_valid_sdk_object():
    idx = build_index("medassist-ra-kb", 3072, semantic=True)
    names = {f.name for f in idx.fields}
    assert {"id", "content", "content_vector", "topic", "specialty", "source_code", "language", "url"} <= names
    vec = next(f for f in idx.fields if f.name == "content_vector")
    assert vec.vector_search_dimensions == 3072
    assert next(f for f in idx.fields if f.name == "topic").filterable
    assert idx.semantic_search.configurations[0].name == SEMANTIC_CONFIG
    assert build_index("x", 8, semantic=False).semantic_search is None


class FakeIndexClient:
    def __init__(self):
        self.created = None

    def get_index(self, name):
        if self.created is None:
            raise ResourceNotFoundError("no index")
        return self.created

    def create_index(self, index):
        self.created = index


class FakeSearchClient:
    def __init__(self):
        self.uploaded, self.deleted, self.search_kwargs = [], [], None

    def merge_or_upload_documents(self, docs):
        self.uploaded += docs
        return [SimpleNamespace(key=d["id"], succeeded=True) for d in docs]

    def delete_documents(self, docs):
        self.deleted += docs

    def search(self, **kw):
        self.search_kwargs = kw
        return [
            {"content": "Methotrexate is a DMARD.", "title": "Methotrexate", "topic": "medications",
             "url": "https://x", "doc_type": "drug_label", "version": 2, "@search.score": 0.03,
             "@search.reranker_score": 3.2},
        ]


def make_store(semantic=True):
    return AzureAISearchStore("https://s.search.windows.net", "medassist-ra-kb", DeterministicFakeEmbedding(size=16),
                              credential=None, semantic_ranker=semantic,
                              index_client=FakeIndexClient(), search_client=FakeSearchClient())


def test_add_creates_index_and_maps_metadata_to_fields():
    st = make_store()
    doc = Document(page_content="RA affects small joints.",
                   metadata={"topic": "symptoms", "source_code": "S002", "version": "3", "title": "RA",
                             "url": "https://niams", "unknown_key": {"nested": 1}, "publication_date": ""})
    st.add_documents([doc], ids=["S002:12:0"])
    assert st.index_client.created.fields[2].vector_search_dimensions == 16  # probed from embeddings
    up = st.search_client.uploaded[0]
    assert up["id"] == to_key("S002:12:0") == "S002_12_0"
    assert up["topic"] == "symptoms" and up["version"] == 3 and len(up["content_vector"]) == 16
    assert "unknown_key" not in up and "publication_date" not in up

    st.delete(ids=["S002:12:0"])
    assert st.search_client.deleted == [{"id": "S002_12_0"}]


def test_hybrid_semantic_search_and_score_normalisation():
    st = make_store(semantic=True)
    st.index_client.created = object()  # index exists
    [(doc, score)] = st.similarity_search_with_relevance_scores("methotrexate side effects", k=3,
                                                                 filter="topic eq 'medication_safety'")
    kw = st.search_client.search_kwargs
    assert kw["search_text"] == "methotrexate side effects"          # keyword half of hybrid
    assert kw["vector_queries"][0].fields == "content_vector"         # vector half of hybrid
    assert kw["query_type"] == "semantic" and kw["semantic_configuration_name"] == SEMANTIC_CONFIG
    assert kw["filter"] == "topic eq 'medication_safety'"
    assert score == pytest.approx(0.8)                                # reranker 3.2 / 4
    assert doc.metadata["topic"] == "medications" and doc.metadata["version"] == 2

    plain = make_store(semantic=False)
    plain.search_client.search = lambda **kw: [{"content": "x", "@search.score": 0.031}]
    assert plain.similarity_search_with_relevance_scores("q")[0][1] == pytest.approx(0.031)


@pytest.fixture
def events(monkeypatch):
    got = []
    monkeypatch.setattr(observability, "track", lambda e, **d: got.append((e, d)))
    return got


def test_semantic_request_uses_partial_mode_and_no_fallback_when_ranked(events):
    st = make_store(semantic=True)
    st.index_client.created = object()
    st.similarity_search_with_relevance_scores("q")
    kw = st.search_client.search_kwargs
    assert kw["semantic_error_mode"] == "partial" and kw["semantic_max_wait_in_milliseconds"] == 2000
    assert events == []  # results carried reranker scores → ranker worked


def test_semantic_quota_exceeded_falls_back_to_hybrid(events):
    """Free plan: 1,000 ranker requests/month. After that the request is refused → retry without the ranker."""
    from azure.core.exceptions import HttpResponseError

    st = make_store(semantic=True)
    st.index_client.created = object()
    calls = []

    def search(**kw):
        calls.append(kw)
        if kw.get("query_type") == "semantic":
            err = HttpResponseError(message="Semantic ranker free quota exceeded")
            err.status_code = 403
            raise err
        return [{"content": "RA overview", "title": "RA", "@search.score": 0.032}]

    st.search_client.search = search
    [(doc, score)] = st.similarity_search_with_relevance_scores("morning stiffness", k=3)
    assert doc.page_content == "RA overview" and score == pytest.approx(0.032)
    assert len(calls) == 2 and "query_type" not in calls[1]          # second call = plain hybrid
    assert calls[1]["search_text"] == "morning stiffness" and calls[1]["vector_queries"]
    assert events == [("semantic_ranker_fallback", {"reason": "rejected", "status": 403, "index": "medassist-ra-kb"})]


def test_semantic_partial_response_is_tracked(events):
    st = make_store(semantic=True)
    st.index_client.created = object()
    st.search_client.search = lambda **kw: [{"content": "x", "@search.score": 0.03}]  # no reranker score
    assert len(st.similarity_search_with_relevance_scores("q")) == 1
    assert events[0][0] == "semantic_ranker_fallback" and events[0][1]["reason"] == "partial"


def test_non_semantic_errors_still_surface():
    """Only the ranker gets a fallback; a broken search service is not hidden."""
    from azure.core.exceptions import HttpResponseError

    st = make_store(semantic=False)
    st.index_client.created = object()

    def boom(**kw):
        raise HttpResponseError(message="service down")

    st.search_client.search = boom
    with pytest.raises(HttpResponseError):
        st.similarity_search_with_relevance_scores("q")


def test_vectorstore_factory_selects_azure(settings, monkeypatch):
    from medassist.rag import vectorstore

    settings(vector_backend="azure_search", azure_search_endpoint="https://s.search.windows.net",
             azure_search_key="k", azure_search_index_prefix="medassist")
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda: DeterministicFakeEmbedding(size=8))
    vectorstore.get_vectorstore.cache_clear()
    try:
        vs = vectorstore.get_vectorstore("ra")
        assert isinstance(vs, AzureAISearchStore) and vs.index_name == "medassist-ra-kb"
    finally:
        vectorstore.get_vectorstore.cache_clear()


# ---------------- Document Intelligence ----------------
class FakeDIClient:
    def __init__(self, fail=False, pairs=None):
        self.fail, self.calls, self.features, self.pairs = fail, 0, [], pairs or []

    def begin_analyze_document(self, model_id, body, output_content_format=None, features=None):
        self.calls += 1
        self.features.append(features)
        assert model_id == "prebuilt-layout" and body.bytes_source and output_content_format == "markdown"
        if self.fail:
            raise RuntimeError("service unavailable")
        kvs = [SimpleNamespace(key=SimpleNamespace(content=k), value=SimpleNamespace(content=v) if v is not None else None,
                               confidence=c) for k, v, c in self.pairs] if features else None
        result = SimpleNamespace(content="# Lab report\n\n| Test | Value |\n|---|---|\n| CRP | 12 mg/L |",
                                 pages=[1], tables=[1], languages=[SimpleNamespace(locale="ar")], key_value_pairs=kvs)
        return SimpleNamespace(result=lambda: result)


def test_uploads_use_document_intelligence_with_fallback(settings, monkeypatch):
    settings(azure_docintel_endpoint="https://di.cognitiveservices.azure.com/", azure_docintel_key="k")
    fake = FakeDIClient()
    monkeypatch.setattr(docintel, "_client", lambda: fake)
    meta = {}
    text = processing.extract_text(b"%PDF-fake", "image/jpeg", meta)
    assert "| CRP | 12 mg/L |" in text
    assert meta == {"engine": "azure_document_intelligence", "pages": 1, "tables": 1, "languages": ["ar"],
                    "key_value_pairs": False, "fields_found": 0}

    # Service failure → local extraction, upload not lost
    fake.fail = True
    meta = {}
    monkeypatch.setattr(processing, "_extract_text_local", lambda d, ct: "local text")
    assert processing.extract_text(b"x", "image/png", meta) == "local text"
    assert meta["engine"] == "local" and meta["docintel_error"] == "RuntimeError"


PAIRS = [("Patient Name:", "Mona  Ali", 0.91), ("Collection date", "2026-10-02", 0.88), ("Fasting", None, 0.5)]


def test_key_value_pairs_off_by_default_sends_no_feature(settings, monkeypatch):
    settings(azure_docintel_endpoint="https://di.cognitiveservices.azure.com/", azure_docintel_key="k")
    fake = FakeDIClient(pairs=PAIRS)
    monkeypatch.setattr(docintel, "_client", lambda: fake)
    fields = []
    processing.extract_text(b"x", "application/pdf", {}, fields)
    assert fake.features == [None] and fields == []


def test_key_value_pairs_on_from_env(settings, monkeypatch):
    monkeypatch.setenv("DOCINTEL_KEY_VALUE_PAIRS", "true")
    from medassist.config import Settings
    assert Settings().docintel_key_value_pairs is True

    settings(azure_docintel_endpoint="https://di.cognitiveservices.azure.com/", azure_docintel_key="k",
             docintel_key_value_pairs=True)
    fake = FakeDIClient(pairs=PAIRS)
    monkeypatch.setattr(docintel, "_client", lambda: fake)
    meta, fields = {}, []
    processing.extract_text(b"x", "application/pdf", meta, fields)
    assert fake.features == [["keyValuePairs"]]
    assert fields == [
        {"key": "Patient Name", "value": "Mona Ali", "confidence": 0.91},
        {"key": "Collection date", "value": "2026-10-02", "confidence": 0.88},
        {"key": "Fasting", "value": "", "confidence": 0.5},
    ]
    assert meta["key_value_pairs"] is True and meta["fields_found"] == 3
    assert "Mona" not in str(meta)  # pair values never reach telemetry-safe metadata


def test_process_stores_fields_and_keeps_them_out_of_telemetry(settings, monkeypatch):
    from medassist.db.models import Document as DocRow, DocumentKind

    settings(azure_docintel_endpoint="https://di.cognitiveservices.azure.com/", azure_docintel_key="k",
             docintel_key_value_pairs=True)
    monkeypatch.setattr(docintel, "_client", lambda: FakeDIClient(pairs=PAIRS))
    seen = {}
    monkeypatch.setattr(processing, "extract_lab_values", lambda text, fields: seen.update(fields=fields) or
                        [{"test": "CRP", "value": "12", "unit": "mg/L"}])
    events = []
    monkeypatch.setattr(observability, "track", lambda name, **dims: events.append((name, dims)))

    doc = DocRow(kind=DocumentKind.lab_report, filename="r.pdf", content_type="application/pdf", storage_uri="x")
    processing.process(doc, b"%PDF", auto_detect=False)
    assert doc.extracted_data["fields"][0] == {"key": "Patient Name", "value": "Mona Ali", "confidence": 0.91}
    assert doc.extracted_data["labs"][0]["test_name"] == "CRP" and doc.extracted_data["labs"][0]["test_code"] == "crp"
    assert "fields" not in doc.extracted_data["extraction"]
    assert seen["fields"] and seen["fields"][1]["key"] == "Collection date"  # lab extraction sees the header
    assert events and events[0][0] == "document_processed"
    assert "Mona" not in str(events) and "2026-10-02" not in str(events)


def test_document_intelligence_disabled_by_default(settings):
    settings(azure_docintel_endpoint="", azure_docintel_key="")
    meta = {}
    assert processing.extract_text(b"hello", "text/plain", meta) == "hello" and meta["engine"] == "local"


def test_kb_pdf_uses_document_intelligence(settings, monkeypatch):
    from pypdf import PdfWriter

    from medassist.kb.extract import pdf_to_markdown

    buf = io.BytesIO()
    w = PdfWriter()
    w.add_blank_page(200, 200)
    w.write(buf)
    settings(azure_docintel_endpoint="https://di", azure_docintel_key="k", docintel_for_kb_pdfs=True)
    monkeypatch.setattr(docintel, "_client", lambda: FakeDIClient())
    assert pdf_to_markdown(buf.getvalue()).markdown.startswith("# Lab report")
    settings(docintel_for_kb_pdfs=False)
    assert "Lab report" not in pdf_to_markdown(buf.getvalue()).markdown


def test_unchanged_pdf_is_not_re_extracted(monkeypatch):
    """Byte-identical file → no extraction call (no Document Intelligence cost)."""
    from langchain_core.vectorstores import InMemoryVectorStore
    from sqlalchemy import select

    from medassist.db.models import KnowledgeSource, ReusePolicy
    from medassist.db.session import init_db, session_scope
    from medassist.kb import pipeline
    from medassist.kb.extract import Extracted
    from medassist.kb.fetch import FetchResult
    from medassist.kb.registry import SourceSpec, sync_registry

    init_db()
    url = "https://www.nice.org.uk/guidance/ng100.pdf"
    spec = SourceSpec(code="AZPDF1", specialty="rheumatoid_arthritis", tier="clinical", title="NG100", publisher="NICE",
                      url=url, doc_type="guideline_pdf", audience="clinician", license_note="",
                      reuse_policy=ReusePolicy.ingest)
    with session_scope() as db:
        sync_registry(db, [spec])

    calls = []
    monkeypatch.setattr(pipeline, "_extract", lambda res: calls.append(1) or Extracted("Guideline", "Guidance. " * 60))
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))

    class Fetcher:
        etag = "e1"

        def get(self, u, etag=None, last_modified=None):  # never 304: forces the byte-hash path
            return FetchResult(u, u, 200, content=b"%PDF-1.7 same bytes", content_type="application/pdf", etag=self.etag)

    f = Fetcher()

    def run_once():
        with session_scope() as db:
            src = db.scalar(select(KnowledgeSource).where(KnowledgeSource.source_code == "AZPDF1"))
            return pipeline.refresh_source(db, spec, src, f, vectorstore_for=lambda kb: store, auto_approve=True)

    assert run_once()[0].action == "new"
    f.etag = "e2"  # new ETag, identical bytes
    assert run_once()[0].action == "unchanged"
    assert len(calls) == 1


# ---------------- Azure OpenAI auth ----------------
def test_azure_openai_key_or_entra(settings, monkeypatch):
    from medassist import azure_auth, llm

    settings(azure_openai_api_key="secret")
    assert llm._azure_auth_kwargs() == {"api_key": "secret"}
    settings(azure_openai_api_key="", azure_use_entra_id=True, azure_openai_endpoint="https://aoai")
    monkeypatch.setattr(azure_auth, "openai_token_provider", lambda: "TOKEN_PROVIDER")
    assert llm._azure_auth_kwargs() == {"azure_ad_token_provider": "TOKEN_PROVIDER"}
    assert get_settings().azure_openai_enabled


# ---------------- Blob ----------------
def test_blob_names_never_contain_original_filename():
    name = storage._blob_name("PT-1A2B3C4D", "Ahmed Mohamed lab report.PDF")
    assert name.startswith("PT-1A2B3C4D/") and name.endswith(".pdf") and "Ahmed" not in name


def test_azure_blob_save_uses_separate_kb_container(settings, monkeypatch):
    uploaded = []

    class Container:
        def __init__(self, n): self.n = n
        def exists(self): return True
        def upload_blob(self, name, data, **kw): uploaded.append((self.n, name))

    settings(storage_backend="azure_blob", azure_blob_container="patient-documents",
             azure_blob_kb_container="knowledge-sources")
    monkeypatch.setattr(storage, "_container", lambda n: Container(n))
    assert storage.save("PT-1", "x.pdf", b"1", "application/pdf").startswith("azureblob://patient-documents/PT-1/")
    assert storage.save("S012", "y.pdf", b"1", "application/pdf", kb=True).startswith("azureblob://knowledge-sources/")


def test_broken_blob_connection_string_gives_a_clear_error_without_the_secret(settings):
    secret = "only-the-key-was-pasted-abc123=="
    settings(storage_backend="azure_blob", azure_storage_connection_string=secret)
    storage._service_client.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="AccountName=") as err:
            storage._service_client()
        assert secret not in str(err.value)
    finally:
        storage._service_client.cache_clear()


# ---------------- Application Insights ----------------
def test_telemetry_off_without_connection_string(settings):
    settings(applicationinsights_connection_string="")
    assert observability.init_telemetry() is False
    observability.track("chat_turn", mode="ra")  # no-op, no error
    with observability.span("x"):
        pass


def test_track_emits_custom_event_without_complex_values(monkeypatch, caplog):
    monkeypatch.setattr(observability, "_telemetry_on", True)
    with caplog.at_level(logging.INFO, logger="medassist.events"):
        observability.track("chat_turn", mode="ra", emergency=False, latency_ms=812,
                            question={"text": "should never be sent"}, none_value=None)
    rec = caplog.records[-1]
    assert rec.getMessage() == "chat_turn"
    assert getattr(rec, "microsoft.custom_event.name") == "chat_turn"
    assert rec.mode == "ra" and rec.latency_ms == 812
    assert not hasattr(rec, "question") and not hasattr(rec, "none_value")


def test_chat_turn_telemetry_has_no_text(monkeypatch):
    """The chat_turn event carries counts and flags only, never the question/answer or patient code."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from medassist.auth import register_patient
    from medassist.db import repository as repo
    from medassist.db.models import ChatType
    from medassist.db.session import init_db, session_scope
    from medassist.graphs import chat

    init_db()
    with session_scope() as db:
        p = register_patient(db, "tele@x.test", "pw-123456", "T")
        conv = repo.create_conversation(db, p.id, ChatType.ra)
        pid, code, cid = p.id, p.patient_code, conv.id
    model = FakeListChatModel(responses=['{"route": "self_care", "ra_cues": [], "search_query": "knee pain"}', "Answer [1]", "[]"])
    monkeypatch.setattr(chat, "get_chat_model", lambda temperature=None: model)
    monkeypatch.setattr(chat, "retrieve", lambda kb, q, k=5: [])
    monkeypatch.setattr(chat, "web_search", lambda q: [])
    events = []
    monkeypatch.setattr(observability, "track", lambda e, **d: events.append((e, d)))
    chat.run_chat("ra", pid, code, cid, "My name is Sara and my knees hurt")
    name, dims = events[-1]
    assert name == "chat_turn" and dims["mode"] == "ra" and "latency_ms" in dims
    flat = " ".join(str(v) for v in dims.values())
    assert "Sara" not in flat and code not in flat and "Answer" not in flat


def test_ranker_refusal_pauses_it_instead_of_retrying_every_search(events):
    """A used-up free quota answers 402 every time; after the first, skip the ranker instead of paying two calls."""
    from azure.core.exceptions import HttpResponseError

    st = make_store(semantic=True)
    st.index_client.created = object()
    calls = []

    def search(**kw):
        calls.append(kw.get("query_type"))
        if kw.get("query_type") == "semantic":
            err = HttpResponseError(message="quota")
            err.status_code = 402
            raise err
        return [{"content": "x", "@search.score": 0.03}]

    st.search_client.search = search
    for _ in range(3):
        st.similarity_search_with_relevance_scores("q")
    assert calls == ["semantic", None, None, None]
    assert len(events) == 1
