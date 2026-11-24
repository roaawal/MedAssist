"""Admin: knowledge-base status, manual refresh and review queue."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402
from sqlalchemy import select  # noqa: E402

from medassist.db.models import KnowledgeDocument, KnowledgeSource, ReviewStatus, Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.kb.index import kb_for  # noqa: E402
from medassist.kb.registry import load_registry  # noqa: E402
from medassist.kb.runner import DEFAULT_REGISTRY, embeddings_configured, run_refresh  # noqa: E402
from medassist.ui import require_role, setup_page  # noqa: E402
from medassist.rag.retriever import retrieve  # noqa: E402

lang = setup_page("knowledge_base")
user = require_role(lang, Role.admin, Role.doctor)

if user.role == Role.doctor:
    st.caption(
        "Read-only access to the same approved main medical knowledge base used by Admin. "
        "Source management, refresh, approval, rejection, and indexing remain administrator-only."
    )
    query = st.text_input(
        "Search the main medical knowledge base",
        placeholder="Search guidelines, diseases, medicines, tests, and clinical topics…",
        key=f"doctor_main_kb_search_{user.doctor_id}",
    )
    if query:
        left, right = st.columns(2)
        with left:
            st.markdown("### General medical knowledge")
            results = retrieve("general", query, k=10)
            if not results:
                st.info("No matching general medical sources were found.")
            for item in results:
                with st.expander(item.title):
                    st.caption(" · ".join(x for x in [item.publisher, item.year, item.source_code] if x))
                    st.write(item.snippet)
                    if item.url:
                        st.link_button("Open original source", item.url)
        with right:
            st.markdown("### Rheumatology / RA knowledge")
            results = retrieve("ra", query, k=10)
            if not results:
                st.info("No matching RA sources were found.")
            for item in results:
                with st.expander(item.title):
                    st.caption(" · ".join(x for x in [item.publisher, item.year, item.source_code] if x))
                    st.write(item.snippet)
                    if item.url:
                        st.link_button("Open original source", item.url)

    st.divider()
    st.subheader("Approved knowledge library")
    with session_scope() as db:
        sources = list(db.scalars(
            select(KnowledgeSource).where(KnowledgeSource.enabled.is_(True))
            .order_by(KnowledgeSource.specialty, KnowledgeSource.source_code)
        ))
        if sources:
            st.dataframe(
                [{
                    "Specialty": source.specialty,
                    "Source code": source.source_code,
                    "Title": source.title,
                    "Publisher": source.publisher,
                    "Type": source.doc_type,
                    "Status": source.url_status,
                    "Last checked": source.last_checked_at.strftime("%Y-%m-%d") if source.last_checked_at else "Not checked",
                    "Approved documents": sum(
                        1 for doc in source.documents
                        if doc.is_current and doc.review_status == ReviewStatus.approved
                    ),
                } for source in sources],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No knowledge-base sources have been synced yet.")
        docs = list(db.scalars(
            select(KnowledgeDocument).where(
                KnowledgeDocument.is_current.is_(True),
                KnowledgeDocument.review_status == ReviewStatus.approved,
            ).order_by(KnowledgeDocument.title)
        ))
        if docs:
            for doc in docs:
                with st.expander(f"{doc.title} · {doc.source.source_code}"):
                    st.caption(
                        f"{doc.source.publisher} · {doc.language} · version {doc.version} · "
                        f"fetched {doc.fetched_at:%Y-%m-%d}"
                    )
                    st.markdown((doc.content_markdown or "")[:8000])
                    if doc.url:
                        st.link_button("Open original source", doc.url)
        else:
            st.info("No approved knowledge documents are currently available.")
    st.stop()

st.caption(
    "Curated sources come from data/sources/ra_sources.csv. Public-domain sources go live automatically; "
    "'verify' sources wait for review below; copyrighted sources are only linked, never stored."
)

# ---------------- refresh ----------------
st.subheader("Refresh")
codes_all = [s.code for s in load_registry(DEFAULT_REGISTRY)]
c1, c2, c3 = st.columns([3, 1, 1])
picked = c1.multiselect("Sources (empty = all)", codes_all)
force = c2.checkbox("Ignore schedule", value=bool(picked), help="Re-check even if the refresh interval has not passed")
can_index = embeddings_configured()
index = c3.checkbox("Index", value=can_index, disabled=not can_index,
                    help="Embed approved pages into the vector store (needs Azure OpenAI / OpenAI keys)")
if not can_index:
    st.info("No embedding keys configured: pages will be fetched and versioned, and indexed on a later run.")

if st.button("Run refresh", type="primary"):
    rows = []
    table = st.empty()
    with st.status("Fetching sources… (polite crawling: ~2 s between requests to the same site)", expanded=True) as status:
        def show(o):
            rows.append({"source": o.source_code, "action": o.action, "detail": o.detail, "url": o.url})
            table.dataframe(rows, width="stretch", hide_index=True)

        totals = run_refresh(codes=picked or None, only_due=not force, index=index, on_outcome=show)
        status.update(label=f"Done: {dict(totals)}", state="complete")

# ---------------- status ----------------
st.subheader("Sources")
with session_scope() as db:
    srcs = list(db.scalars(select(KnowledgeSource).order_by(KnowledgeSource.source_code)))
    st.dataframe(
        [
            {
                "code": s.source_code, "publisher": s.publisher, "title": s.title[:60], "policy": s.reuse_policy.value,
                "enabled": s.enabled, "status": s.url_status,
                "last checked": s.last_checked_at.strftime("%Y-%m-%d %H:%M") if s.last_checked_at else "never",
                "every (days)": s.refresh_days,
                "pages": sum(1 for d in s.documents if d.is_current),
                "live chunks": sum(len(d.indexed_chunk_ids or []) for d in s.documents),
                "error": s.last_error or "",
            }
            for s in srcs
        ],
        width="stretch", hide_index=True,
    )
    if not srcs:
        st.info("No sources synced yet. Run a refresh.")

# ---------------- review queue ----------------
st.subheader("Waiting for review")
with session_scope() as db:
    pending = list(db.scalars(
        select(KnowledgeDocument).where(KnowledgeDocument.review_status == ReviewStatus.pending,
                                        KnowledgeDocument.is_current.is_(True))
    ))
    if not pending:
        st.success("Nothing to review.")
    for d in pending:
        src = d.source
        with st.expander(f"{src.source_code} · v{d.version} · {d.title[:80]}"):
            st.markdown(f"**URL:** {d.url}  \n**Licence note:** {src.license_note or '—'}  \n"
                        f"**Fetched:** {d.fetched_at:%Y-%m-%d} · {len(d.content_markdown):,} characters")
            st.warning("Approve only after confirming the licence allows this use and the extracted text is clean.")
            st.text_area("Extracted text", d.content_markdown[:6000], height=250, disabled=True, key=f"txt{d.id}")
            a, r = st.columns(2)
            if a.button("Approve & index", key=f"ok{d.id}", disabled=not can_index):
                from medassist.kb.pipeline import approve
                from medassist.rag.vectorstore import get_vectorstore

                n = approve(db, d, user.full_name, get_vectorstore(kb_for(src)))
                db.commit()
                st.toast(f"Approved {src.source_code}: {n} chunks indexed")
                st.rerun()
            if r.button("Reject", key=f"no{d.id}"):
                from medassist.kb.pipeline import reject
                from medassist.rag.vectorstore import get_vectorstore

                vs = get_vectorstore(kb_for(src)) if can_index else None
                if vs is not None:
                    reject(d, user.full_name, vs)
                else:
                    d.review_status, d.reviewed_by = ReviewStatus.rejected, user.full_name
                db.commit()
                st.rerun()
