import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist.db import repository as repo  # noqa: E402
from medassist.db.models import Document, DocumentKind, Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.documents import processing, storage  # noqa: E402
from medassist.ui import render_document_data, require_role, setup_page  # noqa: E402

lang = setup_page("uploads")
user = require_role(lang, Role.patient)

MAX_MB = 25
ALLOWED = ["pdf", "png", "jpg", "jpeg", "txt", "dcm"]

with st.form("upload", clear_on_submit=True):
    kind = st.selectbox("Type", [k.value for k in DocumentKind])
    file = st.file_uploader("File", type=ALLOWED)
    submitted = st.form_submit_button("Upload")

if submitted and file is not None:
    data = file.getvalue()
    if len(data) > MAX_MB * 1024 * 1024:
        st.error(f"File too large (max {MAX_MB} MB).")
    else:
        with session_scope() as db, st.spinner("Processing…"):
            p = repo.get_patient(db, user.patient_id)
            uri = storage.save(p.patient_code, file.name, data, file.type or "application/octet-stream")
            doc = Document(patient_id=p.id, kind=DocumentKind(kind), filename=file.name,
                           content_type=file.type or "application/octet-stream", storage_uri=uri)
            processing.process(doc, data)
            db.add(doc)
        st.success(f"Uploaded {file.name}")

st.divider()
with session_scope() as db:
    for d in repo.list_documents(db, user.patient_id):
        with st.expander(f"{d.uploaded_at:%Y-%m-%d} · {d.kind.value} · {d.filename} · {d.status.value}"):
            render_document_data(d.extracted_data)
            if d.extracted_text:
                st.text_area("Extracted text", d.extracted_text[:5000], height=200, disabled=True, key=f"t{d.id}")
