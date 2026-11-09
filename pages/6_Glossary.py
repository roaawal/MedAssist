import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist.tools.glossary import explain_with_llm, lookup  # noqa: E402
from medassist.ui import require_role, setup_page  # noqa: E402

lang = setup_page("glossary")
require_role(lang)

term = st.text_input("Term / المصطلح", placeholder="e.g. anti-CCP, ESR, روماتويد")
if term:
    hits = lookup(term)
    for h in hits:
        st.markdown(f"### {h['term_en']} — {h.get('term_ar', '')}")
        st.markdown(h["definition_ar"] if lang == "ar" and h.get("definition_ar") else h["definition_en"])
        if h.get("source"):
            st.caption(f"Source: {h['source']}")
    if not hits:
        st.info("Not in the curated glossary — AI explanation (verify with your doctor):")
        with st.spinner("…"):
            try:
                st.markdown(explain_with_llm(term, lang))
            except Exception as exc:
                st.error(f"Unavailable: {exc}")
