import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist import labs  # noqa: E402
from medassist.db.models import Role  # noqa: E402
from medassist.db.session import session_scope  # noqa: E402
from medassist.i18n import t  # noqa: E402
from medassist.ui import render_evidence, require_role, setup_page  # noqa: E402

lang = setup_page("results")
user = require_role(lang, Role.patient)

with session_scope() as db:
    results = [
        {"code": r.test_code, "name": labs.label(r.test_code, r.test_name, lang), "value_text": r.value_text,
         "value": r.value_num, "unit": r.unit, "range": r.reference_range, "flag": r.flag,
         "date": r.taken_on or r.created_at.date()}
        for r in labs.history(db, user.patient_id)
    ]

render_evidence(user.patient_id, lang)

if not results:
    st.info(t("results_empty", lang))
    st.stop()

groups: dict[str, list[dict]] = {}
for r in results:
    group = labs.BY_CODE[r["code"]].group if r["code"] in labs.BY_CODE else "other"
    groups.setdefault(group, []).append(r)

order = ["ra_antibodies", "inflammation", "liver", "kidney", "blood_count", "other"]
for group in [g for g in order if g in groups]:
    st.subheader(t(f"group_{group}", lang))
    rows = groups[group]
    by_test: dict[str, list[dict]] = {}
    for r in rows:
        by_test.setdefault(r["name"], []).append(r)
    for name, series in by_test.items():
        with st.container(border=True):
            latest = series[-1]
            st.markdown(f"**{name}**: {latest['value_text']} {latest['unit']} "
                        f"({t('flag_' + latest['flag'], lang)}, {latest['date']})")
            numeric = [r for r in series if r["value"] is not None]
            if len(numeric) >= 2:
                st.line_chart({"date": [str(r["date"]) for r in numeric], name: [r["value"] for r in numeric]},
                              x="date", y=name, height=180)
            st.dataframe([{
                t("col_date", lang): str(r["date"]), t("col_value", lang): r["value_text"],
                t("col_unit", lang): r["unit"], t("col_range", lang): r["range"],
                t("col_flag", lang): t("flag_" + r["flag"], lang),
            } for r in reversed(series)], hide_index=True, width="stretch")
