import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist.tools.hospitals import geocode, nearby_hospitals  # noqa: E402
from medassist.ui import require_role, setup_page  # noqa: E402

lang = setup_page("hospitals")
require_role(lang)
st.warning("In an emergency, call 123 in Egypt or your local emergency number.", icon=":material/emergency:")

place = st.text_input("City / area", placeholder="e.g. Nasr City, Cairo")
radius = st.slider("Radius (km)", 1, 25, 5)
if st.button("Search") and place:
    with st.spinner("Searching…"):
        try:
            loc = geocode(place)
            if not loc:
                st.error("Location not found.")
                st.stop()
            hospitals = nearby_hospitals(*loc, radius_m=radius * 1000)
        except Exception as exc:
            st.error(f"Search failed: {exc}")
            st.stop()
    if not hospitals:
        st.info("No hospitals found in this radius.")
    else:
        st.map([{"lat": h["lat"], "lon": h["lon"]} for h in hospitals])
        st.dataframe(
            [{k: h[k] for k in ("name", "name_ar", "distance_km", "phone", "emergency")} for h in hospitals],
            width="stretch",
        )
