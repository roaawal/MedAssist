import hashlib
import re
import sys
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from medassist.geolocation import browser_location  # noqa: E402
from medassist.tools.hospitals import AzureMapsError, geocode, nearby_hospitals, search_hospital_phone  # noqa: E402
from medassist.i18n import t  # noqa: E402
from medassist.ui import directed, require_role, setup_page  # noqa: E402

lang = setup_page("hospitals")
require_role(lang)
st.caption(t("hospitals_intro", lang))
st.warning(t("hospitals_emergency_warning", lang), icon=":material/emergency:")

result_key = "hospital_search_results"
contact_cache_key = "hospital_contact_search_cache"
contact_search_cache = st.session_state.setdefault(contact_cache_key, {})


def run_search(location: dict, radius_km: int) -> None:
    """Find hospitals around a resolved location and keep the results for this session."""
    with st.spinner(t("hospitals_loading", lang)):
        try:
            hospitals = nearby_hospitals(
                location["lat"], location["lon"],
                radius_m=radius_km * 1000,
                limit=25,
                language="ar-EG" if lang.startswith("ar") else "en-US",
            )
            st.session_state[result_key] = {"location": location, "radius": radius_km, "hospitals": hospitals}
        except AzureMapsError as exc:
            st.error(str(exc))
        except Exception:
            st.error("Azure Maps search failed. Please check your settings and try again.")


# Ask for the browser's location when the page opens (once per session), and search around it automatically.
geo = browser_location(
    key="hospital_geolocation",
    label=t("hospitals_use_my_location", lang),
    waiting=t("hospitals_locating", lang),
    auto="hospital_geo_seen" not in st.session_state,
)
st.session_state["hospital_geo_seen"] = True
if geo and geo.get("at") != st.session_state.get("hospital_geo_used"):
    st.session_state["hospital_geo_used"] = geo.get("at")
    if "lat" in geo:
        st.session_state.pop("hospital_geo_error", None)
        st.session_state.pop(result_key, None)
        run_search({"lat": geo["lat"], "lon": geo["lon"], "name": t("hospitals_my_location", lang)},
                   st.session_state.get("hospital_radius", 5))
    else:
        st.session_state["hospital_geo_error"] = geo.get("error")
if st.session_state.get("hospital_geo_error") and result_key not in st.session_state:
    error_key = ("hospitals_location_denied" if st.session_state["hospital_geo_error"] == "denied"
                 else "hospitals_location_unavailable")
    st.info(t(error_key, lang), icon=":material/location_off:")

with st.form("hospital_search", border=True):
    place_col, radius_col = st.columns([3, 1], gap="medium")
    with place_col:
        place = st.text_input(
            t("hospitals_location", lang),
            placeholder=t("hospitals_location_placeholder", lang),
        )
    with radius_col:
        radius = st.slider(t("hospitals_radius", lang), 1, 25, 5, key="hospital_radius")
    submitted = st.form_submit_button(t("hospitals_search", lang), type="primary", icon=":material/search:")

if submitted:
    st.session_state.pop(result_key, None)
    if not place.strip():
        st.error(t("hospitals_location_required", lang))
    else:
        try:
            location = geocode(place)
        except AzureMapsError as exc:
            st.error(str(exc))
            location = False
        except Exception:
            st.error("Azure Maps search failed. Please check your settings and try again.")
            location = False
        if location is None:
            st.error(t("hospitals_not_found", lang))
        elif location:
            run_search(location, radius)

search = st.session_state.get(result_key)
if search:
    hospitals = search["hospitals"]
    location = search["location"]
    st.subheader(
        t("hospitals_results", lang).format(
            count=len(hospitals), radius=search["radius"], place=location["name"]
        ),
        icon=":material/location_on:",
    )

    if not hospitals:
        st.info(t("hospitals_no_results", lang), icon=":material/info:")
    else:
        map_points = [{
            "lat": location["lat"], "lon": location["lon"],
            "marker_color": "#FF9FD3", "marker_size": 20,
        }]
        map_points.extend({
            "lat": hospital["lat"], "lon": hospital["lon"],
            "marker_color": "#B37BA4", "marker_size": 12,
        } for hospital in hospitals)
        st.map(
            map_points,
            latitude="lat",
            longitude="lon",
            color="marker_color",
            size="marker_size",
            zoom=12,
            height=440,
            alt=t("hospitals_map_alt", lang),
        )

        controls = st.columns([1, 2], gap="medium")
        sort_label = controls[0].selectbox(
            t("hospitals_sort", lang), ["nearest", "name"],
            format_func=lambda key: t("hospitals_nearest" if key == "nearest" else "hospitals_name_sort", lang),
        )
        filter_text = controls[1].text_input(
            t("hospitals_filter", lang), placeholder=t("hospitals_filter_placeholder", lang)
        )
        rtl = lang.startswith("ar")
        needle = filter_text.strip().casefold()
        filtered = [
            hospital for hospital in hospitals
            if not needle or needle in hospital["name"].casefold() or needle in hospital["address"].casefold()
        ]
        filtered.sort(key=(lambda hospital: hospital["distance_km"]) if sort_label == "nearest"
                      else (lambda hospital: hospital["name"].casefold()))

        for hospital in filtered:
            with st.container(border=True):
                # Same layout in both languages: details on the left, buttons on the right.
                name_col, action_col = st.columns([4, 1], gap="medium")
                with name_col:
                    # Names and addresses come from Azure Maps in English; show them as-is, left to right.
                    with directed(hospital["name"], f"hospital-name-{hospital['id']}"):
                        st.subheader(hospital["name"], icon=":material/local_hospital:")
                        address = hospital["address"] or t("hospitals_address", lang)
                        st.caption(f"{hospital['distance_km']:.2f} km · {address}")
                    if hospital["emergency"]:
                        st.badge(t("hospitals_emergency_service", lang), icon=":material/emergency:", color="orange")
                with action_col:
                    phone = re.sub(r"[^0-9+]", "", hospital["phone"] or "")
                    if phone:
                        st.link_button(t("hospitals_phone", lang), f"tel:{phone}", icon=":material/call:",
                                       width="stretch")
                    if hospital["website"]:
                        website = hospital["website"]
                        if not website.startswith(("http://", "https://")):
                            website = f"https://{website}"
                        st.link_button("الموقع الإلكتروني" if rtl else "Website", website,
                                       icon=":material/open_in_new:", width="stretch")
                    # Directions open in the visitor's maps app; only the hospital's own position goes in the link.
                    destination = f"{hospital['lat']},{hospital['lon']}"
                    st.link_button(
                        "Google Maps",
                        "https://www.google.com/maps/dir/?" + urlencode({"api": 1, "destination": destination}),
                        icon=":material/directions:", width="stretch",
                    )
                    st.link_button(
                        "Apple Maps",
                        "https://maps.apple.com/?" + urlencode({"daddr": destination, "q": hospital["name"]}),
                        icon=":material/map:", width="stretch",
                    )
                if not phone or not hospital["website"]:
                    search_id = hashlib.sha1(
                        f"{hospital['name']}|{hospital['address']}".encode("utf-8")
                    ).hexdigest()[:12]
                    if search_id not in contact_search_cache:
                        with st.spinner(t("hospitals_web_searching", lang)):
                            contact_search_cache[search_id] = search_hospital_phone(
                                hospital["name"], hospital["address"]
                            )
                    web_results = contact_search_cache[search_id]
                    if web_results is None:
                        st.caption(t("hospitals_web_search_unconfigured", lang))
                    elif web_results:
                        # Use web results only to fill missing fields; retain their source links for verification.
                        web_phone = next((item["phones"].split(", ")[0] for item in web_results if item["phones"]), "")
                        web_page = next((item for item in web_results if item["url"]), None)
                        if not phone and web_phone:
                            clean_phone = re.sub(r"[^0-9+]", "", web_phone)
                            st.markdown(f"**{t('hospitals_phone_candidates', lang)}:** [⁦{web_phone}⁩](tel:{clean_phone})")  # isolate keeps digits left-to-right in Arabic
                        if not hospital["website"] and web_page:
                            st.link_button(web_page["title"], web_page["url"], icon=":material/open_in_new:")
                        source = next((item for item in web_results if item["phones"] and item["url"]), web_page)
                        if source:  # in Arabic this note and its button sit on the right
                            with st.container(horizontal_alignment="right" if rtl else "left", gap="small"):
                                st.caption(t("hospitals_contact_source", lang))
                                st.link_button(t("hospitals_open_source", lang), source["url"],
                                               icon=":material/open_in_new:")
                    else:
                        st.caption(t("hospitals_web_search_empty", lang))
        if not filtered:
            st.info(t("hospitals_no_results", lang))
