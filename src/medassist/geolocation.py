"""Browser geolocation for Streamlit: asks the visitor for location access and returns their coordinates.

The browser shows its own permission prompt. Coordinates are sent only to this app's server, where they are
used for the nearby-hospital search and are not stored in the database.
"""
from __future__ import annotations

import streamlit as st

_HTML = """
<div class="geo">
  <button type="button" class="geo-btn"></button>
  <span class="geo-status"></span>
</div>
"""

_CSS = """
.geo { display: flex; align-items: center; gap: .75rem; flex-wrap: wrap; font-family: inherit; }
.geo-btn {
  font: inherit; cursor: pointer; padding: .45rem 1rem; border-radius: 999px;
  border: 1px solid var(--st-primary-color, #8E5A80); background: var(--st-primary-color, #8E5A80); color: #fff;
}
.geo-btn:disabled { opacity: .6; cursor: progress; }
.geo-status { font-size: .875rem; opacity: .75; }
"""

_JS = """
export default function(component) {
  const { setStateValue, parentElement, data } = component;
  const btn = parentElement.querySelector('.geo-btn');
  const status = parentElement.querySelector('.geo-status');
  btn.textContent = data.label;

  const ask = () => {
    if (!navigator.geolocation) {
      setStateValue('location', { error: 'unavailable', at: Date.now() });
      return;
    }
    btn.disabled = true;
    status.textContent = data.waiting;
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        btn.disabled = false; status.textContent = '';
        setStateValue('location', {
          lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy: pos.coords.accuracy, at: Date.now(),
        });
      },
      (err) => {
        btn.disabled = false; status.textContent = '';
        setStateValue('location', { error: err.code === 1 ? 'denied' : 'unavailable', at: Date.now() });
      },
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 },
    );
  };

  btn.onclick = ask;
  // Ask once automatically when the page opens; the browser shows its permission prompt.
  if (data.auto && !parentElement.__geoAsked) {
    parentElement.__geoAsked = true;
    ask();
  }
}
"""

_component = st.components.v2.component("medassist_geolocation", html=_HTML, css=_CSS, js=_JS)


def browser_location(*, key: str, label: str, waiting: str, auto: bool) -> dict | None:
    """Render a "use my location" button; with auto=True, request location as soon as it mounts.

    Returns {"lat", "lon", "accuracy", "at"} on success, {"error": "denied" | "unavailable", "at"} on failure,
    or None before the visitor has answered.
    """
    result = _component(
        key=key,
        data={"label": label, "waiting": waiting, "auto": auto},
        default={"location": None},
        height="content",
        on_location_change=lambda: None,
    )
    return result.location
