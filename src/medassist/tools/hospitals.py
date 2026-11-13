"""Hospital discovery backed by Azure Maps geocoding and POI search."""
from __future__ import annotations

import math
import logging
import re
from typing import Any

import requests

from medassist.config import get_settings

_BASE_URL = "https://atlas.microsoft.com"
_GEOCODE_VERSION = "2026-01-01"
_POI_VERSION = "1.0"  # Nearby POI search is still exposed through Search v1.
_HOSPITAL_CATEGORY = "7321"  # Hospital / polyclinic category set.
_log = logging.getLogger(__name__)


def search_hospital_phone(name: str, address: str = "", max_results: int = 4) -> list[dict[str, str]] | None:
    """Search the web for public phone details. None means search is not configured."""
    settings = get_settings()
    if not settings.web_search_enabled:
        return None

    query = f'{name} {address} hospital official phone number'.strip()
    try:
        from tavily import TavilyClient

        response = TavilyClient(api_key=settings.tavily_api_key).search(
            query=query, max_results=max_results, search_depth="basic"
        )
    except Exception:
        _log.exception("Hospital contact web search failed")
        return []

    results: list[dict[str, str]] = []
    for item in response.get("results", []):
        snippet = str(item.get("content") or "")
        # Keep only phone-like sequences; the source link is shown so users can verify them.
        candidates = []
        for match in re.findall(r"(?<!\w)\+?\d[\d\s()./-]{5,}\d(?!\w)", snippet):
            digits = re.sub(r"\D", "", match)
            if 7 <= len(digits) <= 15 and match.strip() not in candidates:
                candidates.append(match.strip())
        results.append({
            "title": str(item.get("title") or "Search result"),
            "url": str(item.get("url") or ""),
            "snippet": snippet[:700],
            "phones": ", ".join(candidates),
        })
    return results


class AzureMapsError(RuntimeError):
    """Safe, user-facing Azure Maps configuration or request error."""


def _get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    key = get_settings().azure_maps_subscription_key.strip()
    if not key:
        raise AzureMapsError(
            "Azure Maps is not configured. Add AZURE_MAPS_SUBSCRIPTION_KEY to your .env file, then restart the app."
        )

    try:
        response = requests.get(
            f"{_BASE_URL}/{path.lstrip('/')}",
            params={**params, "subscription-key": key},
            timeout=(5, 20),
        )
    except requests.Timeout as exc:
        raise AzureMapsError("Azure Maps took too long to respond. Please try again.") from exc
    except requests.RequestException as exc:
        raise AzureMapsError("Could not reach Azure Maps. Check your internet connection and try again.") from exc

    if response.status_code in {401, 403}:
        raise AzureMapsError("Azure Maps rejected its subscription key. Check AZURE_MAPS_SUBSCRIPTION_KEY in .env.")
    if response.status_code == 429:
        raise AzureMapsError("Azure Maps is receiving too many requests. Please wait a moment and try again.")
    if response.status_code >= 500:
        raise AzureMapsError("Azure Maps is temporarily unavailable. Please try again shortly.")
    if response.status_code >= 400:
        raise AzureMapsError("Azure Maps could not complete this search. Check the location and search radius.")

    try:
        return response.json()
    except ValueError as exc:
        raise AzureMapsError("Azure Maps returned an unreadable response. Please try again.") from exc


def geocode(place: str) -> dict[str, Any] | None:
    """Resolve a user-entered city or area with Azure Maps Geocoding."""
    query = place.strip()
    if not query:
        return None

    data = _get(
        "geocode",
        {"api-version": _GEOCODE_VERSION, "query": query, "top": 5},
    )
    features = data.get("features") or []
    if not features:
        return None

    # Prefer a high-confidence match when Azure Maps returns several candidates.
    feature = next(
        (item for item in features if (item.get("properties") or {}).get("confidence") == "High"),
        features[0],
    )
    coordinates = (feature.get("geometry") or {}).get("coordinates") or []
    if len(coordinates) < 2:
        return None

    properties = feature.get("properties") or {}
    address = properties.get("address") or {}
    return {
        "lat": float(coordinates[1]),
        "lon": float(coordinates[0]),
        "name": address.get("formattedAddress") or query,
        "confidence": properties.get("confidence", ""),
    }


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def nearby_hospitals(
    lat: float,
    lon: float,
    radius_m: int = 5000,
    limit: int = 15,
    language: str = "en-US",
) -> list[dict[str, Any]]:
    """Find hospitals around a coordinate using Azure Maps POI search."""
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Latitude or longitude is outside the valid range.")
    if radius_m <= 0:
        raise ValueError("Search radius must be greater than zero.")
    limit = max(1, min(int(limit), 100))

    data = _get(
        "search/fuzzy/json",
        {
            "api-version": _POI_VERSION,
            "query": "hospital",
            "categorySet": _HOSPITAL_CATEGORY,
            "lat": lat,
            "lon": lon,
            "radius": radius_m,
            "limit": limit,
            "language": language,
        },
    )

    results: list[dict[str, Any]] = []
    seen: set[tuple[str, float, float]] = set()
    for item in data.get("results") or []:
        poi = item.get("poi") or {}
        position = item.get("position") or {}
        if position.get("lat") is None or position.get("lon") is None:
            continue
        hospital_lat, hospital_lon = float(position["lat"]), float(position["lon"])
        name = (poi.get("name") or "Hospital").strip()
        identity = (name.casefold(), round(hospital_lat, 5), round(hospital_lon, 5))
        if identity in seen:
            continue
        seen.add(identity)

        categories = poi.get("categories") or []
        classifications = poi.get("classifications") or []
        labels = [str(value).casefold() for value in categories]
        labels.extend(
            str(label.get("name", "")).casefold()
            for classification in classifications
            for label in classification.get("names", [])
        )
        address = item.get("address") or {}
        distance = item.get("dist")
        if distance is None:
            distance = haversine_km((lat, lon), (hospital_lat, hospital_lon)) * 1000

        results.append(
            {
                "id": item.get("id", ""),
                "name": name,
                "name_ar": "",
                "address": address.get("freeformAddress", ""),
                "phone": poi.get("phone", ""),
                "website": poi.get("url", ""),
                "emergency": any("emergency" in label for label in labels),
                "lat": hospital_lat,
                "lon": hospital_lon,
                "distance_km": round(float(distance) / 1000, 2),
            }
        )

    return sorted(results, key=lambda result: result["distance_km"])[:limit]
