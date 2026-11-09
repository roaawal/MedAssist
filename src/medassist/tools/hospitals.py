"""Nearby hospital discovery via OpenStreetMap (Nominatim + Overpass).

Prototype only: respect the OSM usage policies (low volume, identifying User-Agent).
For production on Azure, switch to Azure Maps Search (POI category "HOSPITAL").
"""
from __future__ import annotations

import math

import requests

HEADERS = {"User-Agent": "MedAssist-prototype/0.1"}
NOMINATIM = "https://nominatim.openstreetmap.org/search"
OVERPASS = "https://overpass-api.de/api/interpreter"


def geocode(place: str) -> tuple[float, float] | None:
    r = requests.get(NOMINATIM, params={"q": place, "format": "json", "limit": 1}, headers=HEADERS, timeout=15)
    r.raise_for_status()
    data = r.json()
    return (float(data[0]["lat"]), float(data[0]["lon"])) if data else None


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def nearby_hospitals(lat: float, lon: float, radius_m: int = 5000, limit: int = 15) -> list[dict]:
    query = f"""
    [out:json][timeout:25];
    (node["amenity"="hospital"](around:{radius_m},{lat},{lon});
     way["amenity"="hospital"](around:{radius_m},{lat},{lon}););
    out center tags;
    """
    r = requests.post(OVERPASS, data={"data": query}, headers=HEADERS, timeout=30)
    r.raise_for_status()
    results = []
    for el in r.json().get("elements", []):
        tags = el.get("tags", {})
        plat = el.get("lat") or el.get("center", {}).get("lat")
        plon = el.get("lon") or el.get("center", {}).get("lon")
        if plat is None or plon is None:
            continue
        results.append(
            {
                "name": tags.get("name:en") or tags.get("name") or "Unnamed hospital",
                "name_ar": tags.get("name:ar", ""),
                "phone": tags.get("phone") or tags.get("contact:phone", ""),
                "emergency": tags.get("emergency", ""),
                "lat": plat,
                "lon": plon,
                "distance_km": round(haversine_km((lat, lon), (plat, plon)), 2),
            }
        )
    return sorted(results, key=lambda x: x["distance_km"])[:limit]
