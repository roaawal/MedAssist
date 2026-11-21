"""Clickable, patient-reported RA joint maps using anatomical line art."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


_INK = "#32455B"
_TENDER = "#2878B5"
_SWOLLEN = "#E08A24"
_BOTH = "#8B55A1"
_ASSETS = Path(__file__).parent / "assets" / "joint_map"


def _fill(statuses: list[str]) -> str:
    if "tender" in statuses and "swollen" in statuses:
        return _BOTH
    if "tender" in statuses:
        return _TENDER
    if "swollen" in statuses:
        return _SWOLLEN
    return "#FFFFFF"


def _marker(draw: ImageDraw.ImageDraw, point: tuple[int, int], site: str,
            marks: dict[str, list[str]], points: dict[str, tuple[int, int]], radius: int = 10) -> None:
    x, y = point
    draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                 fill=_fill(marks.get(site, [])), outline=_INK, width=3)
    points[site] = point


def _asset(name: str) -> Image.Image:
    return Image.open(_ASSETS / name).convert("RGB")


def _scale_point(point: tuple[int, int], scale: float, offset: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    return round(point[0] * scale) + offset[0], round(point[1] * scale) + offset[1]


def body_map(marks: dict[str, list[str]], lang: str = "en") -> tuple[Image.Image, dict[str, tuple[int, int]]]:
    """Return a front-view body diagram and clickable large-joint locations."""
    source = _asset("body.jpeg").crop((8, 8, 728, 1388))
    scale = min(350 / source.width, 650 / source.height)
    body = source.resize((round(source.width * scale), round(source.height * scale)), Image.Resampling.LANCZOS)
    image = Image.new("RGB", (360, 690), "white")
    offset = ((image.width - body.width) // 2, 30)
    image.paste(body, offset)
    draw = ImageDraw.Draw(image)

    # Coordinates follow the supplied front-view outline; screen-left is the patient's right.
    source_sites = {
        "shoulder_right": (250, 260), "elbow_right": (196, 500), "wrist_right": (100, 700),
        "hip_right": (300, 770), "knee_right": (285, 1000), "ankle_right": (270, 1290),
        "shoulder_left": (480, 260), "elbow_left": (560, 500), "wrist_left": (635, 700),
        "hip_left": (435, 770), "knee_left": (450, 1000), "ankle_left": (460, 1290),
    }
    points: dict[str, tuple[int, int]] = {}
    for site, source_point in source_sites.items():
        _marker(draw, _scale_point(source_point, scale, offset), site, marks, points, radius=12)
    return image, points


def hand_map(marks: dict[str, list[str]], lang: str = "en") -> tuple[Image.Image, dict[str, tuple[int, int]]]:
    """Return paired dorsal hand drawings with MCP, PIP and thumb IP locations."""
    source = _asset("hand.jpeg")
    hand_w = 194
    scale = hand_w / source.width
    hand_h = round(source.height * scale)
    image = Image.new("RGB", (420, hand_h + 72), "white")
    points: dict[str, tuple[int, int]] = {}
    right = source.resize((hand_w, hand_h), Image.Resampling.LANCZOS)
    placements = [("right", 10, right), ("left", 216, ImageOps.mirror(right))]
    # MCP 1 is the thumb; digits 2–5 run from index finger to little finger.
    sites = {
        "mcp_1": (205, 590), "thumb_ip": (150, 445),
        "mcp_2": (300, 565), "pip_2": (310, 330),
        "mcp_3": (400, 570), "pip_3": (400, 320),
        "mcp_4": (485, 575), "pip_4": (480, 360),
        "mcp_5": (545, 585), "pip_5": (540, 445),
    }
    for side, x, hand in placements:
        y = 44
        image.paste(hand, (x, y))
        hand_draw = ImageDraw.Draw(image)
        for key, source_point in sites.items():
            if key == "thumb_ip":
                site = f"hand_{side}_thumb_ip"
            else:
                group, digit = key.split("_")
                site = f"hand_{side}_{group}_{digit}"
            point = _scale_point(source_point, scale, (x, y))
            if side == "left":
                point = (x + hand_w - (point[0] - x), point[1])
            _marker(hand_draw, point, site, marks, points, radius=11)
    return image, points


def foot_map(marks: dict[str, list[str]], lang: str = "en") -> tuple[Image.Image, dict[str, tuple[int, int]]]:
    """Return paired dorsal foot drawings with second-to-fifth MTP locations."""
    source_feet = {
        "right": Image.open(_ASSETS / "right_foot.png").convert("RGBA"),
        "left": Image.open(_ASSETS / "left_foot.png").convert("RGBA"),
    }
    scale = 380 / max(foot.height for foot in source_feet.values())
    resized_feet = {
        side: foot.resize((round(foot.width * scale), round(foot.height * scale)), Image.Resampling.LANCZOS)
        for side, foot in source_feet.items()
    }
    offsets = {"right": (38, 38), "left": (216, 38)}
    image = Image.new("RGBA", (390, 430), (255, 255, 255, 0))
    for side, foot in resized_feet.items():
        image.alpha_composite(foot, offsets[side])
    draw = ImageDraw.Draw(image)

    # Each transparent asset is shown separately; digits run from the great toe outward.
    # Coordinates are in the cropped generated-asset pixel space.
    source_sites = {
        "right": {1: (350, 1015), 2: (285, 1015), 3: (210, 1015), 4: (130, 1015), 5: (45, 1015)},
        "left": {1: (70, 1015), 2: (145, 1015), 3: (220, 1015), 4: (295, 1015), 5: (375, 1015)},
    }
    points: dict[str, tuple[int, int]] = {}
    for side, side_sites in source_sites.items():
        for digit, source_point in side_sites.items():
            point = _scale_point(source_point, scale, offsets[side])
            _marker(draw, point, f"foot_{side}_mtp_{digit}", marks, points, radius=11)
    return image, points


# Labels are shown as page text around each picture (map_labels), not drawn into it: Pillow's built-in font has no
# Arabic letters and this Pillow has no Arabic text shaping, so drawn Arabic came out as empty boxes.
_LABELS = {
    "body": {"en": ("Your right", "Your left", ""), "ar": ("يمينك", "يسارك", "")},
    "hands": {"en": ("Right hand", "Left hand", "MCP · PIP · Thumb IP"),
              "ar": ("اليد اليمنى", "اليد اليسرى", "MCP · PIP · مفصل الإبهام")},
    "feet": {"en": ("Your right", "Your left", "MTP (toe joints)"), "ar": ("يمينك", "يسارك", "MTP (مفاصل أصابع القدم)")},
}


def map_labels(region: str, lang: str = "en") -> tuple[str, str, str]:
    """(label over the left of the picture, over the right, under it) for body | hands | feet.
    Screen-left is the patient's right in every picture."""
    return _LABELS[region]["ar" if lang.startswith("ar") else "en"]


def joint_label(site: str, lang: str = "en") -> str:
    """Human-readable name for a joint-map location."""
    parts = site.split("_")
    side = parts[1] if len(parts) > 1 else ""
    side_label = (("right" if side == "right" else "left") if lang == "en"
                  else ("اليمنى" if side == "right" else "اليسرى"))
    if parts[0] in {"shoulder", "elbow", "wrist", "hip", "knee", "ankle"}:
        name = {"shoulder": "shoulder", "elbow": "elbow", "wrist": "wrist", "hip": "hip", "knee": "knee", "ankle": "ankle"}[parts[0]]
        ar = {"shoulder": "الكتف", "elbow": "الكوع", "wrist": "الرسغ", "hip": "الورك", "knee": "الركبة", "ankle": "الكاحل"}[parts[0]]
        return f"{side_label} {name}" if lang == "en" else f"{ar} {side_label}"
    if parts[0] == "hand":
        group = parts[2]
        digit = parts[3] if len(parts) > 3 else ""
        name = f"{side_label} hand {group.upper()} {digit}".strip()
        if group == "thumb":
            ar_name = "المفصل الطرفي للإبهام"
        else:
            ar_group = {"mcp": "مفصل قاعدة الإصبع", "pip": "مفصل الإصبع الأوسط"}.get(group, group)
            ar_name = f"{ar_group} {digit}"  # the digit tells the fingers apart (1 = thumb … 5 = little finger)
        return name if lang == "en" else f"{ar_name} في اليد {side_label}"
    if parts[0] == "foot":
        digit = parts[-1]
        toe = " (big toe)" if digit == "1" else ""
        ar_toe = " (إصبع القدم الكبير)" if digit == "1" else ""
        return (f"{side_label} foot MTP {digit}{toe}" if lang == "en"
                else f"مفصل مشط القدم {digit}{ar_toe} في القدم {side_label}")
    return site
