"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations


def restock(detections_by_image: dict[str, list[dict]], planogram: dict[str, dict]) -> list[str]:
    """The restock list for a set of shelf photos.

    detections_by_image: {"shelf_0001.jpg": [what detect() returned for that photo], ...}
    planogram: as in data/shelves/planogram.json:
        {"shelf_0001.jpg": {"location": "Aisle 1, bay 1", "shelves": [
            {"shelf": 1, "y1": 11, "y2": 113, "sections": [{"x1": 0, "x2": 210, "product": "Cereal"}, ...]},
            ...]}}

    Count the gaps: detections with label "gap" and score >= 0.5. A gap belongs to the shelf where
    y1 <= the centre y of its box < y2, and to the section where x1 <= the centre x of its box < x2.
    For every section with at least one gap, write one line:
        "Aisle 1, bay 1, shelf 2: 3 gaps, restock Biscuits"     ("1 gap" when there is only one)
    Lines go photo by photo in planogram order, then shelf 1 (the top) first, then sections left to right.
    """
    lines: list[str] = []
    for image_name, plan in planogram.items():
        location = plan["location"]
        gaps = [
            d for d in detections_by_image.get(image_name, [])
            if d.get("label") == "gap" and d.get("score", 1.0) >= 0.5
        ]
        shelves = sorted(plan["shelves"], key=lambda s: s["shelf"])
        for shelf in shelves:
            y1, y2 = shelf["y1"], shelf["y2"]
            sections = sorted(shelf["sections"], key=lambda sec: sec["x1"])
            for sec in sections:
                x1, x2 = sec["x1"], sec["x2"]
                count = sum(
                    1
                    for g in gaps
                    if y1 <= (g["box"][1] + g["box"][3]) / 2.0 < y2
                    and x1 <= (g["box"][0] + g["box"][2]) / 2.0 < x2
                )
                if count > 0:
                    unit = "gap" if count == 1 else "gaps"
                    lines.append(f"{location}, shelf {shelf['shelf']}: {count} {unit}, restock {sec['product']}")
    return lines
