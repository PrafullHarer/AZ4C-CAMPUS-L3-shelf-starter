"""Run detect() and restock() on a few shelf photos and print the restock list."""
import json
import sys
from pathlib import Path

from shelf import detect, restock

DATA = Path("data/shelves")
DEFAULT_PHOTOS = [f"shelf_{i:04d}.jpg" for i in range(251, 256)]


def main() -> None:
    names = sys.argv[1:] or DEFAULT_PHOTOS
    plan = json.loads((DATA / "planogram.json").read_text())
    sub_plan = {n: plan[n] for n in names}
    dets = {n: detect(DATA / "images" / n) for n in names}
    for line in restock(dets, sub_plan):
        print(line)


if __name__ == "__main__":
    main()
