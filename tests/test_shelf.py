"""Additional unit tests for shelf.detect and shelf.restock edge cases."""
import json
from pathlib import Path

import pytest

from shelf import CLASSES, detect, restock

DATA = Path(__file__).resolve().parents[1] / "data" / "shelves"


def test_restock_score_threshold_and_half_open_bounds():
    plan = {
        "img1.jpg": {
            "location": "Aisle 2, bay 3",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 110,
                    "sections": [
                        {"x1": 0, "x2": 300, "product": "Tea"},
                        {"x1": 300, "x2": 640, "product": "Soap"},
                    ],
                },
                {
                    "shelf": 2,
                    "y1": 110,
                    "y2": 210,
                    "sections": [{"x1": 0, "x2": 640, "product": "Cereal"}],
                },
            ],
        }
    }
    dets = {
        "img1.jpg": [
            # Exact score 0.5 counts; 0.499 is ignored
            {"label": "gap", "box": [10, 20, 50, 100], "score": 0.5},
            {"label": "gap", "box": [60, 20, 100, 100], "score": 0.499},
            # Centre x == 300 belongs to Soap [300, 640), not Tea [0, 300)
            {"label": "gap", "box": [280, 20, 320, 100], "score": 0.9},
            # Centre y == 110 belongs to shelf 2 [110, 210), not shelf 1 [10, 110)
            {"label": "gap", "box": [100, 60, 160, 160], "score": 0.8},
            # Non-gap objects are ignored even with high score
            {"label": "Tea", "box": [120, 20, 166, 86], "score": 0.99},
        ]
    }
    assert restock(dets, plan) == [
        "Aisle 2, bay 3, shelf 1: 1 gap, restock Tea",
        "Aisle 2, bay 3, shelf 1: 1 gap, restock Soap",
        "Aisle 2, bay 3, shelf 2: 1 gap, restock Cereal",
    ]


def test_restock_handles_missing_image_and_preserves_order():
    plan = {
        "b.jpg": {
            "location": "Aisle 1, bay 2",
            "shelves": [
                {"shelf": 2, "y1": 120, "y2": 220, "sections": [{"x1": 0, "x2": 640, "product": "Juice"}]},
                {"shelf": 1, "y1": 10, "y2": 110, "sections": [{"x1": 0, "x2": 640, "product": "Noodles"}]},
            ],
        },
        "a.jpg": {
            "location": "Aisle 1, bay 1",
            "shelves": [
                {"shelf": 1, "y1": 10, "y2": 110, "sections": [{"x1": 0, "x2": 640, "product": "Soap"}]},
            ],
        },
    }
    dets = {
        "b.jpg": [
            {"label": "gap", "box": [20, 140, 54, 218], "score": 0.8},
            {"label": "gap", "box": [20, 20, 80, 80], "score": 0.8},
            {"label": "gap", "box": [100, 20, 160, 80], "score": 0.8},
        ]
    }
    # Shelf 1 must appear before shelf 2; missing "a.jpg" produces no lines.
    assert restock(dets, plan) == [
        "Aisle 1, bay 2, shelf 1: 2 gaps, restock Noodles",
        "Aisle 1, bay 2, shelf 2: 1 gap, restock Juice",
    ]


def test_restock_matches_ground_truth_restock_txt():
    if not (DATA / "labels.json").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")
    labels = json.loads((DATA / "labels.json").read_text())
    plan = json.loads((DATA / "planogram.json").read_text())
    expected = (DATA / "restock.txt").read_text().strip().splitlines()
    assert restock(labels, plan) == expected


def test_detect_on_validation_image_valid_boxes():
    val_img = DATA / "images" / "shelf_0251.jpg"
    if not val_img.exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")
    preds = detect(val_img)
    assert len(preds) > 0
    for d in preds:
        x1, y1, x2, y2 = d["box"]
        assert d["label"] in CLASSES
        assert 0 <= x1 < x2 <= 640
        assert 0 <= y1 < y2 <= 480
        assert 0.0 <= d["score"] <= 1.0
