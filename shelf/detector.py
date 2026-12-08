"""Part A: find the packs and the gaps in one shelf photo.

Uses classical computer vision (numpy + Pillow): detects horizontal shelf boards from
the top-board colour profile, estimates per-column shelf-back colour to handle lighting
gradients and shadows, segments foreground packs, classifies by size and lighting-normalized
RGB, and infers empty-facing gaps from empty shelf spans.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]

_PACK_SPECS = {
    "Biscuits": (72, 46, np.array([235, 130, 40], dtype=np.float32)),
    "Cereal": (56, 84, np.array([232, 175, 41], dtype=np.float32)),
    "Juice": (34, 78, np.array([75, 165, 92], dtype=np.float32)),
    "Soap": (46, 32, np.array([150, 192, 232], dtype=np.float32)),
    "Noodles": (60, 58, np.array([210, 75, 46], dtype=np.float32)),
    "Tea": (46, 66, np.array([105, 60, 111], dtype=np.float32)),
}
_PACK_CHROMA = {k: v[2] / (v[2].sum() + 1e-6) for k, v in _PACK_SPECS.items()}


def _find_shelves(arr: np.ndarray) -> list[tuple[int, int]]:
    """Find (y1, y2) shelf intervals by detecting horizontal shelf boards."""
    h, _, _ = arr.shape
    # Top 5 rows are always the top board; per-column median handles lighting gradients and shadows.
    board_x = np.median(arr[0:5, :, :], axis=0)
    dist_to_board = np.linalg.norm(arr - board_x[None, :, :], axis=2)
    # 70th percentile ignores 2-3 price tags sitting on a board row.
    is_board = np.percentile(dist_to_board, 70, axis=1) < 16.0

    boards: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for y in range(h):
        if is_board[y] and not in_run:
            in_run = True
            start = y
        elif not is_board[y] and in_run:
            in_run = False
            if y - start >= 5:
                boards.append((start, y))
    if in_run and h - start >= 5:
        boards.append((start, h))

    return [
        (boards[i][1], boards[i + 1][0])
        for i in range(len(boards) - 1)
        if boards[i + 1][0] - boards[i][1] >= 40
    ]


def _classify_pack(patch: np.ndarray, w: int, h: int) -> tuple[str, float]:
    """Classify a pack crop using dimensions and lighting-normalized RGB chroma."""
    mean_rgb = patch.mean(axis=(0, 1))
    chroma = mean_rgb / (mean_rgb.sum() + 1e-6)
    best_cls = "Biscuits"
    best_dist = float("inf")
    for cls, (pw, ph, _) in _PACK_SPECS.items():
        size_dist = abs(w - pw) / 12.0 + abs(h - ph) / 12.0
        col_dist = float(np.linalg.norm(chroma - _PACK_CHROMA[cls])) * 15.0
        dist = size_dist + col_dist
        if dist < best_dist:
            best_dist = dist
            best_cls = cls
    score = float(np.clip(1.0 - best_dist / 10.0, 0.55, 0.99))
    return best_cls, score


def detect(image_path: str | Path) -> list[dict]:
    """Every pack and every gap in one shelf photo (a 640x480 JPEG like those in data/shelves/images).

    Return one dict per object:
        {"label": str, "box": [x1, y1, x2, y2], "score": float}
    - label: one of CLASSES. "gap" means one empty facing: the space where one pack should stand.
      Two empty facings side by side are two gaps, each with its own box.
    - box: in pixels, x1 < x2 and y1 < y2, with (0, 0) the top-left corner of the photo.
    - score: your confidence from 0 to 1. Boxes with score >= 0.5 are the ones you "found": only they count for
      the gap counts and the restock list. Lower scores still count for mAP, so you may return them too.
    """
    arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    _, w_img, _ = arr.shape
    detections: list[dict] = []

    for y1, y2 in _find_shelves(arr):
        strip_y1 = min(y2 - 1, y1 + 3)
        strip_y2 = min(y2, y1 + 10)
        if strip_y2 <= strip_y1:
            continue
        back_x = np.median(arr[strip_y1:strip_y2, :, :], axis=0)

        # Inspect [y1+2, y2-7] to avoid top shadow line and bottom price tags.
        fy1 = y1 + 2
        fy2 = max(fy1 + 1, y2 - 7)
        fg = np.linalg.norm(arr[fy1:fy2, :, :] - back_x[None, :, :], axis=2) > 24.0
        is_pack_col = fg.sum(axis=0) >= 8

        segs: list[tuple[int, int]] = []
        in_seg = False
        sx = 0
        for x in range(w_img):
            if is_pack_col[x] and not in_seg:
                in_seg = True
                sx = x
            elif not is_pack_col[x] and in_seg:
                in_seg = False
                if x - sx >= 18:
                    segs.append((sx, x))
        if in_seg and w_img - sx >= 18:
            segs.append((sx, w_img))

        packs_on_shelf: list[tuple[str, int, int, int, int, float]] = []
        for x1, x2 in segs:
            row_fg = fg[:, x1:x2].sum(axis=1) >= max(4, (x2 - x1) // 4)
            ys = np.where(row_fg)[0]
            if len(ys) == 0:
                continue
            py1 = fy1 + int(ys[0])
            py2 = y2
            pw, ph = x2 - x1, py2 - py1
            if ph < 20 or pw <= 0:
                continue
            patch = arr[py1:max(py1 + 1, py2 - 6), x1:x2, :]
            cls, score = _classify_pack(patch, pw, ph)
            packs_on_shelf.append((cls, x1, py1, x2, py2, score))
            detections.append({
                "label": cls,
                "box": [float(x1), float(py1), float(x2), float(py2)],
                "score": score,
            })

        if not packs_on_shelf:
            continue

        inter_gaps = [
            packs_on_shelf[i + 1][1] - packs_on_shelf[i][3]
            for i in range(len(packs_on_shelf) - 1)
        ]
        small_gaps = [g for g in inter_gaps if 3 <= g <= 28]
        s_est = float(np.median(small_gaps)) if small_gaps else 12.0

        spans = [(0, packs_on_shelf[0][1], None, packs_on_shelf[0][0])]
        for i in range(len(packs_on_shelf) - 1):
            spans.append((
                packs_on_shelf[i][3],
                packs_on_shelf[i + 1][1],
                packs_on_shelf[i][0],
                packs_on_shelf[i + 1][0],
            ))
        spans.append((packs_on_shelf[-1][3], w_img, packs_on_shelf[-1][0], None))

        for gx1, gx2, left_cls, right_cls in spans:
            span_w = gx2 - gx1
            ref_cls = left_cls or right_cls
            nw, nh, _ = _PACK_SPECS[ref_cls]
            if span_w < nw + 1.2 * s_est:
                continue
            n_gaps = max(1, int(round((span_w - s_est) / (nw + s_est))))
            step = (span_w - n_gaps * nw) / (n_gaps + 1)
            for k in range(n_gaps):
                bx1 = max(0.0, gx1 + step * (k + 1) + nw * k)
                bx2 = min(float(w_img), bx1 + nw)
                by1 = float(max(0, y2 - nh))
                by2 = float(y2)
                if bx1 < bx2 and by1 < by2:
                    detections.append({
                        "label": "gap",
                        "box": [bx1, by1, bx2, by2],
                        "score": 0.85,
                    })

    return detections
