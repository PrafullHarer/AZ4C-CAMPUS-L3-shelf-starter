# Research note (one page)

## 1. The question

Which way of finding packs and gaps in Nimbus Mart's shelf photos should we use, and does it work?

## 2. What I compared

| | Option A: Classical CV (numpy + Pillow) | Option B: torchvision SSDLite320 MobileNetV3-Large |
| --- | --- | --- |
| How it works (2 lines) | Detects horizontal shelf boards from the top-board colour, estimates per-column shelf-back colour to segment foreground packs, classifies by size and lighting-normalized RGB, and infers gaps from empty spans. | Single-shot object detector with an ImageNet-pretrained MobileNetV3-Large backbone and an 8-class SSDLite head (6 products + gap + background), resized to 320x320. |
| Where it ran (CPU, Colab GPU) | Local CPU | Local CPU |
| Images used to train or tune | 250 (`train.txt`, tuned on sample images) | 250 (`train.txt`, 6 epochs) |
| Images kept aside to check | 50 (`val.txt`, `shelf_0251.jpg`–`shelf_0300.jpg`) | 50 (`val.txt`, `shelf_0251.jpg`–`shelf_0300.jpg`) |
| Time to train or tune | ~15 min manual tuning (0 s training) | 104.1 s (6 epochs on CPU) |
| mAP@0.5 on the kept-aside images | 0.55 | 0.13 |
| Gap count right, per shelf (%) | 85.7% (156/182) | 25.3% (46/182) |
| Time per photo | 18.9 ms | 36.4 ms |
| Licence | NumPy: BSD-3-Clause; Pillow: HPND (MIT-CMU) | PyTorch / torchvision: BSD-3-Clause |

## 3. What I chose and why

I chose **Option A: Classical CV (numpy + Pillow)**. On the 50 held-out validation photos, it achieved **mAP@0.5 of 0.55** and **85.7% per-shelf gap count accuracy** at **18.9 ms per photo** on CPU, outperforming SSDLite320 trained for 6 epochs on CPU (0.13 mAP@0.5, 25.3% gap accuracy), which struggled with small/narrow packs (`Soap`, `Juice`) after 320x320 downscaling. It requires no GPU training, no model weights in the repository, and only lightweight dependencies. Its **BSD-3-Clause / HPND** licences are permissive, meaning Nimbus Mart can deploy it commercially in-store without publishing proprietary code or paying licensing fees.

## 4. mAP in my own words

**IoU (Intersection over Union)** measures how much a predicted box overlaps the ground-truth box (overlap area divided by combined area); **IoU ≥ 0.5** means the prediction counts as a true positive if the class also matches. **Precision** is the fraction of predicted boxes that are correct (`TP / (TP + FP)`), while **recall** is the fraction of all true objects that were found (`TP / (TP + FN)`). Varying the confidence threshold traces a precision–recall curve, whose area gives the **Average Precision (AP)** for one class, and **mAP@0.5** averages AP@0.5 across all 7 classes (`Biscuits`, `Cereal`, `Juice`, `Soap`, `Noodles`, `Tea`, and `gap`).

## 5. One number that shows it works

**mAP@0.5 of 0.55** on 50 held-out validation photos (`val.txt`) not used for tuning, with **gap count right on 85.7% (156/182) of shelves** at **18.9 ms per photo** on CPU.

## 6. What would change on real store photos

In these synthetic photos, the camera is perfectly front-parallel, shelf boards are flat horizontal bands, packs stand upright in a single row without occlusion or rotation, and the shelf back is a uniform colour distinct from every product. Real store photos have perspective tilt, lens distortion, cluttered/textured shelf backs, overlapping or tipped-over packs, specular glare on plastic/glass, and varying pack depths. On real photos, colour-thresholding and fixed width rules would break down, so I would switch to a fine-tuned neural object detector (e.g., Faster R-CNN or YOLOv8n/YOLO11n trained on GPU with perspective/lighting augmentations) paired with homography/row rectification.

## 7. Sources

- Torchvision Object Detection Models (`ssdlite320_mobilenet_v3_large`): https://pytorch.org/vision/stable/models/ssdlite.html
- NumPy Documentation (BSD-3-Clause): https://numpy.org/doc/stable/
- Pillow (PIL Fork) Documentation & Licence: https://pillow.readthedocs.io/en/stable/
- PASCAL VOC / COCO Detection Evaluation Metrics (mAP@0.5): https://cocodataset.org/#detection-eval
