# Evaluation protocol

Use a held-out collection of physically distinct cards. Keep alternate scans, lighting conditions, and revisions of each physical card in the same split. The demo generator splits by rendered scan seed and reuses two artwork sources across its splits. Use it to exercise the pipeline.

## Localisation

Evaluate the best checkpoint with `python train.py eval-yolo DATA/data.yaml --weights CHECKPOINT.pt`. Ultralytics reports mAP at IoU 0.50, mAP over IoU 0.50–0.95, and per-class recall at its selected operating point. The run folder contains the PR plot and confusion matrices. To compare corner-wear recall before and after fine-tuning, use the same untouched test manifest, image size and evaluation settings for both checkpoints.

## Centring

The CNN outputs the left and top fractions of opposing border totals. The remaining shares are their complements. `eval-cnn` reports mean absolute error in percentage points for each axis. Use independently measured margins for ground truth.

## Failure modes

| Capture condition | Likely effect | Review action |
| --- | --- | --- |
| Specular glare | Masks faint scratches or resembles whitening | Compare against a second capture taken with diffuse light |
| Low light | Weakens print edges and marks | Capture again at a consistent exposure |
| Borderless art or busy backgrounds | Can produce a wrong print boundary or card outline | Use a tightly cropped scan and enter measured shares |
| Card sleeves and top loaders | Reflections and holder boundaries can confuse rectification | Crop to the card and check the annotated image |
