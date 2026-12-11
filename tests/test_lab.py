import json
from pathlib import Path

import numpy as np
import pytest

from demo import SAMPLES, sample_scan
from reviews import export_reviews, history, save_review
from vision import CLASSES, Defect, decode_image, encode_png, inspect_card


def test_demo_infers_boxes_and_margin_shares():
    scan = sample_scan(SAMPLES[0])
    report = inspect_card(decode_image(encode_png(scan)))
    assert [box.label for box in report.defects] == list(CLASSES)
    assert report.ratios == pytest.approx((33 / 58, 25 / 51), abs=.02)
    assert report.frame is not None
    assert report.card.shape == (590, 420, 3)


def test_blank_crop_and_bad_upload():
    with pytest.raises(ValueError, match="opened"):
        decode_image(b"not a scan")
    report = inspect_card(np.zeros((400, 280, 3), np.uint8), cropped=True)
    assert report.ratios is None
    assert report.defects == []
    assert any("Low light" in text for text in report.warnings)


def test_latest_expert_revision_exports_without_duplicates(tmp_path: Path):
    db = tmp_path / "reviews.sqlite3"
    for sample in SAMPLES:
        report = inspect_card(sample_scan(sample))
        png = encode_png(report.card)
        save_review(db, sample.file, png, report.defects, report.defects, report.ratios, "Initial")
        save_review(db, sample.file, png, report.defects, [], (.53, .48), "Corrected")
    assert len(history(db)) == 4
    output = tmp_path / "reviewed"
    assert export_reviews(db, output) == 2
    samples = json.loads((output / "centring.json").read_text())
    assert {row["split"] for row in samples} == {"train", "val"}
    assert all(row["ratios"] == [.53, .48] for row in samples)
    assert all(path.stat().st_size == 0 for path in output.glob("labels/*/*.txt"))
    with pytest.raises(ValueError, match="valid box"):
        save_review(db, "bad.png", png, [], [Defect(CLASSES[0], 50, 1, 5, 3)], (.5, .5), "")
