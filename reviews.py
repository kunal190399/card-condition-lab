"""Store complete review revisions and export reproducible training datasets."""

from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from vision import CLASSES, HEIGHT, WIDTH, Defect

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY,
    created TEXT NOT NULL,
    sample_id TEXT NOT NULL,
    name TEXT NOT NULL,
    png BLOB NOT NULL,
    payload TEXT NOT NULL
);
"""


def save_review(db: Path, name, png, detected, corrected, ratios, note, prediction_ratios=None):
    if not all(0 < value < 1 for value in ratios):
        raise ValueError("Enter centring shares between 1% and 99%.")
    for box in corrected:
        if box.label not in CLASSES or not (0 <= box.x1 < box.x2 <= WIDTH and
                                           0 <= box.y1 < box.y2 <= HEIGHT):
            raise ValueError("Every defect needs a supported type and a valid box within the card.")
    payload = {
        "detected": [asdict(box) for box in detected],
        "corrected": [asdict(box) for box in corrected],
        "ratios": ratios,
        "prediction_ratios": prediction_ratios,
        "note": note,
    }
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db, timeout=12)) as conn, conn:
        conn.execute(SCHEMA)
        result = conn.execute(
            "INSERT INTO reviews (created, sample_id, name, png, payload) VALUES (?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             sha256(png).hexdigest(), name, png, json.dumps(payload)),
        )
        return result.lastrowid


def history(db: Path):
    if not db.exists():
        return []
    with closing(sqlite3.connect(db, timeout=12)) as conn:
        conn.execute(SCHEMA)
        return [
            {"id": rid, "created": created, "name": name, **json.loads(payload)}
            for rid, created, name, payload in conn.execute(
                "SELECT id, created, name, payload FROM reviews ORDER BY id DESC"
            )
        ]


def write_sample(root: Path, split, key, png, boxes, ratios):
    image = Path("images") / split / f"{key}.png"
    label = Path("labels") / split / f"{key}.txt"
    (root / image).parent.mkdir(parents=True, exist_ok=True)
    (root / label).parent.mkdir(parents=True, exist_ok=True)
    (root / image).write_bytes(png)
    lines = []
    for box in boxes:
        coords = ((box.x1 + box.x2) / (2 * WIDTH), (box.y1 + box.y2) / (2 * HEIGHT),
                  (box.x2 - box.x1) / WIDTH, (box.y2 - box.y1) / HEIGHT)
        lines.append(f"{CLASSES.index(box.label)} " + " ".join(f"{v:.6f}" for v in coords))
    (root / label).write_text("\n".join(lines), encoding="utf-8")
    return {"image": image.as_posix(), "split": split, "ratios": list(ratios)}


def finish_dataset(root: Path, records):
    root = root.resolve()
    (root / "centring.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    # JSON string quoting works in YAML for paths and class names.
    config = f"path: {json.dumps(root.as_posix())}\ntrain: images/train\nval: images/val\nnames:\n"
    config += "".join(f"  {i}: {json.dumps(name)}\n" for i, name in enumerate(CLASSES))
    (root / "data.yaml").write_text(config, encoding="utf-8")


def export_reviews(db: Path, root: Path):
    if not db.exists():
        raise ValueError("Save reviews for at least two distinct cards before exporting.")
    with closing(sqlite3.connect(db, timeout=12)) as conn:
        conn.execute(SCHEMA)
        rows = conn.execute(
            """SELECT sample_id, png, payload FROM reviews
               WHERE id IN (SELECT max(id) FROM reviews GROUP BY sample_id) ORDER BY sample_id"""
        ).fetchall()
    if len(rows) < 2:
        raise ValueError("Save reviews for at least two distinct card images before exporting.")
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Choose a new or empty dataset directory.")
    val_count = max(1, len(rows) // 5)
    records = []
    for index, (key, png, payload) in enumerate(rows):
        reviewed = json.loads(payload)
        split = "val" if index < val_count else "train"
        boxes = [Defect(**item) for item in reviewed["corrected"]]
        records.append(write_sample(root, split, key, png, boxes, reviewed["ratios"]))
    finish_dataset(root, records)
    return len(records)
