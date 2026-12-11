"""Streamlit workbench for card condition and reviewer feedback."""

import base64
from pathlib import Path
import html
import json
import os
from threading import Lock

import cv2
import pandas as pd
import streamlit as st

from demo import SAMPLES, sample_scan
from reviews import history, save_review
from vision import CLASSES, HEIGHT, WIDTH, Defect, decode_image, encode_png, inspect_card

ROOT = Path(__file__).resolve().parent
DB = Path(os.environ.get("CARD_REVIEW_DB", ROOT / "data" / "reviews.sqlite3"))
COLORS = ("#ffad78", "#b8a9fc", "#f7da84")
REVIEW_COLUMNS = ["Kind", "X1", "Y1", "X2", "Y2"]

st.set_page_config(page_title="Card Condition Lab", page_icon="▣", layout="wide")


def stylesheet():
    css = (ROOT / "style.css").read_text()
    for token, filename in (("SPACE_FONT", "space-grotesk.ttf"), ("MONO_FONT", "ibm-plex-mono.ttf")):
        data = (ROOT / "assets" / "fonts" / filename).read_bytes()
        css = css.replace(token, base64.b64encode(data).decode())
    return css


@st.cache_resource
def models(detector_path, regressor_path):
    detector = regressor = None
    if detector_path:
        from ultralytics import YOLO
        detector = YOLO(detector_path)
        if tuple(detector.names.get(i) for i in range(len(CLASSES))) != CLASSES:
            raise ValueError("The YOLO checkpoint must use this project's three defect classes.")
    if regressor_path:
        from model import load_centring
        regressor = load_centring(regressor_path)
    return detector, regressor, Lock()


def inspect_display(report, filename, overlays):
    _, data = cv2.imencode(".jpg", report.card, [cv2.IMWRITE_JPEG_QUALITY, 94])
    image = base64.b64encode(data).decode()
    boxes = ""
    if overlays:
        for index, defect in enumerate(report.defects, 1):
            tint = COLORS[CLASSES.index(defect.label)]
            box = (f"left:{defect.x1 / WIDTH * 100}%;top:{defect.y1 / HEIGHT * 100}%;"
                   f"width:{(defect.x2 - defect.x1) / WIDTH * 100}%;"
                   f"height:{(defect.y2 - defect.y1) / HEIGHT * 100}%;--box:{tint}")
            boxes += f'<div class="defect-box" style="{box}" title="{defect.label}"><b>{index:02}</b></div>'
        if report.frame:
            x, y, x2, y2 = report.frame
            bounds = (f"left:{100 * x / WIDTH}%;top:{100 * y / HEIGHT}%;"
                      f"right:{100 * (WIDTH - x2) / WIDTH}%;bottom:{100 * (HEIGHT - y2) / HEIGHT}%")
            boxes = f'<div class="print-box" style="{bounds}"></div>' + boxes
    st.html(f"""
    <div class="scan">
      <div class="scan-heading"><div><h2>Inspection view</h2><div class="meta">{html.escape(filename)}</div></div>
        <span class="view-tag">RECTIFIED FRONT</span></div>
      <div class="scan-stage">
        <div class="stage-topleft"><span class="live-dot"></span> Card aligned</div>
        <div class="card-wrap"><img src="data:image/jpeg;base64,{image}" alt="Perspective-corrected trading card scan">
          {boxes}
        </div>
        <div class="stage-bottomleft"><span class="dash"></span> Print boundary</div>
        <div class="stage-bottomright">{WIDTH} × {HEIGHT} px</div>
      </div>
    </div>
    """)


def show_measurements(report, regressor):
    def axis(title, names, value):
        if value is None:
            return f'<div class="axis"><div class="axis-label">{title}</div><p>Review required</p></div>'
        primary = round(value * 100)
        return f"""
        <div class="axis">
          <div class="axis-label">{title}</div>
          <div class="axis-ratio">{primary}<i>/</i>{100 - primary}</div>
          <div class="ratio-bar"><b style="width:{primary}%"></b></div>
          <div class="axis-label axis-feet"><span>{names[0]}</span><span>{names[1]}</span></div>
        </div>"""

    left, top = report.ratios or (None, None)
    centring = "Centring CNN" if regressor else "OpenCV"
    st.html(f"""
      <div class="panel centring">
        <div class="panel-head"><h2>Print centring</h2><span class="view-tag">{centring}</span></div>
        {axis("Horizontal", ("LEFT", "RIGHT"), left)}
        {axis("Vertical", ("TOP", "BOTTOM"), top)}
      </div>""")
    lines = []
    for idx, defect in enumerate(report.defects, 1):
        tint = COLORS[CLASSES.index(defect.label)]
        score = f"{defect.confidence:.0%}" if defect.confidence is not None else "Review"
        lines.append(f'''
        <div class="defect"><span class="mark" style="--mark:{tint}">{idx:02}</span>
          <strong>{defect.label}</strong><span class="defect-status">{score}</span></div>
        ''')
    st.html(f"""
    <div class="panel findings">
      <div class="panel-head"><h2>Detected wear</h2><span class="count">{len(lines)}</span></div>
      {''.join(lines) if lines else '<p class="empty">No candidate marks on this scan.</p>'}
    </div>""")


def review_form(report, filename, test_id):
    st.html('<div class="review-intro"><h2>Expert review</h2><p>Correct the defect boxes and confirm the centring shares before saving this card for retraining.</p></div>')
    left, top = report.ratios or (.5, .5)
    rows = [[d.label, d.x1, d.y1, d.x2, d.y2] for d in report.defects]
    frame = pd.DataFrame(rows, columns=REVIEW_COLUMNS).astype(
        {"Kind": "string", **{col: "int64" for col in REVIEW_COLUMNS[1:]}}
    )
    with st.form(f"review-{test_id}"):
        mode = st.columns(2)
        corrected_left = mode[0].number_input("Left margin share (%)", 1, 99, round(left * 100))
        corrected_top = mode[1].number_input("Top margin share (%)", 1, 99, round(top * 100))
        st.caption(f"Box coordinates use the {WIDTH} × {HEIGHT} px rectified card. Add or remove rows to correct detections.")
        updated = st.data_editor(
            frame, hide_index=True, num_rows="dynamic", width="stretch",
            column_config={
                "Kind": st.column_config.SelectboxColumn("Kind", options=list(CLASSES), required=True),
                **{col: st.column_config.NumberColumn(col, min_value=0,
                                                      max_value=WIDTH if col.startswith("X") else HEIGHT,
                                                      step=1, required=True)
                   for col in REVIEW_COLUMNS[1:]},
            },
        )
        note = st.text_area("Reviewer notes", max_chars=500, placeholder="Record glare, a missed defect, or a corrected box.")
        submitted = st.form_submit_button("Save expert review", type="primary")
    if submitted:
        try:
            corrections = [Defect(label, *(int(value) for value in coords))
                           for label, *coords in updated.itertuples(index=False, name=None)]
            review_id = save_review(
                DB, filename, encode_png(report.card), report.defects, corrections,
                (corrected_left / 100, corrected_top / 100), note.strip(), report.ratios,
            )
        except (TypeError, ValueError) as error:
            st.error(str(error))
        else:
            st.success(f"Review saved · #{review_id:03d}")


st.html(f"<style>{stylesheet()}</style>")
st.html("""
<header class="brand">
  <div class="identity"><span class="emblem" aria-hidden="true"></span><span>Card Condition Lab</span></div>
  
</header>
""")
st.html("""
<section class="hero">
  <div><h1>Inspect a card.</h1>
  <p>Localise surface wear and measure print alignment on a rectified scan.</p></div>
</section>
""")
inspection, review, ledger = st.tabs(["Inspection", "Expert review", "Review history"])

with inspection:
    source, options = st.columns([1.85, 1.15], vertical_alignment="bottom")
    with source:
        pick = st.selectbox("Sample scan", SAMPLES, format_func=lambda s: f"{s.title} · {s.file}")
    with options, st.expander("Upload a scan"):
        upload = st.file_uploader("Card image", type=["png", "jpg", "jpeg", "webp"])
        cropped = st.checkbox("Image is already cropped to card edges")
    detector_path = os.environ.get("CARD_YOLO_WEIGHTS")
    regressor_path = os.environ.get("CARD_CENTRING_WEIGHTS")
    try:
        detector, regressor, lock = models(detector_path, regressor_path)
        if upload:
            filename = upload.name
            image = decode_image(upload.getvalue())
        else:
            filename = pick.file
            image = sample_scan(pick)
        with lock:
            report = inspect_card(image, cropped=bool(upload and cropped), detector=detector, regressor=regressor)
    except (ValueError, ImportError, OSError, RuntimeError, KeyError) as error:
        st.error(str(error))
        st.stop()

    left, right = st.columns([1.85, 1.15], gap="large")
    with left:
        overlay_slot = st.container()
        st.session_state.setdefault("overlay", True)
        controls = st.columns([1, 1])
        with controls[0]:
            overlays = st.toggle("Show annotations", key="overlay")
        with controls[1]:
            st.download_button("Download rectified scan", encode_png(report.card), file_name=filename.rsplit(".", 1)[0] + "-rectified.png",
                               mime="image/png")
        with overlay_slot:
            inspect_display(report, filename, overlays)
    with right:
        show_measurements(report, regressor)
        mode = "YOLOv8 checkpoint" if detector else "OpenCV demo"
        detail = "Model detections are ready for expert review." if detector else "The demo baseline detects marks on the included synthetic scans."
        st.html(f'<div class="baseline"><span class="live-dot"></span><div><strong>{mode}</strong><br>{detail}</div></div>')
        for warning in report.warnings:
            st.warning(warning)

with review:
    from hashlib import sha256
    review_form(report, filename, sha256(encode_png(report.card)).hexdigest()[:16])

with ledger:
    st.html('<div class="review-intro"><h2>Review history</h2><p>Each revision includes the model output, corrected annotations and reviewer notes.</p></div>')
    entries = history(DB)
    if not entries:
        st.info("No reviews yet. Open Expert review to record the first one.")
    else:
        st.dataframe([{"Review": record["id"], "Scan": record["name"], "Defects": len(record["corrected"]),
                       "Left (%)": int(record["ratios"][0] * 100), "Top (%)": int(record["ratios"][1] * 100),
                       "UTC": record["created"], "Notes": record["note"]} for record in entries],
                     hide_index=True, width="stretch")
        st.download_button("Export review history", json.dumps(entries, indent=2),
                           file_name="reviews.json", mime="application/json")
