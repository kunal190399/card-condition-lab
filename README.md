# Card Condition Lab

Inspect trading cards for surface scratches, edge whitening and corner wear. The Streamlit workbench rectifies an uploaded scan, marks candidate defects, estimates two centring ratios and captures corrections for retraining.

![Card Condition Lab showing annotated damage and measured centring on a Whirlpool demo card](docs/condition-inspection.jpg)

![Expert review form showing a corrected centring share and saved reviewer note](docs/condition-review.jpg)

## Run the demo

Use Python 3.12. The bundled fictional scans run on CPU through an OpenCV baseline. A known card design and conspicuous synthetic marks make the baseline a quick way to check the workflow.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Choose a sample or upload a portrait card scan. The **Expert review** tab lets you add, remove and relabel rectangular boxes, enter the left and top margin shares, and save a note. **Review history** lists the stored revisions and exports their metadata as JSON. The SQLite store at `data/reviews.sqlite3` keeps the rectified image with each revision.

## Train and evaluate

```sh
python -m pip install -r requirements-ml.txt
python train.py generate data/synthetic --count 240
python train.py train-yolo data/synthetic/data.yaml --weights yolov8n.pt --epochs 40
python train.py eval-yolo data/synthetic/data.yaml --weights runs/defects/weights/best.pt
python train.py train-cnn data/synthetic --weights runs/centring.pt
python train.py eval-cnn data/synthetic --weights runs/centring.pt
CARD_YOLO_WEIGHTS=runs/defects/weights/best.pt CARD_CENTRING_WEIGHTS=runs/centring.pt streamlit run app.py
```

The detector uses class IDs `0` surface scratch, `1` edge whitening and `2` corner wear. The PyTorch CNN uses a rectified image and two margin shares. To feed expert corrections back into training, export the latest revision for each distinct image and run the same training commands with the reviewed dataset. For continued training, pass an existing YOLO checkpoint as `--weights` and a centring checkpoint as `--init`.

```sh
python train.py export-reviews data/reviews.sqlite3 data/reviewed
python -m pip install pytest
python -m pytest -q
```

The screenshots use the OpenCV demo. The supplied portfolio figures require the original trained models, labels and held-out cards to reproduce. See the [evaluation protocol](docs/evaluation.md) for metric definitions and glare, low-light and borderless-card failure modes. Original artwork sources and font notices are in [asset credits](assets/ATTRIBUTION.md).
