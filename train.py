"""Generate card data, train and evaluate checkpoints, or export reviews."""

import argparse
import json
from pathlib import Path

from demo import make_card
from reviews import export_reviews, finish_dataset, write_sample
from vision import CLASSES, encode_png


def generate(root: Path, count: int):
    if count < 10:
        raise ValueError("Generate at least 10 examples to create both splits.")
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Choose a new or empty dataset directory.")
    records = []
    for seed in range(count):
        card, boxes, ratios = make_card(seed)
        records.append(write_sample(root, "val" if seed % 5 == 4 else "train",
                                    f"scan-{seed:05d}", encode_png(card), boxes, ratios))
    finish_dataset(root, records)


def cnn(args):
    import cv2
    import torch
    from torch.utils.data import DataLoader, Dataset
    from model import CentringCNN, input_tensor, load_centring

    class Scans(Dataset):
        def __init__(self, split):
            self.entries = [record for record in records if record["split"] == split]

        def __len__(self):
            return len(self.entries)

        def __getitem__(self, index):
            record = self.entries[index]
            image = cv2.imread(str(args.dataset / record["image"]))
            if image is None:
                raise ValueError(f"Missing centring image: {record['image']}")
            return input_tensor(image), torch.tensor(record["ratios"], dtype=torch.float32)

    torch.manual_seed(81)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    records = json.loads((args.dataset / "centring.json").read_text())
    val = DataLoader(Scans("val"), batch_size=32)
    if not len(val):
        raise ValueError("Centring evaluation needs a nonempty val split.")

    def evaluate(model):
        error = torch.zeros(2)
        with torch.no_grad():
            for images, expected in val:
                error += (model(images) - expected).abs().sum(dim=0)
        return (error / len(val.dataset) * 100).tolist()

    if args.action == "eval-cnn":
        model = load_centring(args.weights)
    else:
        model = load_centring(args.init) if args.init else CentringCNN()
        train = DataLoader(Scans("train"), batch_size=24, shuffle=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        loss = torch.nn.SmoothL1Loss(beta=.08)
        best_error = float("inf")
        args.weights.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, args.epochs + 1):
            model.train()
            for images, expected in train:
                optimizer.zero_grad()
                loss(model(images), expected).backward()
                optimizer.step()
            model.eval()
            left, top = evaluate(model)
            print(f"Epoch {epoch:02d}  val MAE (pp): left {left:.2f}, top {top:.2f}", flush=True)
            if left + top < best_error:
                best_error = left + top
                torch.save(model.state_dict(), args.weights)
        model = load_centring(args.weights)
    left, top = evaluate(model)
    print(json.dumps({"validation_count": len(val.dataset), "left_mae_pp": round(left, 3),
                      "top_mae_pp": round(top, 3)}, indent=2))


def yolo(args):
    import os
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("runs").resolve()))
    from ultralytics import YOLO

    detector = YOLO(args.weights)
    if args.action == "train-yolo":
        detector.train(data=str(args.dataset.resolve()), epochs=args.epochs, imgsz=args.imgsz,
                       batch=args.batch, device=args.device, workers=0, project=str(Path("runs").resolve()),
                       name="defects", seed=81, plots=True,
                       hsv_h=.01, hsv_s=.3, hsv_v=.2)
    else:
        metrics = detector.val(data=str(args.dataset.resolve()), imgsz=args.imgsz,
                               batch=args.batch, device=args.device, workers=0,
                               project=str(Path("runs").resolve()), name="defects-eval", plots=True)
        per_class = {detector.names[int(index)]: float(recall)
                     for index, recall in zip(metrics.box.ap_class_index, metrics.box.r)}
        print(json.dumps({"mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
                          "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                          "per_class_recall": per_class, "requested_classes": list(CLASSES)},
                         indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    generator = commands.add_parser("generate")
    generator.add_argument("output", type=Path)
    generator.add_argument("--count", type=int, default=240)
    export = commands.add_parser("export-reviews")
    export.add_argument("db", type=Path)
    export.add_argument("output", type=Path)
    for command in ("train-cnn", "eval-cnn"):
        parser = commands.add_parser(command)
        parser.add_argument("dataset", type=Path)
        parser.add_argument("--weights", type=Path, default=Path("runs/centring.pt"))
        parser.add_argument("--epochs", type=int, default=24)
        parser.add_argument("--init", type=Path, help="Resume from an existing centring checkpoint.")
    for command in ("train-yolo", "eval-yolo"):
        parser = commands.add_parser(command)
        parser.add_argument("dataset", type=Path, help="Path to data.yaml")
        parser.add_argument("--weights", default="yolov8n.pt", required=command == "eval-yolo")
        parser.add_argument("--epochs", type=int, default=40)
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--imgsz", type=int, default=512)
        parser.add_argument("--batch", type=int, default=8)
    args = cli.parse_args()
    try:
        if args.action == "generate":
            generate(args.output, args.count)
            print(f"Wrote {args.count} samples to {args.output}")
        elif args.action == "export-reviews":
            print(f"Wrote {export_reviews(args.db, args.output)} reviewed cards to {args.output}")
        elif args.action.endswith("cnn"):
            cnn(args)
        else:
            yolo(args)
    except ValueError as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
