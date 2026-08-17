# Dogs vs Cats — EfficientNet-B0

Real implementation of the 4Geeks image-classifier tutorial using the official 25,000 labeled photos. Images are decoded progressively, resized to 200×200, and split 80/10/10 with equal class proportions. The model uses an ImageNet-pretrained frozen EfficientNet-B0 backbone, global average pooling, a 128-unit head, checkpointing, and early stopping.

The official ZIP is intentionally ignored because it is 554 MB. Extract it so the images live at `data/source/dogs-vs-cats/train/`, then run:

```bash
uv sync
uv run python -m src.train --epochs 3
uv run pytest -q
```

The best model is saved under `models/`; the first nine cats and dogs plus held-out metrics are saved under `reports/`.

The verified local run used a balanced 6,000-image subset of the official collection and achieved 98.50% held-out accuracy. See `REPORT.md` for the exact, non-simulated results. Running without `--max-images` uses all 25,000 images.
