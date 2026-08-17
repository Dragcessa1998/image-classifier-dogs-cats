# Training report

The official archive was downloaded and all **25,000** labeled JPEG files were discovered (12,500 cats and 12,500 dogs). A deterministic, balanced subset of 6,000 official images was used for this reproducible CPU run: 4,800 train, 600 validation, and 600 held-out test images. The code defaults to the full collection when `--max-images` is omitted.

The model freezes an ImageNet-pretrained EfficientNet-B0 feature extractor, then trains global-average pooling, a 128-unit ReLU layer, dropout, and a sigmoid dog/cat output. Every image is decoded progressively and resized to 200×200. `ModelCheckpoint` saved the best validation loss and the saved model was reloaded before test prediction; `EarlyStopping` guards longer runs.

After three epochs the held-out test results were:

- accuracy: **98.50%**
- AUC: **99.94%**
- dog precision: **98.34%**
- dog recall: **98.67%**
- loss: **0.0334**

The exact training history and floating-point metrics are in `reports/metrics.json`; the required visual inspection of nine cats and nine dogs is in `reports/sample_grid.png`.
