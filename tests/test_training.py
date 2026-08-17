from pathlib import Path

import pytest

from src.train import build_model, label_from_filename, stratified_split


def test_labels_follow_official_filenames() -> None:
    assert label_from_filename(Path("cat.17.jpg")) == 0
    assert label_from_filename(Path("dog.4.jpg")) == 1
    with pytest.raises(ValueError):
        label_from_filename(Path("unknown.jpg"))


def test_stratified_split_is_balanced_and_disjoint() -> None:
    paths = [Path(f"cat.{index}.jpg") for index in range(100)] + [Path(f"dog.{index}.jpg") for index in range(100)]
    labels = [0] * 100 + [1] * 100
    train, validation, test = stratified_split(paths, labels)
    all_paths = [*train[0], *validation[0], *test[0]]
    assert len(all_paths) == len(set(all_paths)) == 200
    assert len(train[0]) == 160
    assert len(validation[0]) == 20
    assert len(test[0]) == 20
    assert sum(train[1]) == 80


def test_efficientnet_model_has_binary_output() -> None:
    model = build_model(weights=None)
    assert model.input_shape == (None, 200, 200, 3)
    assert model.output_shape == (None, 1)
    assert "efficientnet" in model.name
