import numpy as np
import pytest

from fetalseg.augment import Augmenter
from fetalseg.data import HC18Dataset, Letterbox, grouped_folds, load_index, split_samples, subject_group


def test_subject_group():
    assert subject_group("010_2HC.png") == "010"
    assert subject_group("010_HC.png") == "010"


def test_index_reads_csv_and_annotations(synth_root):
    s = load_index(synth_root, "training")
    assert len(s) == 24
    assert all(x.annotation_path.is_file() and x.hc_mm > 0 and x.pixel_size_mm > 0 for x in s)
    t = load_index(synth_root, "test")
    assert len(t) == 4 and all(x.annotation_path is None and x.hc_mm is None for x in t)


def test_folds_never_split_an_exam(synth_root):
    s = load_index(synth_root, "training")
    folds = grouped_folds(s, 5)
    by_group = {}
    for x, f in zip(s, folds, strict=False):
        by_group.setdefault(x.group, set()).add(f)
    assert all(len(v) == 1 for v in by_group.values())
    for k in range(5):
        tr, va = split_samples(s, k)
        assert len(tr) + len(va) == len(s)
        assert not {x.group for x in tr} & {x.group for x in va}


def test_folds_are_deterministic(synth_root):
    s = load_index(synth_root, "training")
    assert grouped_folds(s, 5, seed=3) == grouped_folds(s, 5, seed=3)


@pytest.mark.parametrize("size", [(512, 352), (518, 350), (256, 176)])
def test_letterbox_roundtrip_keeps_geometry(size):
    lb = Letterbox.fit(800, 540, *size)
    assert abs(lb.new_w / lb.new_h - 800 / 540) < 0.02
    img = np.zeros((540, 800), np.float32)
    img[200:340, 300:500] = 1
    back = lb.invert(lb.apply(img, *size))
    assert back.shape == (540, 800)
    assert abs(back.sum() - img.sum()) / img.sum() < 0.03


def test_dataset_item(synth_root):
    s = load_index(synth_root, "training")
    ds = HC18Dataset(s, (256, 176), Augmenter(seed=0))
    item = ds[0]
    assert item["image"].shape == (3, 176, 256)
    assert item["mask"].shape == (1, 176, 256)
    assert set(np.unique(item["mask"].numpy())) <= {0.0, 1.0}
    assert item["mask"].sum() > 100


def test_augmentation_keeps_image_and_mask_aligned():
    import cv2

    img = np.zeros((176, 256), np.uint8)
    cv2.circle(img, (128, 88), 40, 255, -1)
    mask = (img > 0).astype(np.uint8)
    aug = Augmenter(seed=0)
    aug.cfg.p_speckle = aug.cfg.p_shadow = aug.cfg.p_blur = aug.cfg.p_contrast = aug.cfg.p_gamma = 0
    for _ in range(10):
        a_img, a_mask = aug(img, mask)
        overlap = ((a_img > 127) == (a_mask > 0)).mean()
        assert overlap > 0.99
