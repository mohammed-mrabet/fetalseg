"""Pipeline complet sur données synthétiques : entraînement, évaluation, soumission."""

import json

import pandas as pd

from fetalseg.config import Config
from fetalseg.evaluate import evaluate
from fetalseg.submit import submit
from fetalseg.train import train


def test_train_evaluate_submit(synth_root, tmp_path):
    cfg = Config(name="t", model="unet", model_kwargs={"base": 8, "depth": 3}, data_root=str(synth_root),
                 input_size=(128, 88), epochs=2, batch_size=4, num_workers=0, amp=False, mlflow=False,
                 output_dir=str(tmp_path), warmup_epochs=1)
    best = train(cfg)
    ckpt = cfg.run_dir() / "best.pt"
    assert ckpt.is_file() and "val_dice" in best

    summary = evaluate(str(ckpt), str(synth_root))
    run = cfg.run_dir()
    for f in ("predictions.csv", "summary.json", "report.md", "worst_cases.png", "bland_altman.png"):
        assert (run / f).is_file(), f
    assert summary["n_images"] == len(pd.read_csv(run / "predictions.csv"))
    assert json.loads((run / "summary.json").read_text())["adf_mm"]["ci95"]

    out = tmp_path / "submission.csv"
    df = submit([str(ckpt)], str(synth_root), str(out))
    assert list(df.columns) == ["filename", "center_x_mm", "center_y_mm", "semi_axes_a_mm",
                                "semi_axes_b_mm", "angle_rad"]
    assert len(df) == 4 and not df.isna().any().any()
