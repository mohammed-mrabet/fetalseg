import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    from fetalseg.synthetic import make_dataset

    return make_dataset(tmp_path_factory.mktemp("hc18"), n=24, n_test=4, seed=1)
