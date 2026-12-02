"""Extract and cache Swin-Tiny features for all splits (python -m src.run_backbone)."""
import json
import os
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch

from . import backbone as B
from . import data
from . import features as F


def main():
    torch.set_num_threads(os.cpu_count() or 4)
    timing_path = data.RESULTS_DIR / "timing_backbone.json"
    if timing_path.exists() and all((data.FEAT_DIR / f"X_backbone_{s}.npy").exists() for s in data.SPLITS):
        print("backbone features already cached")
        return json.loads(timing_path.read_text())
    model = B.load_model()
    timing = {"model": B.MODEL_NAME, "n_params": B.count_parameters(model), "threads": torch.get_num_threads()}
    for s in data.SPLITS:
        X, dt = B.extract(model, data.load_cached(s, 224, mmap=True), progress=False)
        F.save_matrix("backbone", s, X, data.labels(s))
        timing[f"{s}_s_per_img"] = dt
        print(s, X.shape, f"{dt:.3f} s/img", flush=True)
    timing_path.write_text(json.dumps(timing, indent=1))
    return timing


if __name__ == "__main__":
    main()
