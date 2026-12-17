from __future__ import annotations

import json
import math

import cv2
import matplotlib
import numpy as np
import pandas as pd

from . import classifiers as CL
from . import data, knn
from . import instance as INS
from . import m2_data as M

RUNS, TAB = M.OUT_DIR / "runs", M.OUT_DIR / "tables"
NAMES = {"resnet50": "ResNet-50", "swin_t": "Swin-Tiny", "convnext_t": "ConvNeXt-Tiny",
         "tuned": "ResNet-50 tuned", "m1": "M1: Swin-Tiny + K-NN"}


def load(name: str) -> dict:
    return json.loads((RUNS / f"{name}.json").read_text())


def test_predictions() -> dict:
    """TEST predictions of every Milestone 2 classifier and of the best Milestone 1 K-NN (K=9, cosine)."""
    pred = {a: np.array(r["test_pred"]) for a, r in load("classifier_test").items()}
    pred["tuned"] = np.array(load("tuning_test")["test_pred"])
    X = {s: np.load(data.FEAT_DIR / f"X_backbone_{s}.npy") for s in ("train", "test")}
    pred["m1"] = knn.NearestNeighbourClassifier(9, "cosine").fit(X["train"], data.labels("train")).predict(X["test"])
    return pred


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Images only a gets right, images only b gets right, and the exact two-sided McNemar p-value."""
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n, k = n10 + n01, min(n10, n01)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n10, n01, min(1.0, p)


def paired_table(pred: dict, y: np.ndarray) -> pd.DataFrame:
    ok = {k: p == y for k, p in pred.items()}
    pairs = [("convnext_t", "resnet50"), ("convnext_t", "swin_t"), ("resnet50", "swin_t"), ("tuned", "resnet50"),
             ("resnet50", "m1"), ("convnext_t", "m1"), ("swin_t", "m1"), ("tuned", "m1")]
    rows = []
    for a, b in pairs:
        n10, n01, p = mcnemar(ok[a], ok[b])
        rows.append({"A": NAMES[a], "B": NAMES[b], "only A correct": n10, "only B correct": n01,
                     "TEST acc difference": float(ok[a].mean() - ok[b].mean()), "p-value": p})
    return pd.DataFrame(rows)


def save(fig, name: str) -> None:
    fig.savefig(M.FIG2_DIR / f"{name}.png", dpi=130, bbox_inches="tight")


def confusion_figures(pred: dict, y: np.ndarray, names: list[str]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6), layout="constrained")
    for ax, k in zip(axes, NAMES):
        cm = knn.confusion_matrix(y, pred[k], len(names))
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        ax.set(title=f"{NAMES[k]}\nTEST accuracy {np.trace(cm) / cm.sum():.3f}", xticks=[], yticks=[],
               xlabel="predicted", ylabel="true")
    save(fig, "cls_confusion_matrices")
    cm = knn.confusion_matrix(y, pred["tuned"], len(names))
    fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 50 else "black")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set(xlabel="predicted", ylabel="true", title="Tuned ResNet-50: TEST confusion matrix (image counts)")
    save(fig, "cls_confusion_tuned")


def prediction_figure(pred: np.ndarray, y: np.ndarray, imgs, names: list[str], seed: int = 42) -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    pick = np.concatenate([rng.choice(np.flatnonzero(pred == y), 6, replace=False),
                           rng.choice(np.flatnonzero(pred != y), 12, replace=False)])
    fig, axes = plt.subplots(3, 6, figsize=(17, 9.6), layout="constrained")
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(imgs[i])
        ax.axis("off")
        ax.set_title(f"true: {names[y[i]]}\npred: {names[pred[i]]}", fontsize=9,
                     color="green" if pred[i] == y[i] else "firebrick")
    save(fig, "cls_predictions")


def tuning_figure() -> None:
    import matplotlib.pyplot as plt

    t = pd.read_csv(TAB / "table2_4_tuning.csv")
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.4), layout="constrained")
    ax_list = list(axes.ravel())
    for ax, h in zip(ax_list, CL.SEARCH_SPACE):
        kind, x = CL.SEARCH_SPACE[h][0], t[h]
        if kind == "choice":
            cats = list(CL.SEARCH_SPACE[h][1])
            x = np.array([cats.index(v) for v in x]) + np.random.default_rng(0).uniform(-0.12, 0.12, len(t))
            ax.set_xticks(range(len(cats)), cats)
        elif kind == "log":
            ax.set_xscale("log")
        sc = ax.scatter(x, t["VAL acc"], c=np.log10(t.lr), cmap="viridis", s=45)
        ax.scatter(np.asarray(x)[t.chosen], t["VAL acc"][t.chosen], s=190, facecolors="none", edgecolors="red", lw=2)
        ax.set(xlabel=h.replace("_", " "), ylabel="VAL accuracy")
        ax.grid(alpha=0.3)
    best = load("tuning_trials")[t.trial[t.chosen].iloc[0]]
    h, ax = pd.DataFrame(best["history"]), ax_list[-1]
    ax.plot(h.epoch, h.train_acc, "-", label="TRAIN accuracy")
    ax.plot(h.epoch, h.val_acc, "--", label="VAL accuracy")
    ax.set(xlabel="epoch", title="chosen trial")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.colorbar(sc, ax=axes, label="log10(learning rate)", shrink=0.8)
    save(fig, "tuning_val_acc_vs_hparams")


def instance_figure(imgs, masks, names: list[str], y: np.ndarray, seed: int = 3) -> None:
    import matplotlib.pyplot as plt

    union = np.load(RUNS / "inst_test_petmask.npz")["pet"]
    iou = np.load(RUNS / "pet_iou_per_image.npz")["instance"]
    pick = np.random.default_rng(seed).choice(len(iou), 12, replace=False)
    fig, axes = plt.subplots(2, 6, figsize=(17, 6.3), layout="constrained")
    for ax, i in zip(axes.ravel(), pick):
        im = np.ascontiguousarray(imgs[i]).copy()
        for m, colour in ((INS.pet_mask(np.asarray(masks[i])), (0, 230, 0)), (union[i], (255, 40, 40))):
            cs, _ = cv2.findContours(np.ascontiguousarray(m).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, colour, 2)
            x, yy, w, h = cv2.boundingRect(np.ascontiguousarray(m).astype(np.uint8))
            cv2.rectangle(im, (x, yy), (x + w, yy + h), colour, 1)
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(f"{names[y[i]]}, IoU {iou[i]:.2f}", fontsize=9)
    save(fig, "inst_predictions")


def cost_figure() -> None:
    import matplotlib.pyplot as plt

    c = pd.read_csv(TAB / "accuracy_vs_cost_both.csv")
    every = pd.read_csv(TAB / "m2_every_trial_cost.csv")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), layout="constrained")
    offset = {"mRMR k=100": (7, -3), "mRMR k=50": (7, -4), "mRMR k=20": (7, 0), "ALL": (7, -8),
              "Backbone (Swin-T)": (-92, -4), "BoVW (k=100)": (-30, 10), "All handcrafted": (7, -9), "Pooled HOG": (6, -10)}
    ax = axes[0]
    for (g, d), mk in zip(c.groupby("milestone", sort=False), "o^s"):
        ax.scatter(d.ms_per_img, d.test_acc, marker=mk, s=50, label=g)
        if g.startswith("M1"):
            for r in d.itertuples():
                ax.annotate(r.config, (r.ms_per_img, r.test_acc), textcoords="offset points",
                            xytext=offset.get(r.config, (5, 4)), fontsize=7.5)
    ax.set(xscale="log", xlabel="time per image: extraction + prediction (ms, log scale)", ylabel="TEST accuracy",
           title="Every chosen configuration of both milestones", xlim=(2, 420))
    ax.legend(loc="center left", fontsize=8)
    inset = ax.inset_axes([0.36, 0.33, 0.37, 0.38])
    z = c[c.test_acc > 0.89]
    marks = {"resnet50": "o", "swin_t": "s", "convnext_t": "^", "resnet50 tuned": "D", "Backbone (Swin-T)": "P", "mRMR k=100": "X"}
    for (g, d), colour in zip(c.groupby("milestone", sort=False), ("tab:blue", "tab:orange", "tab:green")):
        for r in d[d.index.isin(z.index)].itertuples():
            inset.scatter(r.ms_per_img, r.test_acc, marker=marks[r.config], color=colour, s=40)
    for k, m in marks.items():
        inset.scatter([], [], marker=m, color="grey", label=k)
    inset.set_xscale("log")
    inset.set_title("zoom: accuracy above 0.89", fontsize=8)
    inset.tick_params(labelsize=7)
    inset.legend(fontsize=6, loc="center")
    for (g, d), mk in zip(every.groupby("group", sort=False), "osX^"):
        axes[1].scatter(d.train_min, d.val_acc, s=40, marker=mk, label=g)
    axes[1].set(xlabel="training time on a Tesla T4 (min)", ylabel="VAL accuracy",
                title="Every Milestone 2 classifier trial (44)")
    axes[1].legend(fontsize=8)
    for a in axes:
        a.grid(alpha=0.3)
    save(fig, "accuracy_vs_cost_both")


def main() -> None:
    matplotlib.use("Agg")
    y, names = data.labels("test"), data.class_names()
    M.build_m2_cache()
    imgs, masks = M.load_m2("test")
    pred = test_predictions()
    paired = paired_table(pred, y)
    paired.to_csv(TAB / "paired_comparison.csv", index=False)
    print(paired.to_string())
    confusion_figures(pred, y, names)
    prediction_figure(pred["tuned"], y, imgs, names)
    tuning_figure()
    instance_figure(imgs, masks, names, y)
    cost_figure()


if __name__ == "__main__":
    main()
