# CSE480 Machine Vision: Milestones 1 and 2

Oxford-IIIT Pet (37 breeds), with the same TRAIN / VAL / TEST splits in both milestones.

- **Milestone 1:** features (handcrafted, frozen Swin-Tiny, BoVW), mRMR selection and from-scratch 1-NN / K-NN.
- **Milestone 2:** three fine-tuned classifiers, random hyper-parameter search, DeepLabV3 semantic segmentation and
  Mask R-CNN instance segmentation.

| TEST result | Model | Value |
|---|---|---|
| Milestone 1 | frozen Swin-Tiny + K-NN | accuracy 90.4 % |
| Classification | ResNet-50 / Swin-Tiny / ConvNeXt-Tiny | accuracy 92.4 / 91.0 / 93.2 % |
| Semantic segmentation | DeepLabV3-ResNet50 | mIoU 0.812 |
| Instance segmentation | Mask R-CNN | box AP 0.810, mask AP 0.828 |

## Layout

| Path | Content |
|---|---|
| `notebooks/milestone1.ipynb` | **Main notebook**: runs the whole milestone and produces every table and figure |
| `notebooks/demo_table1_3.ipynb` | Demonstration: reproduces Table 1.3 from cached features in about a minute |
| `notebooks/milestone2.ipynb` | **Milestone 2 main notebook** (GPU, Colab or Kaggle), with the outputs of the full run |
| `notebooks/demo_table2_1.ipynb` | Demonstration: reproduces Table 2.1 from the saved predictions in under a minute |
| `src/m2_data.py` | 256 x 256 images and trimap masks, augmentation, loaders |
| `src/classifiers.py` | the three classifiers: freezing, training loop, early stopping, evaluation, search space |
| `src/segmentation.py` | DeepLabV3: training loop, mIoU / per-class IoU / pixel accuracy |
| `src/instance.py` | Mask R-CNN: targets from the trimap, training loop, COCO-style AP |
| `src/m2_figures.py` | rebuilds the report figures and the paired model comparison from the saved runs |
| `src/data.py` | splits (stratified TRAIN/VAL from trainval, official TEST) and image cache |
| `src/preprocessing.py` | mean / Gaussian / median filters, histogram equalisation, contrast stretching, intensity normalisation (from scratch) |
| `src/descriptors.py` | colour statistics, uniform LBP, GLCM, HOG, pooled HOG (from scratch) |
| `src/backbone.py`, `src/run_backbone.py` | frozen Swin-Tiny (timm `swin_tiny_patch4_window7_224.ms_in1k`) feature extractor |
| `src/bovw.py` | SIFT (OpenCV) + k-means vocabulary + L1 word histograms |
| `src/knn.py` | standardiser, vectorised distances, 1-NN / K-NN with nearest-neighbour tie-break, metrics |
| `src/features.py` | parallel handcrafted extraction, matrix I/O, feature dictionary, hardware info |
| `tests/` | unit tests (`python -m pytest`) |
| `splits/` | index files `train.txt`, `val.txt`, `test.txt` (`name label breed`) |
| `features/` | `X_<method>_<split>.npy`, `y_<split>.npy`, `feature_dictionary.json`, BoVW vocabularies |
| `results/` | tables as CSV (`table1_1` to `table1_5`, ...) and `figures/` |
| `results/m2/` | Milestone 2: `tables/`, `figures/`, and `runs/` (every trial and the TEST predictions) |
| `report/` | the milestone reports (PDF and LaTeX) |
| `data/`, `cache/` | raw dataset and resized-image / SIFT caches (not part of the submission) |

## Running

```bash
python -m pip install -r requirements.txt
python -m pytest                                   # unit tests
jupyter nbconvert --to notebook --execute --inplace notebooks/milestone1.ipynb
```

The dataset is expected in `data/images` and `data/annotations` (the official tarballs extracted).
The first run takes about an hour on a 2-core laptop CPU, mostly the preprocessing study and the
Swin-Tiny forward passes.  Later runs reuse the caches in `cache/`, `features/` and `results/`.

## Milestone 2

Open `notebooks/milestone2.ipynb` in Colab, select a T4 GPU and run all cells (about 2 h 45 min).  It downloads the dataset,
saves every trial to Google Drive and skips finished trials when it is run again.  The model weights are not in the repository.

```bash
python -m src.m2_figures                           # rebuild the figures from results/m2/runs
```
