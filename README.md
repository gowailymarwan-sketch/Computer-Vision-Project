# CSE480 Machine Vision: Milestone 1

Features (handcrafted, frozen Swin-Tiny, BoVW), mRMR selection and from-scratch 1-NN / K-NN on
Oxford-IIIT Pet (37 breeds).

## Layout

| Path | Content |
|---|---|
| `notebooks/milestone1.ipynb` | **Main notebook**: runs the whole milestone and produces every table and figure |
| `notebooks/demo_table1_3.ipynb` | Demonstration: reproduces Table 1.3 from cached features in about a minute |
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
| `report/` | the milestone report (PDF) |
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
