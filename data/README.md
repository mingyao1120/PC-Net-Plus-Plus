# Data layout

Annotations, split files, and GloVe vocabularies are included in this
folder. Large video-feature files are **not** redistributed; obtain them
from their original sources (below) and place them (or symlinks) at the
listed paths.

```
data/
├── charades/                 annotations + vocab (included)
├── activitynet/              annotations + vocab (included)
├── tacos/                    annotations + vocab (included)
├── ego4d/slowfast/           annotations + vocab (included)
├── qvhighlights/             annotations, vocab, GT file (included)
│   └── clip_slowfast.hdf5        ← QVHighlights features (download)
└── features/                 (download / build)
    ├── i3d_features.hdf5             ← Charades-CG I3D
    ├── sub_activitynet_v1-3.c3d.hdf5 ← ActivityNet-CG C3D
    ├── tacos_features_c3d.hdf5       ← TACoS C3D
    ├── ego4d_features_sf.hdf5        ← Ego4D-NLQ SlowFast
    └── cache/                        ← built by scripts/build_feature_cache.py
```

## Feature sources

| File | Dataset | Source |
|---|---|---|
| `i3d_features.hdf5` | Charades-CG | I3D features following [QMN](https://github.com/mingyao1120/QMN) (1024-d) |
| `sub_activitynet_v1-3.c3d.hdf5` | ActivityNet-CG | C3D features following [QMN](https://github.com/mingyao1120/QMN) (500-d) |
| `tacos_features_c3d.hdf5` | TACoS | C3D features following [SnAG](https://github.com/fmu2/snag_release) (4096-d) |
| `ego4d_features_sf.hdf5` | Ego4D-NLQ | SlowFast features following [SnAG](https://github.com/fmu2/snag_release) (2304-d, 200-frame protocol) |
| `clip_slowfast.hdf5` | QVHighlights | CLIP + SlowFast features following [QD-DETR](https://github.com/wjun0830/QD-DETR) (2816-d; originally distributed with Moment-DETR) |

Use the video IDs in the annotations as HDF5 keys. Store each feature
array as `[frames, channels]` at `<video_id>`, except for ActivityNet-CG,
which uses `<video_id>/c3d_features`. For QVHighlights, concatenate CLIP
and SlowFast features along the channel dimension (2816 channels in total).

Charades-CG, ActivityNet-CG and QVHighlights read HDF5 features directly.
For TACoS and Ego4D-NLQ, build the frame-pooling cache once for your dataset.

```bash
python scripts/build_feature_cache.py --config configs/tacos.json \
    --output data/features/cache/tacos_c3d_200.npy \
    --index  data/features/cache/tacos_c3d_200.index.json
python scripts/build_feature_cache.py --config configs/ego4d.json \
    --output data/features/cache/ego4d_slowfast_200.npy \
    --index  data/features/cache/ego4d_slowfast_200.index.json
```

The builder pools each video in the annotation files without using temporal labels.

## Splits

- Charades-CG / ActivityNet-CG: `test_trivial` (TT), `novel_comp` (NC),
  `novel_word` (NW) from the official
  [Compositional Temporal Grounding](https://github.com/YYJMJC/Compositional-Temporal-Grounding)
  release.
- TACoS uses 9,790 training queries, 4,436 validation queries for checkpoint
  and CPR selection, and 4,001 test queries for evaluation.
- Ego4D-NLQ: val split as the report split.
- QVHighlights: val split (official evaluator; `qvhl_val_gt.jsonl` is the
  public GT file consumed by the evaluator only).
