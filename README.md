# PC-Net++

Official implementation of **PC-Net++: A Proposal-Centric Framework for
Weakly Supervised Compositional Moment Retrieval**, the journal extension of
PC-Net (NeurIPS 2025).

PC-Net++ retrieves the video segment described by a natural-language query.
It learns from video–query pairs without temporal annotations during training.
We evaluate how well it generalizes to unseen query compositions and vocabulary.

The framework has two stages.

- **Proposal learning (PC-Net).** The dual-granularity proposal generator (DPG)
  combines global and frame-level video–text features to predict candidate
  segments. The proposal feature aggregator (PFA) aligns each segment with
  the query using peak-aware Gaussian pooling. Quality-margin regularization
  (QMR) helps the model distinguish relevant proposals from partial matches.
- **Proposal decision (CPR).** Counterfactual proposal scoring (CF) ranks
  candidates by comparing how well the model reconstructs the query when
  it retains or removes each proposal's evidence. Compatible boundary
  consensus (CBC) refines the selected segment by averaging the boundaries
  of compatible top-ranked proposals according to their scores. CPR adds
  no trainable parameters.

![Overview of the PC-Net++ framework](figures/Method.png)

## Results

All results are percentages.

**Charades-CG / ActivityNet-CG** (R1@0.5 / R1@0.7 / mIoU, %)

| Dataset | Test-Trivial | Novel-Composition | Novel-Word |
|---|---|---|---|
| Charades-CG | 58.11 / 27.91 / 49.20 | 43.78 / 18.19 / 39.27 | 51.22 / 25.47 / 44.53 |
| ActivityNet-CG | 31.35 / 15.89 / 36.74 | 21.05 / 8.88 / 29.61 | 24.01 / 11.73 / 31.16 |

**TACoS / Ego4D-NLQ** (R1@0.1 / R1@0.3 / R1@0.5 / mIoU, %)

| Dataset | Result |
|---|---|
| TACoS test | 30.62 / 10.60 / 3.50 / 9.85 |
| Ego4D-NLQ validation | 6.75 / 2.17 / 0.86 / 2.56 |

**QVHighlights validation** (MR mAP@0.5 / @0.75 / Avg, R1@0.5 / @0.7,
HD mAP / HIT@1, %)

| Dataset | Result |
|---|---|
| QVHighlights | 23.12 / 9.09 / 11.32 / 16.52 / 7.23 / 24.70 / 32.52 |

## Getting started

### 1. Environment

The reference environment uses Python 3.9, PyTorch 2.0.1, and CUDA 11.7.

```bash
pip install -r requirements.txt
pip install fairseq==0.12.2 scikit-learn
python -m nltk.downloader punkt punkt_tab averaged_perceptron_tagger averaged_perceptron_tagger_eng
```

### 2. Data and features

The repository includes annotations, splits and GloVe vocabularies.
Follow [data/README.md](data/README.md) to download the video features
and build the feature caches for TACoS, Ego4D-NLQ and QVHighlights.

### 3. Train and evaluate

Run the command for your dataset. Each run saves the selected checkpoint
and evaluation results in `outputs/<dataset>/`.

```bash
python run.py --dataset charades
python run.py --dataset activitynet
python run.py --dataset tacos
python run.py --dataset ego4d
python run.py --dataset qvhighlights
```

To evaluate the latest saved checkpoint, add `--eval-only`.

```bash
python run.py --dataset charades --eval-only
```

### 4. Apply CPR to other retrievers

Use the source code and a trained checkpoint from the corresponding project.

| Retriever | Source | Candidate input |
|---|---|---|
| CNM | [minghangz/cnm](https://github.com/minghangz/cnm) | Grid around the predicted interval |
| CPL | [minghangz/cpl](https://github.com/minghangz/cpl) | Internal proposals |
| CCR | [sLdZ0306/CCR](https://github.com/sLdZ0306/CCR) | Internal proposals |
| QMN | [mingyao1120/QMN](https://github.com/mingyao1120/QMN) | Internal proposals |
| PPS | [sunoh-kim/pps](https://github.com/sunoh-kim/pps) | Internal proposals |

For example, evaluate CCR on the ActivityNet-CG Test-Trivial split.

```bash
python scripts/transfer_eval.py --dataset activitynet --split tt --model ccr \
    --source /path/to/ccr/src --checkpoint /path/to/ccr_activitynet.pt \
    --output outputs/ccr_tt.json
```

Point `--source` to the directory containing `models` and `datasets`
(`model` and `dataset` for PPS). Supply `--shared` with a frozen PC-Net
checkpoint only when [configs/transfer.json](configs/transfer.json)
specifies `shared`. Use the same command for QVHighlights with an output directory.

```bash
python scripts/transfer_eval.py --dataset qvhighlights --split val --model pps \
    --source /path/to/pps --checkpoint /path/to/pps_qv.pt \
    --output outputs/pps_qv
```

Both tasks call `transfer()` with the retriever's original proposals or the CNM grid.
Single-moment evaluation reports CPR mIoU and recall at four IoU thresholds.
QVHighlights reports ranked windows and saliency using marginal deletion gains
and highlight scores. For original retriever metrics, use the linked projects.

## Reproducibility

The [configuration files](configs/) specify the training and CPR settings.
Training uses video–query pairs. Temporal annotations are used for model
selection and evaluation.

- **Charades-CG and ActivityNet-CG** use Test-Trivial for selection and
  keep the selected checkpoint and settings fixed for both novel splits.
- **TACoS** selects the checkpoint and CPR settings on validation before
  evaluating on test. The training command runs both stages automatically.
- **Ego4D-NLQ and QVHighlights** report validation results.

See [timing.py](scripts/timing.py) for the Charades-CG inference benchmark.

## Repository layout

```text
PC-Net++/
├── run.py
├── evaluate.py
├── tacos.py
├── configs/
├── src/
│   ├── models/pcnet.py
│   ├── pcnetpp.py
│   ├── qv_windows.py
│   ├── runners/
│   ├── datasets/
│   └── evaluation/
├── scripts/
├── figures/Method.png
└── data/
```

## Citation

If you find this work useful, please cite the PC-Net conference paper:

```bibtex
@article{zhou2026pc,
  title={PC-Net: Weakly Supervised Compositional Moment Retrieval via Proposal-Centric Network},
  author={Zhou, Mingyao and Sun, Hao and Xie, Wei and Dong, Ming and Wang, Chengji and Ye, Mang},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  pages={132512--132538},
  year={2025}
}
```

## Acknowledgements

We thank the authors of [QMN](https://github.com/mingyao1120/QMN),
[QD-DETR](https://github.com/wjun0830/QD-DETR),
[SnAG](https://github.com/fmu2/snag_release),
[Moment-DETR](https://github.com/jayleicn/moment_detr) and
[Compositional Temporal Grounding](https://github.com/YYJMJC/Compositional-Temporal-Grounding)
for sharing their code, data and evaluation tools.
