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

## Reproducing PC-Net++

### 1. Environment

We use Python 3.9, PyTorch 2.0.1 and CUDA 11.7. Run the following
commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng
```

### 2. Data and features

The repository includes annotations, splits and GloVe vocabularies.
Prepare the video features for your dataset as described in
[data/README.md](data/README.md). TACoS and Ego4D-NLQ also require a
feature cache.

### 3. Train and evaluate

Run one of the following commands. Each run trains PC-Net++, selects a
checkpoint and evaluates it on the splits listed above.

```bash
python run.py --dataset charades
python run.py --dataset activitynet
python run.py --dataset tacos
python run.py --dataset ego4d
python run.py --dataset qvhighlights
```

Under `outputs/<dataset>/`, the selected weights are saved in
`runner/<run>/model-best.pt` and `pcnetpp_results.json` contains the
metrics for each split in percent. To evaluate the latest checkpoint again,
add `--eval-only`.

```bash
python run.py --dataset charades --eval-only
```

Use `evaluate.py` to evaluate a single split with a specific checkpoint.
For example, the following command evaluates the Novel-Composition split
of Charades-CG.

```bash
python evaluate.py --dataset charades --split nc --checkpoint /path/to/model-best.pt
```

### 4. Evaluation protocol

The [configuration files](configs/) specify the training and CPR settings.
Training uses video–query pairs. Temporal annotations are used for model
selection and evaluation.

- **Charades-CG and ActivityNet-CG** use Test-Trivial for selection and
  keep the selected checkpoint and settings fixed for both novel splits.
- **TACoS** selects the checkpoint and CPR settings on validation before
  evaluating on test. The training command runs both stages automatically.
- **Ego4D-NLQ and QVHighlights** report validation results.

When using `evaluate.py` on TACoS, run `--split val` before `--split test`
with the same checkpoint and output directory. The
[TACoS evaluation code](src/evaluation/tacos_protocol.py) saves the selected
settings in `frozen.json` and reuses them on the test split.

## Optional experiments

<details>
<summary>Measure inference time on Charades-CG</summary>

Use the Charades-CG checkpoint and features on a CUDA device.

```bash
python scripts/timing.py --checkpoint /path/to/model-best.pt --output timing.json
```

</details>

<details>
<summary>Apply CPR to other retrievers</summary>

Use the source code and trained checkpoint from the corresponding project.
Install that project's dependencies before running the transfer script.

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
and highlight scores.

</details>

## Repository layout

```text
PC-Net-Plus-Plus/
├── configs/           Training and CPR settings
├── data/              Annotations, splits and vocabularies
├── figures/           Method overview
├── licenses/          Third-party notices
├── scripts/           Feature preparation and optional experiments
├── src/               Models, training and evaluation
├── .gitignore
├── README.md
├── requirements.txt
├── run.py             Train and evaluate PC-Net++
└── evaluate.py        Evaluate a selected checkpoint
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

See the [third-party notices](licenses/THIRD_PARTY_NOTICES.txt) for the
sources and licenses of the evaluation and optimization code.
