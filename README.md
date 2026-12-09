# Dementia Classification from Speech Audio

Nicholas Haswell, Kennesaw State University, CS 7357.

Can pretrained speech models distinguish dementia from healthy speech in short audio clips, and does augmentation help or hurt? This project compares six model conditions on a small clinical speech dataset, with dementia recall treated as the metric that matters most: missing a dementia case costs more than a false alarm.

## Results

![Six-condition comparison](figures/cs7357_conditions.png)

Validation set: 46 samples (20 dementia, 26 no dementia), after reconciling missing audio files.

| Condition | Accuracy | F1 | AUC | Dementia recall |
|---|---|---|---|---|
| wav2vec2 baseline | 0.717 | 0.714 | 0.671 | 0.60 |
| wav2vec2 + SpecAugment | 0.696 | 0.697 | 0.765 | 0.75 |
| **HuBERT baseline** | **0.761** | **0.760** | **0.796** | 0.70 |
| HuBERT + SpecAugment | 0.674 | 0.675 | 0.800 | 0.65 |
| HuBERT + all augmentation | 0.543 | 0.545 | 0.645 | 0.50 |
| WavLM base plus | 0.674 | 0.651 | 0.693 | 0.40 |

- HuBERT baseline is the best overall condition (accuracy 0.761, F1 0.760).
- wav2vec2 + SpecAugment gives the best dementia recall (0.75) at a small accuracy cost, the trade-off that matters if screening sensitivity is the goal.
- Stacking every augmentation hurt: HuBERT + all augmentation dropped to 0.543 accuracy. More augmentation is not automatically better on small clinical datasets.

Machine-readable table: [results/condition_results.csv](results/condition_results.csv).

## Method

- Dataset: speech clips labeled dementia or no dementia; 227 training and 48 validation samples before reconciliation, 223 and 46 after removing missing files. Audio data is not included in this repository.
- Models: `facebook/wav2vec2-base`, `facebook/hubert-base-ls960`, `microsoft/wavlm-base-plus`, each with a classification head, fine-tuned with the feature extractor frozen where supported.
- Conditions: baseline, SpecAugment, and combined waveform augmentation, run as controlled comparisons with best-epoch selection by F1.
- Metrics: accuracy, precision, recall, F1, AUC, and per-class recall, with confusion matrices per condition.

## Team and attribution

Team project. I built the training and evaluation pipeline and ran the six-condition model comparison and analysis. Teammates presented slides from the final presentation.

## Limitations

- The validation set is small (46 samples), so differences of a few points are within noise; rankings should be read as directional.
- This is a coursework experiment, not a clinical tool. Nothing here is validated for diagnosis or screening use.
- Speaker overlap between splits was not independently audited in this project.

## Reproduce

Developed in Google Colab (A100 GPU) with data on Google Drive. Paths are marked `<DRIVE_ROOT>`. The audio dataset is not redistributed here; supply your own labeled clips with `file`, `label`, and `path` columns.

```bash
pip install -r requirements.txt
```
