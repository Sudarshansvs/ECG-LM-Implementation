# ECG-LM Stage 1 — Day 3 Evaluation

## Model
- Architecture: 1D ResNet-18-inspired ECG encoder
- Input: 12-lead, 100 Hz, 10-second ECG
- Embedding dimension: 256
- Output: 5 diagnostic superclass labels

## Dataset
- Dataset: PTB-XL v1.0.3
- Training: sampled subset from folds 1-8
- Validation: sampled subset from fold 9
- Testing: fold 10
- Label representation: multi-hot

## Training
- Device: CPU
- Optimizer: AdamW
- Learning rate: 0.001
- Batch size: 16
- Epochs: 3
- Loss: BCEWithLogitsLoss
- Best checkpoint: epoch 2

## Validation results
- Macro F1: 0.5347
- Macro precision: 0.6322
- Macro recall: 0.5302
- Validation loss: 0.3787

## Test results
To be populated from results/metrics/test_metrics.json.

## Limitations
- Reduced training subset due to CPU constraints.
- Only three training epochs.
- Independent partial implementation, not a full reproduction.
- No multimodal LLM training performed in this experiment.
