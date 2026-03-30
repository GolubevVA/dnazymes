# Ions classifier

This package trains a multilabel MLP classifier for DNAzyme ion prediction.

Pipeline:

1. Merge SequenceCraft and DNAmoreDB ion annotations.
2. Normalize sequence labels and clean special ion markers.
3. Select target ions from either:
   - an explicit list,
   - top-k most frequent ions,
   - or all ions above a minimum support threshold.
4. Collapse remaining ions into `OTHER` when enabled.
5. Build a multilabel split with minimum per-class support in validation and test.
6. Compute frozen HyenaDNA embeddings.
7. Train an MLP head in two stages:
   - augmented training with EvoAug,
   - then fine-tuning on the clean training split with a lower learning rate.
8. Tune class-specific thresholds on validation by analyzing score-change intervals and selecting the midpoint of the best F1 plateau.
9. Report summary tables.

Entry point:

- `python train_mlp_ions_classifier.py train ...`
- `python train_mlp_ions_classifier.py tune ...`
