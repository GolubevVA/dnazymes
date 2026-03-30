# DNAzymes training package

This package contains:

- `dnazymes/common` — shared data loading, augmentation, training, sampling, and experiment helpers.
- `dnazymes/ddsm` — DDSM-specific config, Conv score model, and Optuna search.
- `dnazymes/discrete_flow_matching` — discrete flow matching config, denoisers, training pipeline, and Optuna search.
- `dnazymes/lstm` — LSTM-specific config, model, and Optuna search.
- `dnazymes/transformer` — Transformer-specific config, model, and Optuna search.
- `ions_classifier` - Ions classifier subpackage. See [ions_classifier README.md](./ions_classifier/README.md).
- `external` — external packages. Consists of external/ddsm library, cloned from [https://github.com/jzhoulab/ddsm](https://github.com/jzhoulab/ddsm).

Discrete Flow Matching implementation is based on [https://github.com/hashaam13/flow](https://github.com/hashaam13/flow).

Entry points:

- `python train_lstm.py train ...`
- `python train_lstm.py tune ...`
- `python train_ddsm.py train ...`
- `python train_ddsm.py tune ...`
- `python train_discrete_flow_matching.py train ...`
- `python train_discrete_flow_matching.py tune ...`
- `python discrete_flow_matching_inference.py ...`
- `python train_transformer.py train ...`
- `python train_transformer.py tune ...`

All model families use the same 3-stage curriculum, the same EvoAug pipeline, and the same dataset split logic.

For DDSM, model selection is based on validation loss, while ELBO is reported as an additional evaluation metric.
