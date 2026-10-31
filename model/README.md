# model/

Data preparation, GAN training, evaluation, export, and the `RealPipeline`. Owned by Pranav (coordinator and model training).

This folder contains all machine-learning code: environment setup, dataset intake, CCTV generation, GAN 1.0 and GAN 2.0 training, fusion training, and the final `RealPipeline` used by the backend in real mode. Scripts are run from inside this folder (`cd model && python scripts/...`). `MODEL_MODE=mock` lets teammates run the full stack with no GPU and no weights.

See [docs/model/](../docs/model/) for phase plans, prompts, and validation checklists.
