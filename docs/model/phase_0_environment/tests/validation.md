# Model Phase 0: validation

| Prompt | Check | Command / evidence | Pass condition |
|---|---|---|---|
| M0.0 | spec consistency | `python docs/master_phase_0/tests/check_spec_consistency.py` | `RESULT: PASS` |
| M0.0 | understanding | `model/PROJECT_UNDERSTANDING.md` | every checklist item answered, 0 number mismatches with project_spec.yaml, Pranav reads it |
| M0.1 | venv python version | `python --version` | 3.10 to 3.12 |
| M0.1 | torch sees GPU | `python -c "import torch;print(torch.cuda.is_available())"` | True |
| M0.1 | basicsr patched, gfpgan imports | `python -c "import gfpgan, basicsr, facexlib"` | no error |
| M0.1 | pretrained files | `python scripts/01_download_pretrained.py` | `RESULT: PASS`, MANIFEST.json lists YuNet, GFPGAN, w600k_r50 |
| M0.2 | package installed, layout matches context/02 | `python -c "import visagetrace.nets.unet_attn, visagetrace.eval.metrics, visagetrace.train.loop"` | no error |
| M0.2 | interface imports without torch | `python docs/master_phase_0/tests/check_structure.py` | interface check PASS |
| M0.2 | environment + GPU probe | `python scripts/00_check_env.py` | `RESULT: PASS`, `recommended_batch_gan1` >= 4 on 6 GB |
| M0.2 | reference material tests | `python ../docs/model/shared/reference_material_tests.py --yunet weights/pretrained/face_detection_yunet_2023mar.onnx` | `43/43 passed` |
| M0.2 | reference trainer test (on GPU) | `python ../docs/model/phase_2_gan_sketch/tests/test_train_loop_reference.py` | `RESULT: PASS` |
| M0.2 | copied code matches the spec | `python docs/master_phase_0/tests/check_spec_consistency.py --repo .` | `RESULT: PASS` |
| M0.2 | package unit tests | `pytest model/tests -q` | all pass |
| M0.3 | 188 pairs, no orphans | intake log + inventory.csv | 188 photo keys == 188 sketch keys |
| M0.3 | raw folder populated, originals moved | `dataset/raw/{photos,sketches}` counts | 188 + 188 |
| M0.3 | EDA report | `model/reports/eda/EDA_REPORT.md` | all 11 items present, every PNG opens |
| M0.3 | modality gap measured | eda_summary.json | mean cos(photo, own sketch) and cos(photo, own photo-other) reported |
