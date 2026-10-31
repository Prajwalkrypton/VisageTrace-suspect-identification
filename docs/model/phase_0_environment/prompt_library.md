# Model Phase 0: environment, package, dataset intake, EDA (Pranav)

Run Claude Code from the repo root. Each prompt ends with the CLAUDE.md gate block.

---

## M0.0 Project induction (no code)

Model: Opus. Expected: 15 min. Run this first, and again at the start of Day 2 and Day 3 in a fresh session if the
agent's context was reset.

~~~
Follow CLAUDE.md. Do not write or change any code in this prompt.
Read, completely and in this order: docs/PROJECT_SPEC.md, docs/project_spec.yaml, CLAUDE.md,
docs/model/phase_0_environment/context/00_read_first.md, docs/model/expectations.md,
docs/model/shared/training_protocol.md, docs/model/shared/metrics_and_plots.md, docs/model/shared/anomaly_playbook.md.
1. Run: python docs/master_phase_0/tests/check_spec_consistency.py with any Python that has PyYAML (the model venv
   does not exist yet: use the throwaway venv from MP0.2, ~/.vt-check, or `pip install pyyaml`). It must print
   RESULT: PASS; if not, report every
   failing line and stop).
2. Write model/PROJECT_UNDERSTANDING.md answering, in your own words and with the exact numbers, every item of the
   comprehension checklist in PROJECT_SPEC.md section 14, then:
   - a table of model phases 0-5 with, for each prompt, what it produces and how its gate will be judged
     (consistent with context/00_read_first.md)
   - the 5 most likely ways this project could produce misleading results, and which rule in the spec prevents each
   - any ambiguity or conflict you found between documents (or "none found")
3. Verify your own answers: for every number you wrote, find it in docs/project_spec.yaml and list any mismatch.
Gate: checker result, checklist items answered (count / total), mismatches (must be 0), conflicts found.
~~~

---

## M0.1 Virtual environment, packages, pretrained weights

Model: Sonnet. Expected: 20-40 min (mostly downloads). Needs: internet.

~~~
Follow CLAUDE.md. Prerequisite: M0.0 PASS. Read docs/model/phase_0_environment/context/01_environment.md and
docs/model/phase_0_environment/material/requirements-model.txt.

Set up the model environment on this machine:
1. Run nvidia-smi and report GPU name, driver, "CUDA Version", total VRAM. Detect the OS.
2. Create model/.venv with Python 3.11 (3.10 or 3.12 if 3.11 is missing; tell me which). Upgrade pip/wheel/setuptools.
3. Install torch + torchvision with CUDA following context/01 step 1. Choose the wheel tag from the driver's CUDA
   version; on Windows the --index-url is mandatory. Verify torch.cuda.is_available() is True before continuing.
4. Copy docs/model/phase_0_environment/material/{download_pretrained.py, fix_basicsr.py, check_env.py} to
   model/scripts/ as 01_download_pretrained.py, 02_fix_basicsr.py, 00_check_env.py (unchanged).
5. Run install steps 2-5 and 6 from context/01 in that exact order (requirements, facenet --no-deps,
   basicsr --no-build-isolation, gfpgan --no-deps, pip install -e model, fix_basicsr, download_pretrained).
6. Verify: python -c "import gfpgan, basicsr, facexlib, facenet_pytorch, lpips, onnxruntime; print('ok')" and print
   onnxruntime.get_available_providers().
If a step fails, use the "Known problems" table in context/01 before trying anything else. Do not run 00_check_env.py
yet (it needs the package code from M0.2).

Gate checks: python version, torch CUDA True, imports ok, onnxruntime providers, download RESULT PASS with file sizes.
~~~

---

## M0.2 Package skeleton from material, GPU probe, reference tests

Model: Opus (`/model opus`). Expected: 20 min + 5 min tests.

~~~
Follow CLAUDE.md. Read docs/model/phase_0_environment/context/02_package_layout.md and
docs/model/shared/training_protocol.md sections 3-5.

1. Create the visagetrace package structure (data, nets, losses, recog, restore, train, eval subpackages, each with
   __init__.py that imports nothing heavy) and visagetrace/paths.py exactly as in context/02.
2. Copy every material file listed in the context/02 table to its repo location. Only change imports to package
   imports. Do not change logic, names or signatures. phase_1_data/material/gfpgan_wrapper.py also goes in now.
3. Copy the two yaml configs to model/configs/.
4. Write model/tests/test_package.py (pytest) that imports every module and runs tiny CPU shape tests: UNetAttn
   (1->3, 256), PatchDiscriminator, DeoccNet, GateFusion with a missing modality, retrieval_metrics on a 5x5 toy case,
   CellBalancedSampler balance on 8 cells. Keep it under 60 s on CPU.
5. Run, in model/ with the venv active:
   python scripts/00_check_env.py
   python ../docs/model/shared/reference_material_tests.py --yunet weights/pretrained/face_detection_yunet_2023mar.onnx
   python ../docs/model/phase_2_gan_sketch/tests/test_train_loop_reference.py
   pytest tests -q
   then from the repo root (cd ..):
   python docs/master_phase_0/tests/check_structure.py
   python docs/master_phase_0/tests/check_spec_consistency.py --repo .   (configs and copied code vs the spec)
6. Write scripts/watch_run.py: argument run_dir; every 60 s call visagetrace.eval.plots.render_run(run_dir) and print
   the latest epochs.csv row; exit with Ctrl+C.

Gate: include recommended_batch_gan1 and the peak VRAM per batch size from model/reports/env/env_report.json, the
reference test counts, and pytest summary. Record the measured batch size in docs/status/DECISIONS.md as D-7.
~~~

---

## M0.3 Dataset intake and EDA

Model: Opus. Expected: 25 min.

~~~
Follow CLAUDE.md. Read docs/model/phase_0_environment/context/03_dataset_intake_eda.md and
docs/master_phase_0/context/01_repo_structure.md (dataset layout).

1. Write model/scripts/03_dataset_intake.py exactly as specified (detect folders, regex keys, 188-pair checks,
   move into dataset/raw/, inventory.csv). Run it with --dry-run first and show me 5 example triples and the counts.
   If the counts are 188/188 with no orphans and no duplicates, run it for real. Otherwise STOP and report FAIL with
   the unmatched names.
2. Write model/scripts/04_eda.py producing all 11 items into model/reports/eda/ plus EDA_REPORT.md and
   eda_summary.json. Use visagetrace.data.align (YuNet) and visagetrace.recog.arcface (embed_with_points).
3. Run it. Open 3 of the PNGs yourself (Read tool) and check they render and match their titles.
4. In EDA_REPORT.md add a "Findings" section with 5 bullet points grounded in the numbers (e.g. sketch detection rate,
   modality gap size, framing consistency) and one bullet on implications for Phase 1.

Gate: pairs count, female/male counts, photo and sketch YuNet detection rates, mean cos(photo, own sketch) vs
mean cos(photo, other photo), list of figures.
~~~
