# Model Phase 5: buffer, fine-tune, ablations, freeze (Pranav, Day 3 night - Day 4 morning)

---

## M5.1 Diagnose and targeted fine-tune

Model: Opus. Expected: 15 min analysis + up to 2 h GPU.

~~~
Follow CLAUDE.md. Read docs/model/phase_5_buffer_finetune/context/01_buffer_plan.md and
model/reports/val_final/REPORT.md.
Copy docs/model/phase_5_buffer_finetune/material/compare_runs.py to model/scripts/52_compare_runs.py and use it
for every before/after comparison. Write scripts/50_diagnose.py that prints the decision-tree inputs (per-system and per-cell validation rank-1, gaps,
detection rates, ECE). Take the first applicable branch. Before launching anything, tell me which branch, why,
the exact command and the time budget, then proceed. If a generator changes, re-run M4.1, M4.2, M4.3 (their scripts
already exist) and confirm their gates. Never use the test split.
Gate: M5.1 rows, before/after validation numbers.
~~~

---

## M5.2 Ablations

Model: Sonnet. Expected: 20 min + optional GPU runs.

~~~
Follow CLAUDE.md. Read the Ablations section of docs/model/phase_5_buffer_finetune/context/01_buffer_plan.md.
Write scripts/51_ablations.py that collects existing rows from earlier reports and launches only the missing short
runs I approve (ask me with the estimated time for A2, B4, E1). Produce model/reports/ablations/ (ablations.md,
ablations.png, summary.json).
Gate: M5.2 rows and the table.
~~~

---

## M5.3 Freeze

Model: Sonnet. Expected: 10 min.

~~~
Follow CLAUDE.md. Re-run scripts/43_export.py with the final checkpoints (bump the model_version suffix), write
model/export/MODEL_CARD.md, tidy model/runs/RUNS.md (mark the shipped runs), and grep every script and report for test
split usage; list any hit. Print the final validation table for the shipped system.
Gate: M5.3 rows. After PASS, the model is frozen until Final Testing.
~~~
