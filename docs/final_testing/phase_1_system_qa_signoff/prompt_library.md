# Final Testing Phase 1: system QA, demo, sign-off (Pranav, Day 4 evening)

---

## T1.1 System QA

Model: Sonnet. Expected: 40 min.

~~~
Follow CLAUDE.md. Read docs/final_testing/phase_1_system_qa_signoff/context/01_qa_and_demo.md.
Start everything with python run_dev.py --backend-venv model/.venv. Walk the QA checklist with Playwright where
possible (screenshots into docs/status/qa/) and tell me which rows need me (phone photo, teammate enrolment, second
browser). Fix small defects in the owning folder; list anything bigger as a known limitation.
Gate: T1.1 rows with the checklist results.
~~~

---

## T1.2 Demo rehearsal and sign-off

Model: Sonnet. Expected: 20 min (plus two rehearsals by the team).

~~~
Follow CLAUDE.md. From model/reports/test_final per-person results, propose the demo cases (one clear success with
mask + blur, one CCTV-only vs fused contrast, one instructive failure) and write docs/status/DEMO_SCRIPT.md following
the demo script. Then write docs/status/SIGNOFF.md as specified, reading PROGRESS.md, every file in docs/status/logs/ and the test summary.
Print the suggested final commit message.
Gate: T1.2 rows.
~~~
