# Seeding and search

## Mock seed (teammates' default)

`seed/seed_mock.py` = `make_mock_export.py` (188 drawn placeholder faces in `seed/placeholder_photos/`, embeddings
from `MockPipeline.embed_gallery_photo`, export in the contract format in `seed/mock_export/`) +
`seed_from_export.py --export seed/mock_export` (upserts subjects, replaces this model's embeddings, activates it).
All three files are tested material: copy them unchanged. Splits in the mock: s-001..s-076 train, s-077..s-088 val,
s-089..s-188 test. The backend's `GALLERY_ROOT` points to `database/seed/placeholder_photos`.

Because the mock embeddings come from `MockPipeline`, a query with the SAME image bytes as a gallery photo
(e.g. uploading `seed/placeholder_photos/s-042.png` as the CCTV image with fusion cctv_only) does NOT return s-042
first: the mock uses different hash salts for queries and gallery. That is expected; the mock tests plumbing, not
recognition. Real recognition is tested in the model phases.

## Real seed (Integration I1.2, Pranav runs it)

`python seed/seed_from_export.py --export ../model/export`: validates shapes and unit norms, upserts the 188 real
subjects (codes like `f-005-01`), inserts embeddings for `vt-...`, activates it. The mock rows stay in the table
but are inactive; `seed/purge_model.py --model-version mock-0.1` removes them (write it in D1.2).

## Search tests (D1.3)

- Correctness: planted-vector tests on the seeded DB; exact ranking equals a numpy brute-force ranking for 50 random
  queries (top-3 identical, cosines within 1e-5).
- Probability sanity: softmax over `gallery_cosines` sums to 1 (reference in
  `docs/backend/phase_1_api_core/material/search_reference.py`).
- Benchmark script `scripts/bench_search.py`: for gallery sizes 188 and 5,000 (insert 4,812 extra random rows under a
  temporary model_version `bench`), measure p50/p95 latency of `search_gallery` with the default plan and with
  `SET enable_seqscan = off` (HNSW), and HNSW recall@3 vs exact. Write the table into `database/README.md`, then delete
  the `bench` rows.
