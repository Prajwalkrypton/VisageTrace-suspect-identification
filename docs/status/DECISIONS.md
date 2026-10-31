# Decisions

Anything that changes a contract, a split, a metric definition, or the architecture. Newest at the top.
Format: `D-<n> | date | who | decision | reason | affects`.

| id | date | who | decision | reason | affects |
|---|---|---|---|---|---|
| D-6 | 2026-10-31 | Pranav | GAN 1.0 and GAN 2.0 are selected on validation Rank-1, not on GAN loss | adversarial loss does not track identity | model |
| D-5 | 2026-10-31 | Pranav | FaceNet for training losses, ArcFace for indexing and evaluation | a generator must not be graded by the network it optimises against | model |
| D-4 | 2026-10-31 | Pranav | No separate StyleGAN stage; GFPGAN v1.4 (StyleGAN2 prior) is the StyleGAN component | 188 faces cannot train StyleGAN; GFPGAN already embeds it | model, paper |
| D-3 | 2026-10-31 | Pranav | Synthetic CCTV: 4 occlusion x 2 quality cells, 2 per cell for train ids, 1 for val/test | balanced design removes clean/noisy bias | model |
| D-2 | 2026-10-31 | Pranav | Identity split 76 / 12 / 100, seed 42, stratified by sex prefix | standard 88/100 CUHK protocol with validation carved from train | everyone |
| D-1 | 2026-10-31 | Pranav | Embeddings are 512-d L2-normalised ArcFace vectors, cosine everywhere | recognizer output dimension | model, database, backend |
