"""
Batch sampler that keeps every batch balanced across the 8 CCTV cells, with optional
re-weighting of weak cells and hard identities (feedback loop item 2 in the training protocol).

Target location in repo: model/visagetrace/data/samplers.py
"""

import random
from collections import defaultdict

from torch.utils.data import Sampler


class CellBalancedSampler(Sampler):
    """Yields lists of dataset indices. Each batch draws round-robin from the 8 cells.

    cells       list, cell label per dataset item, e.g. "mask/degraded"
    identities  list, identity per dataset item
    batch_size  any value; with 8 cells a multiple of 8 is perfectly balanced, smaller
                batches rotate the starting cell so balance holds over every 8 batches
    """

    def __init__(self, cells, identities, batch_size, seed=0):
        self.by_cell = defaultdict(list)
        for i, c in enumerate(cells):
            self.by_cell[c].append(i)
        self.cells = sorted(self.by_cell)
        self.identities = identities
        self.bs = batch_size
        self.rng = random.Random(seed)
        self.cell_w = {c: 1.0 for c in self.cells}
        self.id_w = defaultdict(lambda: 1.0)
        self.n = len(cells)

    def set_cell_weights(self, weights):
        """weights: {cell: w}. Use 1.5 for a cell lagging > 10 pts behind the mean val rank-1."""
        self.cell_w.update(weights)

    def set_hard_identities(self, ids, weight=2.0):
        """Identities most often confused on validation get sampled `weight` times as often."""
        self.id_w = defaultdict(lambda: 1.0, {i: weight for i in ids})

    def __len__(self):
        return self.n // self.bs

    def __iter__(self):
        total = len(self) * self.bs
        wsum = sum(self.cell_w[c] for c in self.cells)
        quota = {c: max(1, int(round(total * self.cell_w[c] / wsum))) for c in self.cells}
        slots = []
        for c in self.cells:
            idx = self.by_cell[c]
            w = [self.id_w[self.identities[i]] for i in idx]
            picks = self.rng.choices(idx, weights=w, k=quota[c])
            offset = self.rng.random()
            # evenly spaced keys: with equal quotas every run of len(cells) slots holds one item per cell
            slots += [((j + offset) / quota[c], i) for j, i in enumerate(picks)]
        slots.sort(key=lambda t: t[0])
        flat = [i for _, i in slots][:total]
        for b in range(len(flat) // self.bs):
            batch = flat[b * self.bs:(b + 1) * self.bs]
            self.rng.shuffle(batch)
            yield batch
