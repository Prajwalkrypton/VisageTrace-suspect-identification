"""
Score calibration.

fit_temperature   softmax(cos / T) over the gallery becomes a probability that the
                  candidate is the right person. T is fitted on VALIDATION queries only.
match_threshold   cosine threshold at FAR = 1% on validation genuine/impostor pairs.
                  The UI shows "below threshold" when the top score does not clear it.

Target location in repo: model/visagetrace/eval/calibrate.py
"""

import numpy as np
import torch


def fit_temperature(sims, true_idx, t_min=0.01, t_max=1.0, iters=300):
    """sims (Q,G) cosine matrix of validation queries vs gallery, true_idx (Q,) column of the truth.

    T is bounded to [t_min, t_max]. If validation is perfectly separable the unbounded optimum
    is T -> 0 (infinitely confident); the bound keeps probabilities meaningful. If the fit lands
    on a bound, say so in calibration.json.
    """
    s = torch.tensor(sims, dtype=torch.float64)
    y = torch.tensor(true_idx, dtype=torch.long)
    z = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([z], lr=0.1, max_iter=iters)

    def temp():
        return t_min + (t_max - t_min) * torch.sigmoid(z)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(s / temp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(temp().item())
    nll = float(torch.nn.functional.cross_entropy(s / t, y).item())
    return t, nll


def probabilities(sims_row, temperature):
    z = np.asarray(sims_row, dtype=np.float64) / temperature
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def expected_calibration_error(sims, true_idx, temperature, bins=10):
    """ECE of the top-1 probability. Report it next to T in calibration.json."""
    conf, correct = [], []
    for row, t in zip(sims, true_idx):
        p = probabilities(row, temperature)
        j = int(np.argmax(p))
        conf.append(p[j]); correct.append(j == t)
    conf, correct = np.array(conf), np.array(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)
