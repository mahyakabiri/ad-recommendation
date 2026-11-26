"""Run Popularity, MF and IPS-MF on one dataset over several seeds.

Hyper-parameters are chosen on a small UNBIASED validation set (a random 5%
slice of the test pairs, removed from the test set), never on the test set.
"""
import itertools
import time
import numpy as np
import pandas as pd
from .models import Popularity, MF
from .metrics import evaluate

MF_GRID = {"reg": [0.01, 0.03, 0.1], "epochs": [10, 20]}
IPS_GRID = {"reg": [0.01, 0.03, 0.1], "epochs": [10, 20], "clip": [0.01, 0.05, 0.1]}


def split_validation(ds, frac=0.05, seed=0):
    """Move a random `frac` of the unbiased test pairs into ds['val']."""
    rng = np.random.default_rng(seed + 12345)
    te = ds["test"]
    mask = rng.random(len(te)) < frac
    ds["val"] = te[mask].reset_index(drop=True)
    ds["test"] = te[~mask].reset_index(drop=True)
    return ds


def _on(ds, part):
    return {**ds, "test": ds[part]}


def tune(ds, ips, grid, metric="ndcg@10", seed=0, verbose=True):
    keys = list(grid)
    best, best_score = None, -1
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values))
        model = MF(ips=ips, seed=seed, **params).fit(ds["train"], ds["n_users"], ds["n_items"])
        score = evaluate(model, _on(ds, "val"))[metric]
        if verbose:
            print(f"  {'IPS-MF' if ips else 'MF':>6} {params} val {metric}={score:.4f}")
        if score > best_score:
            best, best_score = params, score
    return best


def run(ds, seeds=(0, 1, 2), mf_params=None, ips_params=None, verbose=True):
    """Tune (unless params are given), then train and test every model per seed."""
    if "val" not in ds:
        split_validation(ds)
    if mf_params is None:
        mf_params = tune(ds, False, MF_GRID, verbose=verbose)
    if ips_params is None:
        ips_params = tune(ds, True, IPS_GRID, verbose=verbose)
    if verbose:
        print("chosen MF:", mf_params, " chosen IPS-MF:", ips_params)
    rows = []
    for seed in seeds:
        models = {
            "Popularity": Popularity(),
            "MF": MF(ips=False, seed=seed, **mf_params),
            "IPS-MF": MF(ips=True, seed=seed, **ips_params),
        }
        for name, model in models.items():
            t = time.time()
            model.fit(ds["train"], ds["n_users"], ds["n_items"])
            res = evaluate(model, ds)
            res.update(dataset=ds["name"], model=name, seed=seed, seconds=round(time.time() - t, 1))
            rows.append(res)
            if verbose:
                print(f"{ds['name']:>14} seed={seed} {name:>10}  "
                      f"recall@10={res['recall@10']:.4f}  ndcg@10={res['ndcg@10']:.4f}  "
                      f"tail@10={res['recall_tail@10']:.4f}  cov@10={res['coverage@10']:.3f}")
    out = pd.DataFrame(rows)
    out.attrs["params"] = {"MF": mf_params, "IPS-MF": ips_params}
    return out


METRICS = ("recall@10", "ndcg@10", "recall@20", "ndcg@20",
           "recall_head@10", "recall_tail@10", "coverage@10")


def summarize(results, metrics=METRICS):
    """Mean ± std over seeds, one row per (dataset, model)."""
    g = results.groupby(["dataset", "model"], sort=False)[list(metrics)]
    mean, std = g.mean(), g.std().fillna(0)
    return mean.round(4).astype(str) + " ± " + std.round(4).astype(str)
