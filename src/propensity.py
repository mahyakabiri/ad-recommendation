"""Exposure propensities p_ui = P(pair (u, i) is shown / observed).

Two sources, one per dataset type:
  'true'      : simulated data (KuaiRec simulation, synthetic super-app) stores
                the real exposure probability, so we simply use it.
  'item_freq' : public data with natural bias (Coat, Yahoo! R3). We estimate
                p_i = (#users who have item i in training) / #users,
                i.e. "how popular is this item in the logs".
"""
import numpy as np


def item_frequency(train, n_users, n_items):
    counts = np.bincount(train.item.values, minlength=n_items)
    return np.maximum(counts / n_users, 1.0 / n_users)[train.item.values]


def add_propensity(ds, method):
    """Write ds['train']['propensity'] and return ds."""
    tr = ds["train"]
    if method == "true":
        tr["propensity"] = tr["true_propensity"].values
    elif method == "item_freq":
        tr["propensity"] = item_frequency(tr, ds["n_users"], ds["n_items"])
    else:
        raise ValueError(f"unknown propensity method: {method}")
    return ds
