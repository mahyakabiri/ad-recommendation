"""Estimate exposure propensities p_ui = P(pair (u,i) is observed)."""
import numpy as np


def item_frequency(train, n_users, n_items):
    """p_i = (#users who have item i in train) / n_users.

    If exposure depends only on the item (as in our KuaiRec simulation),
    this is an unbiased estimate of the true exposure probability.
    """
    counts = np.bincount(train.item.values, minlength=n_items)
    return np.maximum(counts / n_users, 1.0 / n_users)[train.item.values]


def naive_bayes(train, test_sample, n_users, n_items, label_col="rating"):
    """Naive-Bayes propensity (Schnabel et al., 2016).

    P(O=1 | Y=y) = P(Y=y | O=1) * P(O=1) / P(Y=y)
      P(Y=y | O=1): rating distribution in the (biased) training data
      P(O=1)      : share of all pairs that are observed
      P(Y=y)      : rating distribution in a small RANDOM sample (test_sample)
    """
    y_obs = train[label_col].values
    p_y_given_o = {y: np.mean(y_obs == y) for y in np.unique(y_obs)}
    p_o = len(train) / (n_users * n_items)
    y_rand = test_sample[label_col].values
    p_y = {y: max(np.mean(y_rand == y), 1e-6) for y in np.unique(y_obs)}
    p = np.array([p_y_given_o[y] * p_o / p_y[y] for y in y_obs])
    return np.clip(p, 1e-6, 1.0)


def add_propensity(ds, method="item_freq", test_sample_frac=0.05, seed=0):
    """Write ds['train']['propensity'] and return ds (may shrink ds['test']).

    method: 'true' (simulated value), 'item_freq', or 'naive_bayes'.
    For naive_bayes a small random slice of the test set is used and then
    REMOVED from the test set so we never evaluate on data used for training.
    """
    tr = ds["train"]
    if method == "true":
        tr["propensity"] = tr["true_propensity"].values
    elif method == "item_freq":
        tr["propensity"] = item_frequency(tr, ds["n_users"], ds["n_items"])
    elif method == "naive_bayes":
        rng = np.random.default_rng(seed)
        te = ds["test"]
        mask = rng.random(len(te)) < test_sample_frac
        tr["propensity"] = naive_bayes(tr, te[mask], ds["n_users"], ds["n_items"])
        ds["test"] = te[~mask].reset_index(drop=True)
    else:
        raise ValueError(method)
    return ds
