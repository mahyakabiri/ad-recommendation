"""Top-K evaluation on unbiased relevance labels.

For each user we rank ALL items the user did not have in training, take the
top K, and compare them with the user's relevant test items (label == 1).
Because test labels are unbiased (fully observed or randomly sampled), the
metrics do not reward a model just for repeating the old exposure policy.
"""
import numpy as np
import pandas as pd


def _topk(scores, k):
    part = np.argpartition(-scores, k, axis=1)[:, :k]
    rows = np.arange(scores.shape[0])[:, None]
    order = np.argsort(-scores[rows, part], axis=1)
    return part[rows, order]


def head_items(train, n_items, head_share=0.2):
    """Boolean mask: the most exposed `head_share` of items are 'popular'."""
    counts = np.bincount(train.item.values, minlength=n_items)
    n_head = max(1, int(round(head_share * n_items)))
    mask = np.zeros(n_items, bool)
    mask[np.argsort(-counts)[:n_head]] = True
    return mask


def evaluate(model, ds, ks=(10, 20), head_share=0.2, batch=512):
    train, test, n_items = ds["train"], ds["test"], ds["n_items"]
    head = head_items(train, n_items, head_share)
    rel = test[test.label > 0]
    rel_items = rel.groupby("user")["item"].apply(np.array)
    users = rel_items.index.values
    seen = train.groupby("user")["item"].apply(np.array)
    kmax = max(ks)
    discounts = 1.0 / np.log2(np.arange(2, kmax + 2))
    sums = {f"{m}@{k}": 0.0 for k in ks for m in ("recall", "ndcg", "recall_head", "recall_tail")}
    n_head_users = n_tail_users = 0
    recommended = {k: set() for k in ks}
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        sc = model.score(ub).astype(float)
        for row, u in enumerate(ub):
            if u in seen.index:
                sc[row, seen[u]] = -np.inf
        top = _topk(sc, kmax)
        for row, u in enumerate(ub):
            relevant = np.zeros(n_items, bool)
            relevant[rel_items[u]] = True
            hits = relevant[top[row]]
            n_rel = relevant.sum()
            n_rel_head = (relevant & head).sum()
            n_rel_tail = (relevant & ~head).sum()
            n_head_users += n_rel_head > 0
            n_tail_users += n_rel_tail > 0
            for k in ks:
                h = hits[:k]
                sums[f"recall@{k}"] += h.sum() / n_rel
                idcg = discounts[:min(n_rel, k)].sum()
                sums[f"ndcg@{k}"] += (h * discounts[:k]).sum() / idcg
                top_head = head[top[row, :k]]
                if n_rel_head:
                    sums[f"recall_head@{k}"] += (h & top_head).sum() / n_rel_head
                if n_rel_tail:
                    sums[f"recall_tail@{k}"] += (h & ~top_head).sum() / n_rel_tail
                recommended[k].update(top[row, :k].tolist())
    out = {}
    for k in ks:
        out[f"recall@{k}"] = sums[f"recall@{k}"] / len(users)
        out[f"ndcg@{k}"] = sums[f"ndcg@{k}"] / len(users)
        out[f"recall_head@{k}"] = sums[f"recall_head@{k}"] / max(n_head_users, 1)
        out[f"recall_tail@{k}"] = sums[f"recall_tail@{k}"] / max(n_tail_users, 1)
        out[f"coverage@{k}"] = len(recommended[k]) / n_items
    out["n_eval_users"] = len(users)
    return out
