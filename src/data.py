"""Load public datasets into one common format.

Every dataset becomes a dict with:
    n_users, n_items : ints
    train : DataFrame[user, item, label, (rating), propensity?]  biased, observed pairs
    test  : DataFrame[user, item, label]                         unbiased relevance labels
    name  : str
`user` and `item` are 0-based integer ids. `label` is 1.0 (relevant) or 0.0.
"""
import os
import numpy as np
import pandas as pd


def _reindex(train, test):
    users = np.union1d(train.user.unique(), test.user.unique())
    items = np.union1d(train.item.unique(), test.item.unique())
    umap = {u: k for k, u in enumerate(users)}
    imap = {i: k for k, i in enumerate(items)}
    for df in (train, test):
        df["user"] = df["user"].map(umap).astype(np.int64)
        df["item"] = df["item"].map(imap).astype(np.int64)
    return len(users), len(items)


def _locate(folder, filename, getter):
    """Return a folder that contains `filename`.

    Uses `folder` if the file is there. Otherwise searches the data root
    (the first part of `folder`, e.g. 'data') with `getter`, which also handles
    the KuaiRec zip unpacking as 'KuaiRec 2.0' and downloads only if missing.
    """
    if os.path.exists(os.path.join(folder, filename)):
        return folder
    root = os.path.normpath(folder).split(os.sep)[0] or "data"
    if not os.path.isdir(root):
        root = "data"
    found = getter(root)
    if found is None:
        raise FileNotFoundError(f"{filename} not found in {folder} or under {root}/")
    print(f"{filename} not found in {folder}; using {found}")
    return found


# ---------------------------------------------------------------- KuaiRec
def load_kuairec_small(data_dir, like_threshold=2.0):
    """Full (99.6% dense) KuaiRec small matrix with a binary like label.

    Returns a DataFrame[user, item, watch_ratio, label] covering (almost)
    every user-item pair. The biased training sample is drawn from it later
    by `simulate.biased_split_kuairec`.
    """
    from .download import get_kuairec
    data_dir = _locate(data_dir, "small_matrix.csv", get_kuairec)
    path = os.path.join(data_dir, "small_matrix.csv")
    df = pd.read_csv(path, usecols=["user_id", "video_id", "watch_ratio"])
    df = df.dropna()
    df = df.groupby(["user_id", "video_id"], as_index=False)["watch_ratio"].mean()
    df = df.rename(columns={"user_id": "user", "video_id": "item"})
    df["user"] = df["user"].astype("category").cat.codes.astype(np.int64)
    df["item"] = df["item"].astype("category").cat.codes.astype(np.int64)
    df["label"] = (df["watch_ratio"] > like_threshold).astype(np.float32)
    return df


# ---------------------------------------------------------------- Coat
def _read_dense_ascii(path):
    mat = np.loadtxt(path, dtype=np.int64)
    u, i = np.nonzero(mat)
    return pd.DataFrame({"user": u, "item": i, "rating": mat[u, i]})


def load_coat(coat_dir, relevant_from=4):
    """Coat (Schnabel et al. 2016): train = self-selected, test = random."""
    from .download import get_coat
    coat_dir = _locate(coat_dir, "train.ascii", get_coat)
    train = _read_dense_ascii(os.path.join(coat_dir, "train.ascii"))
    test = _read_dense_ascii(os.path.join(coat_dir, "test.ascii"))
    return _finish_rating_dataset("coat", train, test, relevant_from)


# ---------------------------------------------------------------- Yahoo! R3
def load_yahoo_r3(yahoo_dir, relevant_from=4):
    """Yahoo! R3: train = user-selected songs, test = 10 random songs/user."""
    cols = ["user", "item", "rating"]
    tr = os.path.join(yahoo_dir, "ydata-ymusic-rating-study-v1_0-train.txt")
    te = os.path.join(yahoo_dir, "ydata-ymusic-rating-study-v1_0-test.txt")
    train = pd.read_csv(tr, sep="\t", header=None, names=cols)
    test = pd.read_csv(te, sep="\t", header=None, names=cols)
    return _finish_rating_dataset("yahoo_r3", train, test, relevant_from)


def _finish_rating_dataset(name, train, test, relevant_from):
    train = train.copy()
    test = test.copy()
    n_users, n_items = _reindex(train, test)
    for df in (train, test):
        df["label"] = (df["rating"] >= relevant_from).astype(np.float32)
    return {"name": name, "n_users": n_users, "n_items": n_items,
            "train": train.reset_index(drop=True), "test": test.reset_index(drop=True)}
