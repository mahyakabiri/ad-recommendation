"""Popularity baseline, Matrix Factorization and IPS-weighted MF."""
import numpy as np


class Popularity:
    """Recommend the items with the most positive training labels to everyone."""

    def fit(self, train, n_users, n_items):
        pos = train[train.label > 0]
        self.item_score = np.bincount(pos.item.values, minlength=n_items).astype(float)
        return self

    def score(self, users):
        return np.tile(self.item_score, (len(users), 1))


class MF:
    """Biased Matrix Factorization trained with mini-batch gradient descent (Adam).

    prediction  r_hat(u,i) = mu + b_u + b_i + p_u . q_i
    loss        sum_(u,i) w_ui * (r_ui - r_hat(u,i))^2 + reg * (||p_u||^2 + ||q_i||^2 + b_u^2 + b_i^2)

    With weights w_ui = 1 every observed pair counts the same (standard MF).
    With weights w_ui = 1 / propensity_ui (IPS-MF), rarely exposed pairs count
    more, which corrects for the exposure bias in the training data.

    Adam is used instead of plain SGD because IPS weights can be large; Adam
    scales each step by the recent size of the gradient, so big weights do not
    make training blow up.
    """

    def __init__(self, dim=32, lr=0.01, reg=0.01, epochs=30, batch_size=1024,
                 ips=False, clip=0.01, seed=0):
        self.dim, self.lr, self.reg, self.epochs = dim, lr, reg, epochs
        self.batch_size, self.ips, self.clip, self.seed = batch_size, ips, clip, seed

    def _weights(self, train):
        if not self.ips:
            return np.ones(len(train))
        w = 1.0 / np.maximum(train["propensity"].values, self.clip)  # clip large weights
        return w / w.mean()          # keep the average weight at 1

    def fit(self, train, n_users, n_items):
        rng = np.random.default_rng(self.seed)
        u = train.user.values
        i = train.item.values
        r = train.label.values.astype(float)
        w = self._weights(train)
        self.mu = np.average(r, weights=w)
        params = {
            "P": rng.normal(0, 0.1, (n_users, self.dim)),
            "Q": rng.normal(0, 0.1, (n_items, self.dim)),
            "bu": np.zeros((n_users, 1)),
            "bi": np.zeros((n_items, 1)),
        }
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v2 = {k: np.zeros_like(v) for k, v in params.items()}
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        self.history = []
        n = len(r)
        for epoch in range(self.epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, self.batch_size):
                b = order[start:start + self.batch_size]
                ub, ib, rb, wb = u[b], i[b], r[b], w[b]
                P, Q, bu, bi = params["P"], params["Q"], params["bu"], params["bi"]
                pu, qi = P[ub], Q[ib]
                err = rb - (self.mu + bu[ub, 0] + bi[ib, 0] + (pu * qi).sum(1))
                total += (wb * err ** 2).sum()
                g = (-2 * wb * err / len(b))[:, None]          # d loss / d prediction
                rows = {"P": ub, "Q": ib, "bu": ub, "bi": ib}
                # each occurrence of a user/item adds its own L2 penalty (like per-sample SGD)
                lam = 2 * self.reg / len(b)
                grads = {"P": g * qi + lam * pu, "Q": g * pu + lam * qi,
                         "bu": g + lam * bu[ub], "bi": g + lam * bi[ib]}
                step += 1
                for k in params:
                    idx, inv = np.unique(rows[k], return_inverse=True)
                    grad = np.zeros((len(idx), params[k].shape[1]))
                    np.add.at(grad, inv, grads[k])
                    m[k][idx] = b1 * m[k][idx] + (1 - b1) * grad
                    v2[k][idx] = b2 * v2[k][idx] + (1 - b2) * grad ** 2
                    mhat = m[k][idx] / (1 - b1 ** step)
                    vhat = v2[k][idx] / (1 - b2 ** step)
                    params[k][idx] -= self.lr * mhat / (np.sqrt(vhat) + eps)
            self.history.append(total / n)
        self.P, self.Q = params["P"], params["Q"]
        self.bu, self.bi = params["bu"][:, 0], params["bi"][:, 0]
        return self

    def score(self, users):
        users = np.asarray(users)
        return self.bi[None, :] + self.P[users] @ self.Q.T + self.bu[users, None]
