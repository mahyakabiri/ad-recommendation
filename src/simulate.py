"""Create exposure bias.

1. `biased_split_kuairec`: a fake "legacy ad system" shows popular KuaiRec
   videos more often; only shown pairs become training data.
2. `make_superapp`: a synthetic super-app (ride / food / grocery ads) where we
   know every user's true preference and every ad's exposure probability.
"""
import numpy as np
import pandas as pd


def _scale_to_mean(p, target_mean, max_p=1.0, iters=50):
    """Multiply p by a constant so that mean(clip(c*p)) == target_mean."""
    lo, hi = 0.0, target_mean / max(p.mean(), 1e-12) * 100
    for _ in range(iters):
        c = (lo + hi) / 2
        if np.clip(c * p, 0, max_p).mean() < target_mean:
            lo = c
        else:
            hi = c
    return np.clip(hi * p, 0, max_p)


def popularity_propensity(item_popularity, alpha=1.0, exposure_rate=0.05, min_p=1e-3):
    """Item exposure probability that grows with popularity.

    p_i ∝ (popularity_i / max popularity) ** alpha, scaled so that on average
    `exposure_rate` of all user-item pairs are shown. alpha = 0 means no bias
    (every item equally likely); larger alpha means stronger popularity bias.
    """
    pop = np.asarray(item_popularity, dtype=float) + 1.0
    raw = (pop / pop.max()) ** alpha
    return np.maximum(_scale_to_mean(raw, exposure_rate), min_p)


def biased_split_kuairec(full, alpha=1.0, exposure_rate=0.05, seed=0):
    """Split the full KuaiRec matrix into biased train and unbiased test.

    full : DataFrame[user, item, label] from data.load_kuairec_small
    Train = pairs the simulated popularity-driven system exposed.
    Test  = every pair it did NOT expose (true labels known for all of them).
    """
    rng = np.random.default_rng(seed)
    n_users = int(full.user.max()) + 1
    n_items = int(full.item.max()) + 1
    item_pop = full.groupby("item")["label"].sum().reindex(range(n_items), fill_value=0).values
    p_item = popularity_propensity(item_pop, alpha, exposure_rate)
    p = p_item[full.item.values]
    shown = rng.random(len(full)) < p
    train = full.loc[shown, ["user", "item", "label"]].copy()
    train["true_propensity"] = p[shown]
    test = full.loc[~shown, ["user", "item", "label"]].copy()
    return {"name": f"kuairec_a{alpha}", "n_users": n_users, "n_items": n_items,
            "train": train.reset_index(drop=True), "test": test.reset_index(drop=True)}


SERVICES = ["ride", "food", "grocery"]


def make_superapp(n_users=3000, n_ads=600, dim=8, alpha=1.0, exposure_rate=0.15,
                  service_share=(0.2, 0.45, 0.35), seed=0):
    """Synthetic super-app ad data with known preferences and propensities.

    Each ad belongs to one service. Each user uses the services with
    different intensity (some are single-service, some multi-service).
    True click probability = sigmoid(taste match + ad quality + service usage).
    A legacy system exposes ads by popularity (and more inside services the
    user already uses). Training = exposed ads + whether they were clicked.
    Test = for every NOT exposed pair, whether the user would have clicked.
    """
    rng = np.random.default_rng(seed)
    ad_service = rng.choice(len(SERVICES), size=n_ads, p=service_share)
    usage = rng.dirichlet([0.4, 0.4, 0.4], size=n_users)          # users x services
    U = rng.normal(0, 1 / np.sqrt(dim), (n_users, dim)) * 2.0
    V = rng.normal(0, 1 / np.sqrt(dim), (n_ads, dim)) * 2.0
    quality = rng.normal(0, 0.5, n_ads)
    logits = U @ V.T + quality[None, :] + 1.5 * usage[:, ad_service] - 4.0
    click_prob = 1 / (1 + np.exp(-logits))

    # legacy popularity: driven by quality plus heavy-tailed marketing budget
    budget = rng.lognormal(0, 1.0, n_ads)
    popularity = np.exp(quality) * budget
    pop_factor = (popularity / popularity.max()) ** alpha
    raw = pop_factor[None, :] * (0.3 + usage[:, ad_service])
    prop = np.maximum(_scale_to_mean(raw.ravel(), exposure_rate).reshape(raw.shape), 1e-3)

    shown = rng.random(prop.shape) < prop
    would_click = rng.random(prop.shape) < click_prob
    uu, ii = np.nonzero(shown)
    train = pd.DataFrame({"user": uu, "item": ii,
                          "label": would_click[uu, ii].astype(np.float32),
                          "true_propensity": prop[uu, ii]})
    uu, ii = np.nonzero(~shown)
    test = pd.DataFrame({"user": uu, "item": ii,
                         "label": would_click[uu, ii].astype(np.float32)})
    ads = pd.DataFrame({"item": np.arange(n_ads),
                        "service": np.array(SERVICES)[ad_service],
                        "popularity": popularity, "quality": quality})
    users = pd.DataFrame({"user": np.arange(n_users),
                          **{f"usage_{s}": usage[:, k] for k, s in enumerate(SERVICES)},
                          "n_services_used": (usage > 0.15).sum(1)})
    return {"name": f"superapp_a{alpha}", "n_users": n_users, "n_items": n_ads,
            "train": train, "test": test, "ads": ads, "users": users}
