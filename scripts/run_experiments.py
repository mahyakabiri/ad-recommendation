"""Run every experiment and write results/ tables.

Usage (from the repo root):
    python scripts/run_experiments.py --kuairec data/KuaiRec/data --coat data/coat \
        --yahoo data/yahoo_r3 --seeds 0 1 2

Any dataset whose path is not given is skipped. The synthetic super-app
dataset is always run.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data import load_kuairec_small, load_coat, load_yahoo_r3  # noqa: E402
from src.simulate import biased_split_kuairec, make_superapp  # noqa: E402
from src.propensity import add_propensity  # noqa: E402
from src.experiment import run, summarize  # noqa: E402


def build_datasets(args):
    """Yield (dataset, propensity method) pairs."""
    yield make_superapp(seed=0), "true"
    yield make_superapp(seed=0), "item_freq"
    if args.kuairec:
        full = load_kuairec_small(args.kuairec)
        yield biased_split_kuairec(full, alpha=args.alpha, seed=0), "true"
        yield biased_split_kuairec(full, alpha=args.alpha, seed=0), "item_freq"
    if args.coat:
        yield load_coat(args.coat), "naive_bayes"
        yield load_coat(args.coat), "item_freq"
    if args.yahoo:
        yield load_yahoo_r3(args.yahoo), "naive_bayes"
        yield load_yahoo_r3(args.yahoo), "item_freq"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kuairec")
    p.add_argument("--coat")
    p.add_argument("--yahoo")
    p.add_argument("--alpha", type=float, default=1.0, help="strength of popularity bias")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    all_results = []
    for ds, method in build_datasets(args):
        add_propensity(ds, method)
        ds["name"] = f"{ds['name']}/{method}"
        print(f"\n=== {ds['name']}: {ds['n_users']} users, {ds['n_items']} items, "
              f"{len(ds['train'])} train pairs ===")
        res = run(ds, seeds=args.seeds, verbose=False)
        res["mf_params"] = str(res.attrs["params"]["MF"])
        res["ips_params"] = str(res.attrs["params"]["IPS-MF"])
        print(summarize(res).to_string())
        all_results.append(res)
    results = pd.concat(all_results, ignore_index=True)
    results.to_csv(os.path.join(args.out, "all_runs.csv"), index=False)
    summarize(results).to_csv(os.path.join(args.out, "summary.csv"))
    print(f"\nSaved {args.out}/all_runs.csv and {args.out}/summary.csv")


if __name__ == "__main__":
    main()
