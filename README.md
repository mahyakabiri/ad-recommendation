# Cross-Service Ad Recommendation under Exposure Bias

CMP5104 Recommender Systems, Bahçeşehir University
Team: Mahya Kabiri, Sepideh Mohagheghi

**Research question:** Does IPS-weighted Matrix Factorization improve top-K recommendation under exposure bias compared with standard Matrix Factorization?

## Approaches
- Popularity baseline
- Standard Matrix Factorization (MF)
- IPS-weighted MF

## Datasets
- [KuaiRec](https://github.com/chongminggao/KuaiRec) (nearly fully observed small matrix, used for unbiased evaluation)
- Yahoo! R3 (Coat as fallback): biased training set, randomly exposed test set
- Synthetic super-app ad data (ride, food, grocery), generated in this repo

Datasets are not stored in the repo; notebooks download them.

## Evaluation
Recall@K and NDCG@K for K = 10, 20, with Recall@10 also reported separately for popular and long-tail items.

## Repository layout
| Path | Contents |
| --- | --- |
| `notebooks/01_kuairec_explore.ipynb` | Step 1: download and explore KuaiRec |
| `notebooks/02_exposure_bias_datasets.ipynb` | Step 2: build the biased datasets (KuaiRec simulation, synthetic super-app, Coat / Yahoo! R3) |
| `notebooks/03_models_and_evaluation.ipynb` | Steps 3-4: train Popularity, MF, IPS-MF and evaluate |
| `src/data.py` | Loaders that turn each dataset into one common format |
| `src/simulate.py` | Popularity-biased exposure on KuaiRec and the synthetic super-app generator |
| `src/propensity.py` | Propensities: true (simulated data) or item frequency (Coat / Yahoo! R3) |
| `src/models.py` | Popularity baseline and (IPS-weighted) Matrix Factorization |
| `src/metrics.py` | Recall@K, NDCG@K, head / long-tail recall |
| `src/experiment.py` | Hyper-parameter tuning on an unbiased validation split and multi-seed runs |
| `scripts/run_experiments.py` | Runs every experiment from the command line |
| `results/` | Result tables and plots |

## How to run
**Google Colab:** open a notebook from GitHub (File > Open notebook > GitHub) and run all cells.
The first cell clones the repo; datasets are downloaded into `data/` automatically
(Yahoo! R3 must be requested from Yahoo Webscope and copied into `data/yahoo_r3/` by hand).

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook notebooks/          # or:
python scripts/run_experiments.py --kuairec data/KuaiRec/data --coat data/coat --seeds 0 1 2
```

## Experimental protocol
- Training data contains only exposed / self-selected pairs (biased).
- Test labels are unbiased: the non-exposed part of the full KuaiRec matrix, the known
  would-click labels of the synthetic data, and the random test sets of Coat / Yahoo! R3.
- For each user all items outside their training data are ranked; relevant = test label 1
  (`watch_ratio > 2` for KuaiRec, rating >= 4 for Coat / Yahoo! R3, click for synthetic data).
- Hyper-parameters are tuned on a random 5% of the unbiased test pairs, which are then removed from the test set.
- Propensities: the true simulated value for the synthetic data and KuaiRec; item frequency in the
  training logs for Coat / Yahoo! R3.
- IPS weights are `1 / max(p_ui, clip)`, normalized to mean 1; `clip` is tuned.
- Results are mean ± std over 3 seeds.

## Progress
- [x] Step 1: Explore KuaiRec
- [x] Step 2: Biased sampling and synthetic super-app data
- [x] Step 3: Popularity, MF, IPS-MF
- [ ] Step 4: Evaluation on all datasets (synthetic done, KuaiRec / Coat / Yahoo! R3 to run)
- [ ] Step 5: Report

Careem is used only as a motivating example; no company data is used.
