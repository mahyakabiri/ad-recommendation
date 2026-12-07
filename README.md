# Cross-Service Ad Recommendation under Exposure Bias

CMP5104 Recommender Systems, Bahçeşehir University
Team: Mahya Kabiri, Sepideh Mohagheghi

**Research question:** Does IPS-weighted Matrix Factorization improve top-K recommendation under exposure bias compared with standard Matrix Factorization?

**Short answer from our experiments:** not consistently. IPS-MF is clearly worse than MF on the synthetic super-app data, about equal on KuaiRec, and better only on Coat Recall@20 and long-tail recall.

Careem is used only as a motivating example; no company data is used.

## Approaches
- **Popularity:** ranks items by their number of positive labels in training.
- **MF:** biased Matrix Factorization (32 factors), squared error, trained with Adam.
- **IPS-MF:** the same MF, where each training error is weighted by `1 / max(p_ui, clip)`, normalized to mean 1.

## Datasets
| Dataset | What it is | Biased training data | Unbiased test data | Propensity |
| --- | --- | --- | --- | --- |
| Synthetic super-app | 3,000 users × 600 ads (ride, food, grocery), generated in `src/simulate.py` | Pairs shown by a simulated popularity-driven ad server (15% of pairs) | Every pair that was not shown | True (known) |
| [KuaiRec](https://github.com/chongminggao/KuaiRec) small matrix | 1,411 users × 3,327 videos, 99.6% observed | Pairs shown by a simulated popularity-biased exposure (5% of pairs on average) | Every pair that was not shown | True (from our simulation) |
| [Coat](https://www.cs.cornell.edu/~schnabts/mnar/) | 290 users × 300 clothing items | Ratings users chose themselves | Ratings on random items | Estimated from item frequency |
| Yahoo! R3 (optional) | Music ratings | Ratings users chose themselves | 10 random songs per user | Estimated from item frequency |

Datasets are not stored in the repository (`data/` is git-ignored).

## Repository layout
| Path | Contents |
| --- | --- |
| `notebooks/01_kuairec_explore.ipynb` | Step 1: download and explore KuaiRec |
| `notebooks/02_exposure_bias_datasets.ipynb` | Step 2: build the biased datasets (KuaiRec simulation, synthetic super-app, Coat / Yahoo! R3) |
| `notebooks/03_models_and_evaluation.ipynb` | Steps 3-4: train Popularity, MF, IPS-MF and evaluate |
| `src/download.py` | Downloads KuaiRec and Coat into `data/` and finds them on disk |
| `src/data.py` | Loaders that turn each dataset into one common format |
| `src/simulate.py` | Popularity-biased exposure on KuaiRec and the synthetic super-app generator |
| `src/propensity.py` | Propensities: true (simulated data) or item frequency (Coat / Yahoo! R3) |
| `src/models.py` | Popularity baseline and (IPS-weighted) Matrix Factorization |
| `src/metrics.py` | Recall@K, NDCG@K, head / long-tail recall |
| `src/experiment.py` | Hyper-parameter tuning on an unbiased validation split and multi-seed runs |
| `scripts/run_experiments.py` | Main experiment: all models on all datasets |
| `results/` | Result tables and plots |

## Installation

Requirements: Python 3.10 or newer, about 1.5 GB of free disk space (KuaiRec is a 430 MB download), and internet access for the first run. No GPU is needed; the models use NumPy only.

```bash
# 1. Get the code
git clone https://github.com/mahyakabiri/ad-recommendation.git
cd ad-recommendation

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the dependencies (numpy, pandas, matplotlib, jupyter)
pip install --upgrade pip
pip install -r requirements.txt
```

To use the environment in Jupyter, register it as a kernel once:

```bash
pip install ipykernel
python -m ipykernel install --user --name ad-recommendation --display-name "Python (ad-recommendation)"
```

## Getting the data

You do not need to download anything by hand for KuaiRec and Coat. The first time a dataset is needed, the code looks for it under `data/` and downloads it there if it is missing.

To download both datasets in advance (recommended before a long run):

```bash
python -c "import sys; sys.path.insert(0, '.'); from src.download import get_kuairec, get_coat; print(get_kuairec('data')); print(get_coat('data'))"
```

After this, `data/` looks like this:

```
data/
├── KuaiRec 2.0/data/small_matrix.csv   (the folder may also be called "KuaiRec")
└── coat/train.ascii, test.ascii, ...
```

The KuaiRec zip has used different top-level folder names over time ("KuaiRec" and "KuaiRec 2.0"). You can always pass `--kuairec data/KuaiRec/data`: if `small_matrix.csv` is not in that folder, the loader searches `data/` and uses the folder it finds.

**Yahoo! R3 (optional).** It cannot be downloaded automatically. Request dataset R3 at [Yahoo Webscope](https://webscope.sandbox.yahoo.com), then copy `ydata-ymusic-rating-study-v1_0-train.txt` and `ydata-ymusic-rating-study-v1_0-test.txt` into `data/yahoo_r3/`. We used Coat instead, as planned in the proposal.

## Running the experiments

Run every command from the repository root with the virtual environment active.

### Main experiment

```bash
python scripts/run_experiments.py --kuairec data/KuaiRec/data --coat data/coat --seeds 0 1 2
```

| Flag | Meaning | Default |
| --- | --- | --- |
| `--kuairec PATH` | Folder with KuaiRec `small_matrix.csv`; leave out to skip KuaiRec | skipped |
| `--coat PATH` | Folder with Coat `train.ascii` / `test.ascii`; leave out to skip Coat | skipped |
| `--yahoo PATH` | Folder with the Yahoo! R3 files; leave out to skip Yahoo! R3 | skipped |
| `--alpha A` | Strength of the simulated popularity bias on KuaiRec (0 = no bias) | 1.0 |
| `--seeds S [S ...]` | Random seeds for the final runs | 0 1 2 |
| `--out DIR` | Output folder | `results` |

The synthetic super-app dataset is always included. The script first tunes MF and IPS-MF on a 5% unbiased validation split, then trains every model once per seed and prints a summary per dataset.

**Runtime:** about 8 to 10 minutes on a laptop for all three datasets and 3 seeds. Running only the synthetic data (no flags) takes about 4 minutes.

**Output** (in `--out`, default `results/`):
- `all_runs.csv`: one row per dataset, model and seed, with the chosen hyper-parameters
- `summary.csv`: mean ± standard deviation over seeds for Recall@10/20, NDCG@10/20, and head / tail Recall@10

To test the setup without overwriting the saved results, use another folder, for example `--out results_check`.

### Notebooks

```bash
jupyter notebook notebooks/
```

Select the kernel "Python (ad-recommendation)" and run the notebooks in order (01, 02, 03). They download the data on first use and use the same code in `src/`, so notebook 03 reproduces the tables in `results/`.

**Google Colab:** open a notebook from GitHub (File > Open notebook > GitHub) and run all cells. The first cell clones the repository; datasets are downloaded into `data/` automatically.

## Experimental protocol
- Training data contains only exposed / self-selected pairs (biased).
- Test labels are unbiased: the non-exposed part of the full KuaiRec matrix, the known would-click labels of the synthetic data, and the random test sets of Coat / Yahoo! R3.
- For each user, all items outside their training data are ranked; relevant = test label 1 (`watch_ratio > 2` for KuaiRec, rating >= 4 for Coat / Yahoo! R3, click for synthetic data).
- Hyper-parameters are tuned on a random 5% of the unbiased test pairs, which are then removed from the test set.
- Propensities: the true simulated value for the synthetic data and KuaiRec; item frequency in the training logs for Coat / Yahoo! R3.
- IPS weights are `1 / max(p_ui, clip)`, normalized to mean 1; `clip` is tuned.
- Head items = the 20% most exposed items in training; the rest is the long tail.
- Results are mean ± std over 3 seeds.

## Main results (NDCG@10, mean of 3 seeds)
| Dataset | Popularity | MF | IPS-MF |
| --- | --- | --- | --- |
| Synthetic super-app | 0.096 | **0.233** | 0.136 |
| KuaiRec | **0.533** | 0.525 | 0.512 |
| Coat | **0.040** | 0.039 | 0.036 |

On Coat, IPS-MF has the best Recall@20 (0.144 vs 0.122 for MF) and slightly better long-tail Recall@10 (0.058 vs 0.054). Full table: `results/summary.csv`; plots: `results/main_comparison.png` and `results/head_tail.png`.

## Progress
- [x] Step 1: Explore KuaiRec
- [x] Step 2: Biased sampling and synthetic super-app data
- [x] Step 3: Popularity, MF, IPS-MF
- [x] Step 4: Evaluation on synthetic data, KuaiRec and Coat (Yahoo! R3 replaced by Coat)
- [x] Step 5: Report and presentation
