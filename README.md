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
Recall@K and NDCG@K for K = 10, 20, reported separately for popular and long-tail items, plus catalog coverage.

## Repository layout
| Folder | Contents |
| --- | --- |
| `notebooks/` | One notebook per project step, run in order in Google Colab |
| `src/` | Shared code: data loading, models, metrics |
| `results/` | Result tables and plots |

## Progress
- [ ] Step 1 (in progress): Explore KuaiRec (`notebooks/01_kuairec_explore.ipynb`)
- [ ] Step 2: Biased sampling and synthetic super-app data
- [ ] Step 3: Popularity, MF, IPS-MF
- [ ] Step 4: Evaluation
- [ ] Step 5: Report

Careem is used only as a motivating example; no company data is used.
