# Online Shopping Behaviour

**How do browsing patterns relate to purchases, and how dependable are the groups we find?**

This Data Analysis and Visualisation project compares K-means, Gaussian mixture models (GMM) and spectral clustering on online shopping visits. The methods group visits using browsing information. Purchase rates are examined afterward.

The main study uses **12,330 UCI sessions**. A separate study repeats the K-means and GMM approach on **18,328 cosmetics-shop visits**, using different browsing measurements and newly fitted models.

## Start here

**[Start with the UCI notebook](notebooks/online_shopping_analysis.ipynb)** for the main analysis, followed by the [cosmetics notebook](notebooks/cosmetics_replication.ipynb) for the second study. Both use the Python modules in `src`.

| What you want to do | Open this |
| --- | --- |
| Read the results | [UCI findings](results/uci/findings.md), [cosmetics findings](results/cosmetics/findings.md) and [spectral findings](results/spectral/findings.md) |
| Explore the original UCI walkthrough | [UCI notebook](notebooks/online_shopping_analysis.ipynb) |
| Read the second study | [Cosmetics notebook](notebooks/cosmetics_replication.ipynb) |
| Understand the data and results | [Column guide](docs/data_dictionary.md) and [results guide](docs/interpretation.md) |
| Repeat the calculations | [Reproducibility guide](docs/reproducibility.md) |

## Main findings

**Browsing groups have different purchase rates.** In the UCI K-means analysis, rates range from **2.91% to 23.84%**. The cosmetics study finds a similar association, although its groups and sampling rules differ.

**Modelling choices matter.** K-means favours four UCI groups under the selected preparation, but removing the log transformation combines 74.6% of visits into one group. Counts-only and durations-only fits also change the group assignments. GMM's preferred count increases when its search range expands.

**There is no universal winner.** Spectral clustering also selects four UCI groups at its primary setting, but they differ from K-means. K-means has higher silhouette; spectral clustering separates its similarity network better. Three of ten spectral sample networks become disconnected.

Read the focused findings for [UCI](results/uci/findings.md), [cosmetics](results/cosmetics/findings.md) and [spectral clustering](results/spectral/findings.md).

## Run the project

Use **Python 3.12**. On macOS, open a terminal in this project folder and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.reproduce
```

If the environment is already installed and active, run only the last command. The recorded environment was Python 3.12.14 on macOS; Windows and Linux have not been tested.

The command checks the input files, runs the tests, repeats the analyses and compares **31 result tables** with the saved results. A successful check prints **PASS**. Verification uses a temporary folder that is removed when the command finishes. The reference results in `results` remain unchanged; no checkpoint files are saved.

The included data allows analysis without another download after package installation. Exact settings, optional commands and troubleshooting guidance are in the [reproducibility guide](docs/reproducibility.md).

## Explore browsing with t-SNE

The [browsing map](results/tsne/figures/browsing_map.png) shows the same visits coloured by each of the six browsing features. The [purchase map](results/tsne/figures/purchase_map.png) adds purchase outcomes afterwards. These are exploratory views, not comparisons of clustering performance.

Run `python -m src.tsne` to regenerate the maps. The [settings comparison](results/tsne/figures/settings_check.png) shows how the layout changes with perplexity and random initialisation. PNG images and exportable PDF figures are saved in `results/tsne/figures`. This optional visualisation has its own command and is not part of the 31-table clustering verification.

The [four-colour K-means map](results/tsne/figures/kmeans_groups.png) illustrates the existing browsing groups on the same t-SNE coordinates. To redraw saved maps without recomputing t-SNE, run `python -m src.tsne --plots-only`.

## Project folders

| Folder | Contents |
| --- | --- |
| `data` | Original UCI data, the prepared cosmetics sample and source details |
| `docs` | Column definitions, interpretation and reproduction instructions |
| `notebooks` | Explanations, executable analysis and saved outputs |
| `src` | Data preparation, shared models (`models.py`), analysis and verification code |
| `results` | Saved findings, tables, figures and model summaries, grouped by analysis |
| `tests` | Checks of data handling and key calculations |

Notebook reruns and optional map regeneration can write to `rerun_results/`. This local folder is ignored by Git. Within `results/`, each analysis keeps its figures beside its tables. Dataset `source.json` files record attribution and fingerprints; analysis `summary.json` files store settings and measurements used by the code. Neither is a training checkpoint.

## Scope and attribution

This is a descriptive study of completed visits. It does not prove why people buy, predict purchases in real time, or establish permanent shopper types. **Neither Revenue nor PageValues is used to form or select the UCI groups.**

The [UCI data guide](data/README.md) and [cosmetics data guide](data/cosmetics/README.md) give source credits and usage terms. Academic references are listed below. No open-source license has been chosen for the project code.

Code and drafting were prepared with AI assistance. The author should review the work and follow the course's disclosure requirements.

## References

[1] Sakar, C., and Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5F88Q).

[2] Moe, W. W. (2003). Buying, searching, or browsing: Differentiating between online shoppers using in-store navigational clickstream. Journal of Consumer Psychology, 13(1-2), 29-39. [Article DOI](https://doi.org/10.1207/S15327663JCP13-1&2_03).

[3] Sakar, C. O., Polat, S. O., Katircioglu, M., and Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. Neural Computing and Applications, 31, 6893-6908. [Article DOI](https://doi.org/10.1007/s00521-018-3523-0).

[4] Jiang, Q. (2025). Purchase intention analysis of online shoppers based on machine learning and K-means clustering. Proceedings of ICDSE, 259-264. [Paper DOI](https://doi.org/10.5220/001368610004670).

[5] scikit-learn documentation. [Clustering](https://scikit-learn.org/stable/modules/clustering.html).

[6] scikit-learn documentation. [Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html).

[7] SciPy documentation. [BinomTestResult.proportion_ci, Wilson method](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).

[8] Kechinov, M., and REES46 Marketing Platform. eCommerce Events History in Cosmetics Shop. October 2019 file, accessed November 28, 2026. [Kaggle dataset](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop); [REES46](https://rees46.com/); [original files](https://data.rees46.com/).

[9] scikit-learn documentation. [SpectralClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html).
