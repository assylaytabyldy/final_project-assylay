# Spectral clustering findings

**Spectral clustering also selects four UCI groups, but they differ from the four K-means groups.** This comparison shows how the meaning of a group depends on the method and its settings.

## What was compared?

All three UCI methods use the same **12,330 visits**, six browsing columns, log transformation and standardisation. Purchases are excluded from fitting and group selection.

Spectral clustering connects visits with similar browsing records, then divides this network into groups. The main setting uses **30 nearest neighbours per visit**; 15, 60 and 120 provide sensitivity checks. All four full-data networks are connected.

A fixed-sample silhouette in the transformed browsing space selects the count within two to six groups. The primary search also extends to ten. Thirty neighbours is a working setting, not a proven optimum, and purchases do not determine it.

## Main finding

The primary setting selects **four groups in both ranges**, with purchase rates from **0.30% to 23.45%**.

The smallest group has **662 visits and two purchases**, with median one product page and zero recorded product duration. The group browsing across page types has **2,610 visits**, median 39.5 product pages and a **23.45% purchase rate**. These descriptions do not establish shopper intentions.

![Spectral selection and purchase rates](figures/selection_and_purchase_rates.png)

The dashed line shows the overall UCI rate. Error bars are 95% Wilson intervals, assuming independent outcomes and fixed groups. They omit uncertainty in choosing and fitting the groups. The [profile table](tables/profiles.csv) contains all group measurements.

## Comparison with K-means

Both methods below have four groups. The network measure uses the same 30-neighbour graph.

| Measure | K-means | Spectral |
| --- | ---: | ---: |
| Silhouette: higher means greater compactness and separation | 0.4424 | 0.4152 |
| Normalised cut: lower means stronger network separation | 0.1053 | 0.0094 |

**K-means gives more compact feature-space groups; spectral clustering separates its network better.** Silhouette can favour compact groups. Normalised cut measures weighted links crossing groups relative to network volume; it is not purchase accuracy and should not be compared across different networks.

The four-group assignments agree at **ARI 0.6996**, where one would mean matching groups. GMM's six-group result agrees with spectral at **0.8052**, although the counts differ. These are alternative summaries, not evidence of a universal winner.

## Stability and sensitivity

**Starting seeds:** all five tested seeds produce the same primary grouping, with mean pairwise ARI **1.0000**.

**Neighbourhoods:** 15 and 120 neighbours favour five groups; 30 and 60 favour four. At four groups, alternative neighbourhoods agree with the primary result at ARI **0.7656-0.9796**.

**Smaller samples:** three of ten 80% samples produce disconnected networks, separating pieces of 80, 74 and 75 visits. These runs are unavailable under the connected-network rule. **Mean ARI 0.9426 applies only to the seven usable runs** and must accompany the failed-check count.

Spectral clustering does not predict unseen rows here. Sample agreement therefore uses only sampled rows matched to their full-data assignments. K-means and GMM are rechecked on matching rows: their ten-run means are **0.9963** and **0.9670**. The earlier UCI check reassigned all rows, so its values answer a slightly different question.

**Preparation:** removing the log transformation gives spectral ARI **0.3996** against its primary result. Representation of browsing activity matters here too.

![Spectral profiles and sample stability](figures/profiles_and_stability.png)

## What this adds to the project

The browsing-purchase association appears under a third approach, while assignments and preferred counts change with modelling choices. K-means remains a practical compact summary under the selected preparation. Spectral clustering adds a network-based view and exposes sensitivity to network construction.

The contribution is showing which descriptions repeat and which depend on choices. It does not establish causal effects, permanent shopper types or a universally best algorithm.

## Reproduce and inspect

Run `python -m src.spectral` to regenerate this comparison. The full command, `python -m src.reproduce`, verifies its nine tables alongside the existing analyses. The [reproducibility guide](../../docs/reproducibility.md#spectral-clustering-settings) records exact settings.

Method reference: [scikit-learn spectral clustering documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html).
