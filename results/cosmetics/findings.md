# Cosmetics shopping findings

**More extensive browsing accompanies higher purchase rates in this sample.** The second study repeats the broad UCI association, while showing different group counts and limitations.

## What was analysed?

The sample contains **18,328 visits** to a cosmetics store in October 2019, with one selected visit per tracked user. **481 visits include a purchase**, giving an overall rate of **2.62%**.

K-means and GMM use product-view count, different products viewed and seconds between first and last product views. Inputs are log-transformed and standardised. **Purchase information is used only after grouping.**

The models are fitted separately because these measurements differ from UCI. The [dataset guide](../../data/cosmetics/README.md) explains the columns and sample preparation.

## The three-group K-means summary

Within the planned two-to-six search, K-means selects three groups. A median is the middle value within a group.

| Browsing description | Visits | Purchase rate |
| --- | ---: | ---: |
| Minimal browsing | 14,049 | 0.71% |
| Moderate browsing | 3,228 | 5.30% |
| More extensive browsing | 1,051 | 19.98% |

**Minimal browsing** has median one product view and zero seconds between views. **Moderate browsing** has median two views and a 142-second span. **More extensive browsing** has median nine views and a 1,185-second span.

The names describe activity, not intentions. The purchase differences do not prove that causing more browsing would increase purchases.

![Cosmetics purchase rates after clustering](figures/purchase_rates.png)

The dashed line shows the overall rate. Error bars are 95% Wilson intervals, assuming independent outcomes and fixed groups. They omit uncertainty in selecting the groups. Exact counts and intervals are in the [profile table](tables/profiles.csv).

## Why three is not a settled answer

The three-group silhouette is **0.8668**, almost equal to **0.8667 for six groups**. Expanding the search to ten slightly favours **eight groups at 0.8688**. Three is a compact summary within the planned range, not a proven number of shopper types.

GMM selects six components when six is the maximum and ten when ten is the maximum. Its six-component purchase rates range from **0.70% to 23.35%**.

## How well the results repeat

Agreement uses the adjusted Rand index (ARI), where one means matching groups. These values measure consistency, not purchase-prediction accuracy.

| Check | K-means ARI | GMM ARI |
| --- | ---: | ---: |
| Mean across starting seeds | 0.9999 | 0.9845 |
| Mean across ten 80% samples | 0.9990 | 0.9783 |
| Remove the log transformation | 0.1115 | 0.9732 |

The checks keep group counts fixed. High repeatability under the primary setup coexists with strong K-means sensitivity to the log transformation.

## Important limitations

**76.29% of visits have exactly one product view.** Their inputs are identical: one view, one product and zero seconds between views. This concentration helps explain high separation and agreement scores; it does not make this clustering better than UCI.

View count and distinct-product count partly measure the same activity. GMM approximates these counts and zero-heavy values with Gaussian components, which need not represent real intentions.

View span is not exact reading time. Features describe completed visits and can include views after purchasing. Tracking may be incomplete, duplicate events may exist, and different identifiers do not guarantee different people.

The studies use different measurements and selection rules. Their overall rates cannot rank the stores, and their cluster labels do not identify matching groups. This repeats the analysis approach rather than validating the trained UCI model unchanged.

## Source

The dataset is [eCommerce Events History in Cosmetics Shop](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop), provided by [REES46 Marketing Platform](https://rees46.com/). Original files are available in [the provider's dataset directory](https://data.rees46.com/).
