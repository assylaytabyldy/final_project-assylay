# UCI shopping findings

**Browsing groups have different purchase rates, but their exact membership depends on the modelling choices.** These are measured results from the saved analysis, not expected outcomes from the proposal.

## Data at a glance

The analysis retains all **12,330 visits**. There are no missing cells, and **1,908 visits include a purchase**, giving an overall rate of **15.47%**.

There are 125 repeated rows after the first instance. They are retained because different visits can have identical recorded measurements. Positive page counts with zero recorded time occur in 135 administrative, 226 informational and 717 product-related cases. These are recording limitations, not automatic proof of invalid visits.

## K-means: four browsing groups

Four groups give the highest sampled silhouette in both the two-to-six and two-to-ten searches. The calculation uses a fixed sample of 2,000 visits.

| Browsing description | Visits | Purchase rate |
| --- | ---: | ---: |
| Administrative and product browsing | 4,086 | 20.07% |
| Browsing across all page types | 2,194 | 23.84% |
| Short visits with few product pages | 1,649 | 2.91% |
| Mainly product browsing | 4,401 | 11.75% |

The all-page-types group has a median of **43 product pages**, compared with **two** in the short-visit group. The names describe observations, not motives or permanent shopper types.

Assignments are highly consistent across five starting seeds: mean adjusted Rand index (ARI) is **0.9998**, where one means matching groups. This does not make the groups independent of preparation choices.

## GMM: no settled component count

GMM selects **six components within a one-to-six search**, then **ten within a one-to-ten search**. The preferred count reaches the upper boundary in both cases. Extra components may describe skewness and zeros rather than additional human intentions.

The six-component model is kept as the original-range comparison. Purchase rates range from **0.29% to 24.26%**. The lowest-rate group contains 701 visits and two purchases, with median product duration zero.

Mean seed agreement is **0.9656 at six components** and **0.9094 at ten**. K-means and the six-component GMM agree at ARI **0.6161**, so they share some structure but produce different assignments.

For GMM, **13.93% of visits** have a highest membership probability below 0.8. This is a descriptive threshold for ambiguous group membership, not a probability of purchasing or a validated confidence boundary.

## What the robustness checks show

Mean agreement after refitting on ten 80% samples is **0.9961 for K-means** and **0.9670 for GMM**, using all original rows for comparison. However, removing the log transformation reduces K-means agreement to **0.1496**. GMM also changes with covariance regularisation.

Removing logs merges nearly all visits from the short and mainly-product groups into a single group of 9,200 visits (74.6% of all visits), with a purchase rate of 12.43%. The smallest unlogged group contains 315 visits, with a median of 193 product pages and a purchase rate of 32.70%. The [assignment overlap](robustness/figures/representation_transitions.png) shows which visits move together.

The [feature comparison](robustness/tables/representation_comparison.csv) also compares counts-only and durations-only inputs. Relative to the six logged features, the K-means ARIs are 0.5446 and 0.8431, respectively, while GMM gives 0.7000 and 0.6524. These checks hold the group counts fixed and describe the same original visits.

The key distinction is **repeatability under one setup versus sensitivity to the setup itself**. The [results guide](../../docs/interpretation.md) explains the charts, and the supporting tables below provide the detailed evaluation.

## What spectral clustering adds

The [spectral comparison](../spectral/findings.md) also selects four groups at its primary setting, but agreement with K-means is **0.6996**. K-means has higher silhouette; spectral clustering has lower normalised cut on the same network at four groups. These criteria answer different questions.

Three of ten smaller spectral networks become disconnected. Mean spectral stability of **0.9426 applies only to the seven usable runs**, using matching sampled rows. This is not the same comparison as the earlier all-row check.

## What can be concluded?

K-means gives a practical summary under the chosen preparation. GMM and spectral clustering reveal alternative groupings and further sensitivity. **No method is established as universally best.**

The groups can suggest browsing experiences to investigate. They do not explain why visitors buy or leave, establish causal effects, or justify discounts without further evidence and testing.

## Supporting results

The [main summary](summary.json), [cluster profiles](tables/kmeans_profiles.csv), [expanded search](range_sensitivity/summary.json) and [robustness summary](robustness/summary.json) contain the saved measurements. [Source details](../../data/source.json) identify the original input file.

If the data or settings change, rerun the analysis and update this written summary from the new results.
