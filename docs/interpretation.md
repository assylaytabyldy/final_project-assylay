# Understanding the results

**Browsing groups have different purchase rates, but the groups depend on the analysis choices.** This guide explains how to read the evidence behind that finding.

## The main result

The UCI K-means analysis selects four groups. Short visits with few product pages have a **2.91% purchase rate**; visits involving all page types have a **23.84% rate**.

The groups were formed without purchase information. These differences show an association, not proof that encouraging more browsing would cause more purchases. Read the [UCI findings](../results/uci/findings.md) for the group descriptions.

## Reading the charts

### Browsing distributions

The [histograms](../results/uci/figures/distributions.png) show common and unusual activity levels. A log transformation compresses large values so the main patterns are easier to see.

The [purchase comparison curves](../results/uci/figures/purchase_distributions.png) compare browsing among visits with and without purchases. Each curve has equal total area. Compare their shapes; their heights do not show the number of buyers.

### Choosing the number of groups

The [selection charts](../results/uci/figures/model_selection.png) compare the tested counts. For K-means, higher **silhouette** means more compact, separated groups under the chosen distance measure. The elbow shows how extra groups reduce distances within groups.

For GMM, lower **BIC** indicates a better balance between fit and complexity. BIC and silhouette measure different things and cannot be compared numerically as one performance score.

### Describing the groups

The [profile heatmap](../results/uci/figures/cluster_profiles.png) shows mean transformed measurements above or below the dataset average. The profile tables show medians, or middle values, in the original units. These are different summaries.

Cluster numbers are labels, not rankings, and do not match across models. Names such as “short visits” describe observations. Names such as “loyal customers” or “confused shoppers” would require additional evidence.

### Comparing purchases

The [purchase-rate chart](../results/uci/robustness/figures/purchase_intervals.png) shows the percentage purchasing in each group. The dashed line is the dataset's overall rate.

The error bars are **95% Wilson intervals**. They describe uncertainty while treating the fitted groups as fixed and assuming independent outcomes. They do not include uncertainty about choosing and fitting the groups.

### Understanding GMM membership

The [membership chart](../results/uci/figures/gmm_membership.png) shows whether GMM assigns a visit mostly to one group or spreads its probability across several. **Group-membership probability is not purchase probability.**

## Checking whether the groups repeat

The [stability chart](../results/uci/robustness/figures/subsampling_stability.png) shows agreement after refitting on ten samples of 80% of visits. Agreement uses the **adjusted Rand index (ARI)**: one means matching groups, allowing for different label numbers; near zero means agreement around chance.

The main UCI check gives mean ARI **0.996 for K-means** and **0.967 for GMM**. Removing the log transformation reduces K-means agreement to **0.150**. GMM also changes when covariance regularisation, a setting that prevents extremely narrow components, changes.

The [assignment overlap](../results/uci/robustness/figures/representation_transitions.png) shows where the original K-means visits move when the log transformation is removed. Each row gives percentages within an original group. The two lowest-rate primary groups almost entirely merge into the same unlogged group. The [representation profiles](../results/uci/robustness/tables/representation_profiles.csv) show the resulting group sizes, purchase rates and medians in the original units.

GMM favours six components when six is the maximum and ten when ten is the maximum. There is no settled count. Extra components can describe concentrations of zeros without identifying real shopper intentions.

**Repeating well under one setup does not mean the setup is universally correct.** These checks measure consistency, not purchase-prediction accuracy.

## Understanding the extra comparisons

**Spectral clustering** also selects four UCI groups at its primary setting, but their agreement with K-means is **0.6996**. K-means has higher silhouette; spectral clustering separates its similarity network better at the same group count. Neither criterion establishes a universal winner.

Three of ten spectral sample networks are disconnected. Its mean stability of **0.9426 applies only to the seven usable samples**. See the [spectral findings](../results/spectral/findings.md) for the neighbourhood checks and the different sampled-row comparison.

**The cosmetics study** finds purchase rates of **0.71%, 5.30% and 19.98%** in its three-group K-means summary. Expanding the search slightly favours eight groups. Also, **76.29% of visits have one product view** and identical model inputs, helping explain high separation and agreement scores.

The [cosmetics findings](../results/cosmetics/findings.md) repeat the broad association using new features and models. Different tracking and sampling rules prevent direct comparison of store purchase rates or universal group labels.

## Exploring browsing with t-SNE

The [browsing map](../results/tsne/figures/browsing_map.png) compresses the six prepared features into two dimensions. Each dot represents a visit. All six panels share exactly the same coordinates; only the colour changes. Use the panels to explore where low or high page counts and recorded durations appear. Colour bars show original values with log spacing, so read their labels rather than assuming equal numeric steps.

The [purchase map](../results/tsne/figures/purchase_map.png) shows purchasing and non-purchasing visits separately on the same background. Purchases did not influence the map. There are many more non-purchasing visits, and dots overlap, so colour density is not a local purchase probability. Mixed areas show that nearby browsing summaries can have different outcomes.

The [settings comparison](../results/tsne/figures/settings_check.png) changes perplexity, the neighbourhood-scale setting, and the random starting layout. Coordinates are not aligned between these panels. Their purpose is to show how the picture depends on settings, not identify the best clustering algorithm. t-SNE does not assign cluster labels, and visually separated islands do not establish distinct customer types. The axes have no direct interpretation as time, activity or purchase likelihood.

The [four-colour map](../results/tsne/figures/kmeans_groups.png) uses the same primary t-SNE coordinates, coloured by the four existing K-means groups. K-means is fitted on the six prepared browsing features, not on the two map coordinates. Group numbers match the main analysis; colours identify memberships rather than rank groups. One group can occupy several islands and different groups may overlap. The figure illustrates assignments and does not independently validate them.

Method reference: [scikit-learn t-SNE documentation](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html).

## Using the findings responsibly

The groups suggest questions to investigate, such as whether visitors with short sessions find relevant products. They cannot explain why someone leaves or show that discounts or website changes would improve sales. Those ideas need additional evidence and a controlled experiment.
