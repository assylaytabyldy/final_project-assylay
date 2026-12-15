# Understanding the columns

Each row in the UCI dataset describes one shopping visit. There are **18 columns**. Only the six browsing columns below are used to form the groups; **Revenue is examined afterward**.

## Browsing activity: the six model inputs

### Administrative pages

**Administrative** counts visits to account-related or administrative pages used by shoppers. It does not mean a website administrator's dashboard. The source does not list the exact pages included.

**Administrative_Duration** gives the total recorded time on these pages.

### Information pages

**Informational** counts visits to information pages, such as pages about the store. The exact page mapping is not available in the public data.

**Informational_Duration** gives the total recorded time on these pages.

### Product pages

**ProductRelated** counts visits to product-related pages.

**ProductRelated_Duration** gives the total recorded time on these pages.

A positive page count can have zero recorded duration. This does not mean the page was never viewed. The project keeps the original time scale because UCI's variable table does not specify units. Recorded duration also does not prove continuous attention.

## Purchase outcome

**Revenue** tells us whether a purchase occurred during the visit: `True` means yes and `False` means no. It does not contain the amount spent.

This column is kept out of model fitting and group selection. It is used afterward to calculate purchase rates.

## Website measurements not used for clustering

**BounceRates** measures how often visits entering the associated pages end without another analytics request.

**ExitRates** measures how often views of the associated pages are the last pageviews of a visit.

These are page-based rates, not yes-or-no labels for this individual visit. Their values are fractions: **0.05 means 5%**. Public documentation does not fully specify how page measurements are combined for each session.

**PageValues** is a transaction-related value assigned to pages visited before purchases. It is not the amount this visitor spent. It is excluded so the groups focus on browsing activity.

## Visit details not used for clustering

**SpecialDay** is a score from zero to one showing closeness to a defined shopping-related special period. Higher means closer, not more likely to purchase.

**Month** records the month of the visit as a text category.

**OperatingSystems** identifies the visitor's operating system using a category code.

**Browser** identifies the browser using a category code.

**Region** identifies a geographic region using a category code.

**TrafficType** identifies a traffic source using a category code.

These four coded columns contain labels, not quantities or rankings. Public documentation does not provide reliable names for every code, so their meanings should not be guessed.

**VisitorType** describes a new, returning or other visitor. Returning does not necessarily mean a previous buyer.

**Weekend** records whether the visit occurred on a weekend, using `True` or `False`.

## Sources and related guides

Definitions follow the [UCI dataset documentation](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).

The [cosmetics guide](../data/cosmetics/README.md#what-do-the-columns-mean) explains the second dataset's four columns. The [results guide](interpretation.md) explains how the measurements are used in the charts.
