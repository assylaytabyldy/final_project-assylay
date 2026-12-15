# Cosmetics shopping dataset

This dataset describes visits to an online cosmetics store in **October 2019**. It provides a second setting for exploring the relationship between browsing and purchases.

## What the file contains

The prepared file, [sessions.csv](sessions.csv), contains **18,328 visits**, with one visit per selected user identifier. **481 visits included a purchase**, giving a purchase rate of **2.62%**.

The original download contains more than four million actions, including product views, cart changes and purchases. The prepared file combines selected actions into one row per visit. Original user and session identifiers are not included.

## What do the columns mean?

**Product views (`product_views`)** counts how many times products were viewed. Viewing the same product again adds another view.

**Different products viewed (`distinct_products`)** counts the different products seen during the visit. Repeated views of the same product do not increase this count.

**Time between views (`view_span_seconds`)** measures the seconds between the first and last product views. A visit with one view has a value of zero. This is not exact time spent looking at products.

**Purchase outcome (`Revenue`)** records whether a purchase occurred. `True` means a purchase and `False` means no purchase. It does not record money spent.

## How the sample is used

The first three columns form the browsing groups. **Purchase outcomes are compared only afterward.** The sample was also selected without using purchase outcomes.

Eligible visits have at least one product view, with all recorded actions between October 2 and October 30. The features describe completed visits and can include views after purchasing, so this is not a prediction of future purchases.

The [preparation guide](../../docs/reproducibility.md#cosmetics-extension) gives the exact selection rules and commands to recreate the sample.

## Source and use

**Source:** Mikhail Kechinov's [eCommerce Events History in Cosmetics Shop](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop), provided by [REES46 Marketing Platform](https://rees46.com/). The October file was downloaded on November 28, 2026.

The dataset page permits free use with credit to both the dataset page and REES46. The large original download is not included in this repository. File details are recorded in [source.json](source.json).
