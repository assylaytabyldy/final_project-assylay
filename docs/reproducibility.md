# How to run the project again

**The main command repeats the analysis and checks its results.** You do not need to enter model settings manually or download the datasets again after installing the packages.

## 1. Open the project

Open the folder containing `README.md`, `requirements.txt`, `src` and `data` in VS Code. Choose **Terminal → New Terminal** and run the commands from that folder.

Use **Python 3.12**. The recorded environment was Python 3.12.14 on macOS with Apple silicon. Windows and Linux have not been tested.

## 2. Install the packages

If the project's Python environment is already installed and active, skip to step three. Otherwise, on macOS with Python 3.12 installed, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This creates a separate environment and installs the recorded package versions. Installation requires internet access; the included UCI file and prepared cosmetics sample allow subsequent analysis without another data download.

## 3. Run the verification

```bash
python -m src.reproduce
```

The command checks the data and package versions, runs the tests, repeats the UCI, cosmetics and spectral analyses, and compares **31 result tables** with the saved results. It also checks selected group counts.

Verification writes fresh outputs to a temporary folder and removes it when the command finishes. Saved reference results in `results` remain unchanged. No checkpoint or status files are created.

## 4. Read the result

**PASS** means the checked tables match within the allowed rounding tolerance and the checked group counts and file fingerprints match. The command prints PASS in the terminal; it does not save a status file.

**FAIL** in the terminal means a check did not pass; the command exits with an error. Read the error message and check the Python version, installed packages and input files before changing the analysis. Reference results are not silently replaced.

Charts may differ in fonts or pixels. Numerical checks use relative tolerance **0.000001** and absolute tolerance **0.00000001**. Cross-computer differences remain possible. Reproducing a calculation does not prove its interpretation is correct.

## What keeps the run repeatable?

**Input files:** SHA-256 checksums act as file fingerprints and detect changes. The UCI CSV is in `data/Original dataset`; the cosmetics sample is `data/cosmetics/sessions.csv`. Their respective `source.json` files record the sources and fingerprints.

**Preparation:** the code applies `log(1 + x)` to reduce the influence of large values, then standardises the inputs to comparable scales. Purchases are excluded from clustering and selection. The main UCI analysis retains every session, including repeated rows.

**Random choices:** fixed seeds control sampling and model initialisation. The settings below are recorded for reference; the scripts apply them automatically.

## K-means and GMM settings

**K-means** tests two to six groups, then expands to ten. Each fit uses 20 initialisations and seed 42. The highest silhouette on a fixed 2,000-session sample selects the count; the elbow plot provides context.

**GMM** tests one to six components, then expands to ten. Each fit uses full covariance matrices, five initialisations, up to 500 iterations, seed 42 and covariance regularisation of 0.0001. Selection uses the lowest BIC among converged fits.

**Repeated fits** use seeds 42, 7, 19, 31 and 83. Sample checks use ten 80% samples with seeds 100-109. Preparation is refitted within each sample, group counts stay fixed, and assignments are compared on all original rows. Model fitting uses one numerical-library thread.

**Sensitivity checks** remove the log transformation in both studies. UCI also checks five silhouette samples, removal of repeated predictor rows, and GMM regularisation of 0.000001, 0.0001 and 0.01. The UCI evaluation also compares four representations at fixed group counts: all six logged inputs, all six without logs, logged counts only, and logged durations only. It records ARI, purchase rates, original-unit medians and assignment overlaps. Purchase-rate intervals use the 95% Wilson method with fitted groups held fixed.

## Spectral clustering settings

The spectral comparison uses the same six UCI browsing inputs. The primary network connects each visit to its **30 nearest neighbours**, excluding itself. Connections are symmetric: mutual links have weight one; one-way links have weight one half. Sensitivity settings use 15, 60 and 120 neighbours.

The implementation uses `SpectralClustering` with a precomputed network, normalised Laplacian, ARPACK tolerance 0.000001, and K-means label assignment with 20 initialisations and seed 42. It tests two to six groups at every neighbourhood and up to ten at the primary setting. Highest silhouette on the same 2,000-session sample selects the count, with smaller counts breaking ties. Five silhouette samples check the primary setting.

Further checks use the five initialisation seeds, ten 80% samples and a version without log transformation. Preparation and the network are rebuilt for each sample. **Disconnected sample networks are recorded as unavailable.** Their count must accompany the mean stability of usable runs. Solver warnings stop a fit rather than being hidden.

Spectral clustering does not predict unseen rows here, so sample agreement uses only matching sampled rows. Fresh K-means and GMM checks use those same rows for context. A fixed-four-group comparison also reports silhouette and normalised cut on the same network. Normalised cut measures network separation, not purchase accuracy, and should not be compared across different networks.

Nine tables record network checks, model selection, silhouette samples, seed stability, sensitivity, subsampling, profiles and two method comparisons.

## Cosmetics extension

**Rebuilding the sample is optional.** The prepared sample is already included. The original October file contains 4,102,283 events from 399,664 tracked user identifiers.

### How the sample was prepared

1. Select 20,000 user identifiers uniformly without replacement, using seed 42. Read all their October events across every file chunk.
2. Exclude events missing user or session identifiers; the original file contains 637 such rows. Keep cart and purchase events when determining each session's observed boundaries.
3. Keep sessions with at least one product view and all observed events within October 2-30 UTC. Excluding boundary days reduces monthly truncation risk but cannot prove tracking is complete.
4. Choose one eligible session per sampled user using the smallest SHA-256 value of `42:user_id:user_session`. Exclude users without an eligible visit. Purchases never determine selection.
5. Calculate browsing columns from product views, record whether a purchase occurred, and remove user and session identifiers from the prepared file.

The result is **18,328 visits**, including **481 purchases**. This samples users and then visits, rather than sampling every store visit equally. Different tracked identifiers do not guarantee different people.

Identical events are retained because no event ID distinguishes real repeats from logging duplicates. Missing brands or categories are irrelevant to the required columns. Features describe completed visits and can include views after purchasing.

### Rebuild only if needed

```bash
mkdir -p data/cosmetics/raw
curl --fail --location --retry 2 https://data.rees46.com/datasets/cosmetics/2019-Oct.csv.gz -o data/cosmetics/raw/2019-Oct.csv.gz
python -m src.prepare_cosmetics --raw data/cosmetics/raw/2019-Oct.csv.gz
python -m src.cosmetics
```

The download is about 83 MiB compressed and is excluded from Git. Preparation checks its fingerprint before processing. [Source details](../data/cosmetics/source.json) record both fingerprints. Processing in chunks of 250,000 and 100,003 rows produced the same sample fingerprint in the recorded check.

These optional commands regenerate the cosmetics sample and results. The main verification command instead uses temporary outputs and removes them after the check.

The [cosmetics data guide](../data/cosmetics/README.md#source-and-use) credits the Kaggle dataset and REES46 and explains usage terms. The separately fitted cosmetics models do not validate the trained UCI models unchanged.

## Reproduce the t-SNE maps

```bash
python -m src.tsne --output rerun_results/tsne
```

This separate command recreates the exploratory maps without changing the reference images in `results/tsne`. Use `python -m src.tsne` to regenerate those reference images. The main 31-table clustering verification does not run or verify this optional visualisation.

All 12,330 UCI visits enter the map through the same six log-transformed and standardised browsing features. Revenue, PageValues and clustering assignments do not enter fitting. No outcome balancing or oversampling is used.

The primary map uses perplexity 30 and seed 42. Sensitivity runs use perplexities 10 and 50 at seed 42, and perplexity 30 at seed 7. Every run uses random initialisation, automatic learning rate, 1,500 maximum iterations, early exaggeration 12, Euclidean distance and the Barnes–Hut method with angle 0.5. Both job count and numerical-library thread count are one. Random initialisation allows the seed comparison to examine different starting layouts.

The script records the data fingerprint, package version, settings, final KL diagnostic and iterations in `summary.json`. Each coordinate CSV has a zero-based source-row index, preserving the original CSV row order. The four settings are fixed in advance, not selected using purchase separation or the most attractive plot. Coordinates may differ across package versions or platforms.

The output includes four figures in PNG and PDF format. Colour bars on the browsing maps use log spacing but show original feature values. The outcome panels use the same coordinates and scales. Axes have no business units; apparent island sizes, gaps and densities should not be interpreted as distinct shopper types or purchase probabilities.

## Other useful commands

To regenerate a specific set of reference results, run the relevant command from the project folder:

| Command | What it regenerates |
| --- | --- |
| `python -m src.analysis` | Main UCI results |
| `python -m src.analysis --max-k 10 --output results/uci/range_sensitivity` | Expanded UCI group-count search |
| `python -m src.evaluation` | UCI robustness checks and purchase intervals |
| `python -m src.spectral` | Spectral comparison |
| `python -m src.cosmetics` | Cosmetics analysis |
| `python -m src.report_review` | Final report figures, transformation search and matched-sample graph checks |

The report command reads the saved result tables and t-SNE coordinates. It writes its figures, `transformation_search.csv` and `diagnostics.json` to `rerun_results/report/`. The 31-table verification covers the main clustering analyses. The report command regenerates the additional checks separately.

Written interpretations are snapshots of the saved analysis. Review them whenever data or model settings change.

### Redraw maps without rerunning t-SNE

Run `python -m src.tsne --plots-only` to reuse the saved coordinates after checking the input fingerprint and row order. This also regenerates the four-colour K-means overlay. The overlay refits the main four-group K-means specification (20 initialisations, seed 42) on the six preprocessed features; it does not cluster the map coordinates. The main analysis selects four groups; the overlay fixes that count to illustrate those assignments.
