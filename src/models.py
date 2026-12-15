"""Shared K-means/GMM fitting and initialisation checks for both datasets."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score

SEEDS = [42, 7, 19, 31, 83]


def fit_candidates(X, max_k=6):
    rows, models = [], {}
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
        score = silhouette_score(X, model.labels_, sample_size=min(2000, len(X)), random_state=42)
        rows.append(dict(method='KMeans', k=k, silhouette=score, inertia=model.inertia_, bic=np.nan, converged=True))
        models['KMeans', k] = model
    # One component provides a baseline against forcing multiple GMM groups.
    for k in range(1, max_k + 1):
        model = GaussianMixture(n_components=k, covariance_type='full', n_init=5,
                                max_iter=500, reg_covar=1e-4, random_state=42).fit(X)
        rows.append(dict(method='GMM', k=k, silhouette=np.nan, inertia=np.nan,
                         bic=model.bic(X), converged=bool(model.converged_)))
        models['GMM', k] = model
    scores = pd.DataFrame(rows)
    km = scores[scores.method == 'KMeans']
    gm = scores[(scores.method == 'GMM') & scores.converged]
    if gm.empty:
        raise RuntimeError('No GMM candidate converged; inspect settings before reporting results.')
    selected = {'KMeans': int(km.loc[km.silhouette.idxmax(), 'k']),
                'GMM': int(gm.loc[gm.bic.idxmin(), 'k'])}
    return scores, {method: models[method, k] for method, k in selected.items()}


def assess_stability(X, selected):
    rows = []
    for method, original in selected.items():
        predictions = [original.predict(X)]
        for seed in SEEDS[1:]:
            model = clone(original).set_params(random_state=seed).fit(X)
            if method == 'GMM' and not model.converged_:
                raise RuntimeError(f'GMM stability fit did not converge at seed {seed}.')
            predictions.append(model.predict(X))
        for (i, a), (j, b) in combinations(enumerate(predictions), 2):
            rows.append({'method': method, 'seed_a': SEEDS[i], 'seed_b': SEEDS[j],
                         'adjusted_rand_index': adjusted_rand_score(a, b)})
    return pd.DataFrame(rows)
