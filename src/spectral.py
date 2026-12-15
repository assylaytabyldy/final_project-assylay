"""Outcome-blind spectral-clustering comparison on the original UCI sessions.

Run: python -m src.spectral
All fits use the same six browsing features as the main analysis. Spectral
clustering has no predict method: subsample ARI is calculated only on the rows
that were actually refitted, with matched-row K-means/GMM checks for context.
"""
import argparse
import hashlib
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse.csgraph import connected_components
from sklearn.base import clone
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.models import SEEDS, fit_candidates
from src.analysis import ROOT, FEATURES, SHORT, load_data, prepare_features, cluster_summary, save_figure
from src.evaluation import wilson_interval

PRIMARY_NEIGHBORS = 30
NEIGHBORS = [15, 30, 60, 120]


def make_graph(X, neighbors):
    """Symmetric connectivity graph; neighbors excludes the observation itself."""
    if not 1 <= neighbors < len(X):
        raise ValueError('Neighbor count must be positive and smaller than the sample.')
    directed = kneighbors_graph(X, n_neighbors=neighbors, mode='connectivity',
                               include_self=False, n_jobs=1)
    graph = ((directed + directed.T) * .5).tocsr()
    components, labels = connected_components(graph, directed=False)
    return graph, {'connected_components': int(components),
                   'smallest_component': int(np.bincount(labels).min()),
                   'undirected_edges': int(graph.nnz // 2)}


def spectral_labels(graph, k, seed=42):
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError('Disconnected similarity graph: inspect it before interpreting spectral groups.')
    model = SpectralClustering(n_clusters=k, affinity='precomputed',
        eigen_solver='arpack', eigen_tol=1e-6, assign_labels='kmeans', n_init=20,
        random_state=seed, n_jobs=1)
    # Do not silently report fits with solver/convergence warnings.
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        labels = model.fit_predict(graph)
    if len(np.unique(labels)) != k:
        raise RuntimeError('Spectral fit did not produce the requested number of groups.')
    return labels


def normalized_cut(graph, labels):
    """Sum of cut weight / volume per cluster; compare only on the same graph."""
    degree = np.asarray(graph.sum(axis=1)).ravel()
    value = 0.0
    for label in np.unique(labels):
        inside = labels == label
        volume = degree[inside].sum()
        if volume <= 0:
            raise ValueError('A group has no incident edge weight.')
        value += float(graph[inside][:, ~inside].sum() / volume)
    return value


def select_count(scores, neighbors=PRIMARY_NEIGHBORS, max_k=6):
    subset = scores.loc[(scores.neighbors == neighbors) & (scores.k <= max_k)]
    if subset.empty or not np.isfinite(subset.silhouette).all():
        raise ValueError('Missing or invalid silhouette scores.')
    # Outcomes never enter this criterion. On a tie, prefer the smaller k.
    return int(subset.sort_values(['silhouette', 'k'], ascending=[False, True]).iloc[0].k)


def matched_ari(full_labels, source_rows, subset_labels):
    """Compare a subsample against the corresponding rows of the full fit."""
    if len(source_rows) != len(subset_labels) or len(set(source_rows)) != len(source_rows):
        raise ValueError('Require one label per unique source row.')
    return float(adjusted_rand_score(np.asarray(full_labels)[source_rows], subset_labels))


def run_spectral(data_path=None, output_dir=None):
    path = Path(data_path or ROOT / 'data/Original dataset/online_shoppers_intention.csv')
    out = Path(output_dir or ROOT / 'results/spectral')
    for folder in ['tables', 'figures']:
        (out / folder).mkdir(parents=True, exist_ok=True)
    df = load_data(path)
    X, _ = prepare_features(df)
    scores, graph_rows, assignments, graphs = [], [], {}, {}
    print(f'Spectral comparison: {len(df):,} UCI sessions, six browsing inputs.', flush=True)
    with threadpool_limits(limits=1):
        for neighbors in NEIGHBORS:
            graph, audit = make_graph(X, neighbors)
            graphs[neighbors] = graph
            graph_rows.append(dict(neighbors=neighbors, **audit))
            candidates = range(2, 11) if neighbors == PRIMARY_NEIGHBORS else range(2, 7)
            for k in candidates:
                labels = spectral_labels(graph, k)
                assignments[neighbors, k] = labels
                counts = np.bincount(labels)
                scores.append(dict(neighbors=neighbors, k=k,
                    silhouette=float(silhouette_score(X, labels, sample_size=2000, random_state=42)),
                    normalized_cut=normalized_cut(graph, labels),
                    smallest_group=int(counts.min()), largest_group=int(counts.max())))
            print(f'  Finished {neighbors}-neighbor candidate fits.', flush=True)
        scores = pd.DataFrame(scores)
        k = select_count(scores)
        wider_k = select_count(scores, max_k=10)
        graph = graphs[PRIMARY_NEIGHBORS]
        labels = assignments[PRIMARY_NEIGHBORS, k]
        # Same data and settings as the original two-method comparison.
        _, baseline_models = fit_candidates(X, 6)
        all_labels = {name: model.predict(X) for name, model in baseline_models.items()}
        all_labels['Spectral'] = labels
        predictions = {42: labels}
        for seed in SEEDS[1:]:
            predictions[seed] = spectral_labels(graph, k, seed)
        seeds = pd.DataFrame([dict(seed_a=a, seed_b=b,
            ari=adjusted_rand_score(predictions[a], predictions[b]))
            for a, b in combinations(SEEDS, 2)])

        silhouette_samples = []
        for candidate in range(2, 11):
            for seed in SEEDS:
                silhouette_samples.append(dict(k=candidate, sample_seed=seed,
                    silhouette=silhouette_score(X, assignments[PRIMARY_NEIGHBORS, candidate],
                                                sample_size=2000, random_state=seed)))
        sensitivity = []
        for neighbors in NEIGHBORS:
            chosen = select_count(scores, neighbors)
            sensitivity.append(dict(setting=f'neighbors={neighbors}', fixed_k=k,
                selected_k_within_2_6=chosen,
                ari_fixed_k=adjusted_rand_score(labels, assignments[neighbors, k]),
                ari_reselected_k=adjusted_rand_score(labels, assignments[neighbors, chosen])))
        raw_scaled = StandardScaler().fit_transform(df[FEATURES])
        raw_graph, raw_audit = make_graph(raw_scaled, PRIMARY_NEIGHBORS)
        raw_labels = spectral_labels(raw_graph, k)
        sensitivity.append(dict(setting='without_log', fixed_k=k,
            selected_k_within_2_6=np.nan, ari_fixed_k=adjusted_rand_score(labels, raw_labels),
            ari_reselected_k=np.nan))

        subsamples = []
        for seed in range(100, 110):
            rows = np.random.default_rng(seed).choice(len(df), int(.8*len(df)), replace=False)
            train_X, _ = prepare_features(df.iloc[rows])
            train_graph, audit = make_graph(train_X, PRIMARY_NEIGHBORS)
            fitted = {'Spectral': spectral_labels(train_graph, k)
                      if audit['connected_components'] == 1 else None}
            for name, template in baseline_models.items():
                model = clone(template).fit(train_X)
                if hasattr(model, 'converged_') and not model.converged_:
                    raise RuntimeError('GMM subsample fit did not converge.')
                fitted[name] = model.predict(train_X)
            for method, prediction in fitted.items():
                subsamples.append(dict(method=method, sample_seed=seed, sessions=len(rows),
                    graph_components=audit['connected_components'] if method == 'Spectral' else np.nan,
                    smallest_graph_component=audit['smallest_component'] if method == 'Spectral' else np.nan,
                    status='disconnected_graph' if prediction is None else 'ok',
                    ari_on_sampled_rows=np.nan if prediction is None else matched_ari(all_labels[method], rows, prediction)))
            print(f'  Finished matched-row subsample {seed - 99}/10.', flush=True)

    profiles = cluster_summary(df, labels)
    profiles[['lower_95', 'upper_95']] = [wilson_interval(row.purchases, row.sessions)
                                        for row in profiles.itertuples()]
    profiles = profiles.reset_index()
    comparison = pd.DataFrame([dict(method=name, groups=len(np.unique(pred)),
        silhouette=silhouette_score(X, pred, sample_size=2000, random_state=42),
        normalized_cut_on_30_neighbor_graph=normalized_cut(graph, pred),
        smallest_group=int(np.bincount(pred).min()),
        ari_against_spectral=adjusted_rand_score(labels, pred)) for name, pred in all_labels.items()])
    # Fixed k=4 adds a comparison that does not confound method with group count.
    fixed_four = dict(KMeans=baseline_models['KMeans'].predict(X) if baseline_models['KMeans'].n_clusters == 4
                     else clone(baseline_models['KMeans']).set_params(n_clusters=4).fit_predict(X),
                     Spectral=assignments[PRIMARY_NEIGHBORS, 4])
    four_comparison = pd.DataFrame([dict(method=name, k=4,
        silhouette=silhouette_score(X, pred, sample_size=2000, random_state=42),
        normalized_cut_on_30_neighbor_graph=normalized_cut(graph, pred),
        smallest_group=int(np.bincount(pred).min())) for name, pred in fixed_four.items()])
    tables = dict(model_selection=scores, graph_checks=pd.DataFrame(graph_rows),
        seed_stability=seeds, silhouette_samples=pd.DataFrame(silhouette_samples),
        sensitivity=pd.DataFrame(sensitivity), subsampling=pd.DataFrame(subsamples),
        profiles=profiles, method_comparison=comparison, fixed_four_comparison=four_comparison)
    for name, table in tables.items():
        table.to_csv(out / f'tables/{name}.csv', index=False)
    pd.DataFrame({'source_row': np.arange(len(df)), 'Spectral': labels}).to_csv(out / 'session_assignments.csv', index=False)

    sns.set_theme(style='whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for neighbors, group in scores.groupby('neighbors'):
        axes[0].plot(group.k, group.silhouette, 'o-', label=f'{neighbors} neighbors')
    axes[0].set(xlabel='Number of groups', ylabel='Silhouette in browsing-feature space', title='Separation depends on the similarity graph')
    axes[0].legend(fontsize=8)
    axes[1].bar(profiles.cluster.astype(str), 100*profiles.purchase_rate, color='#2864a5')
    axes[1].errorbar(profiles.cluster.astype(str), 100*profiles.purchase_rate,
        yerr=100*np.array([profiles.purchase_rate-profiles.lower_95, profiles.upper_95-profiles.purchase_rate]),
        fmt='none', color='#172b4d', capsize=4)
    axes[1].axhline(100*df.Revenue.mean(), color='gray', ls='--', label='Overall UCI rate')
    axes[1].set(xlabel='Spectral group (arbitrary ID)', ylabel='Purchase rate (%)', title=f'Outcomes after clustering ({k} groups)')
    axes[1].legend(fontsize=8)
    save_figure(fig, out / 'figures/selection_and_purchase_rates.png')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    scaled = pd.DataFrame(X, columns=SHORT).assign(cluster=labels).groupby('cluster').mean()
    sns.heatmap(scaled, center=0, vmin=-3, vmax=3, cmap='vlag', annot=True, fmt='.1f', ax=axes[0],
                cbar_kws={'label': 'Mean standardised log feature'})
    axes[0].set(title='Spectral browsing profiles', xlabel='', ylabel='Group')
    axes[0].tick_params(axis='x', rotation=45)
    for i, method in enumerate(['KMeans', 'GMM', 'Spectral']):
        values = tables['subsampling'].loc[tables['subsampling'].method.eq(method), 'ari_on_sampled_rows'].dropna()
        axes[1].scatter(np.full(len(values), i), values, s=25)
        axes[1].plot([i-.2, i+.2], [values.mean()]*2, color='black')
    successful = tables['subsampling'].groupby('method').ari_on_sampled_rows.count().to_dict()
    axes[1].set(xticks=[0, 1, 2], xticklabels=[f'{m}\n{successful[m]}/10 valid' for m in ['KMeans', 'GMM', 'Spectral']], ylim=(-.02, 1.02),
                ylabel='Agreement on sampled rows (ARI)', title='Subsample agreement; connected graphs only')
    save_figure(fig, out / 'figures/profiles_and_stability.png')

    result = dict(features=FEATURES, data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        sessions=len(df), primary_neighbors=PRIMARY_NEIGHBORS, neighbor_settings=NEIGHBORS,
        selected_k=k, wider_selected_k=wider_k, selected_silhouette=float(scores.loc[(scores.neighbors==PRIMARY_NEIGHBORS)&(scores.k==k), 'silhouette'].iloc[0]),
        mean_seed_ari=float(seeds.ari.mean()),
        mean_subsample_ari_on_sampled_rows=tables['subsampling'].groupby('method').ari_on_sampled_rows.mean().to_dict(),
        successful_subsample_fits=successful,
        without_log_ari=float(sensitivity[-1]['ari_fixed_k']),
        without_log_graph_components=raw_audit['connected_components'],
        selected_k_by_neighbors={str(n): select_count(scores, n) for n in NEIGHBORS},
        fixed_four_ari=float(adjusted_rand_score(fixed_four['KMeans'], fixed_four['Spectral'])),
        method='SpectralClustering on symmetrised k-nearest-neighbor connectivity, excluding self; 0.5 weight for a one-way edge, 1 for mutual edges. Normalised Laplacian, ARPACK tolerance 1e-6, k-means assignment with 20 initialisations, seed 42.',
        selection='Primary neighborhood 30; select 2-6 by fixed-sample input-space silhouette, check up to 10. Other neighborhoods 15/60/120 are sensitivity checks, not outcome-based tuning.',
        caution='Silhouette favours compact groups. Normalised cut is a graph-fit diagnostic, not purchase accuracy, and must not be used to compare different graphs. Subsample ARI uses only matching sampled rows because spectral clustering has no out-of-sample predict. Disconnected subsample graphs are reported as unavailable, not included in the conditional mean stability; count failures alongside this mean. Purchase intervals condition on fixed groups.')
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run_spectral(args.data, args.output)
