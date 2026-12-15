"""Reproducible, descriptive clustering of shopping sessions.

Run from the repository root: python -m src.analysis
Revenue never enters preprocessing, model fitting, or model selection.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.models import SEEDS, fit_candidates, assess_stability

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['Administrative', 'Administrative_Duration', 'Informational',
            'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration']
SHORT = ['Admin pages', 'Admin time', 'Info pages', 'Info time', 'Product pages', 'Product time']


def load_data(path):
    df = pd.read_csv(path)
    missing = set(FEATURES + ['Revenue']) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    numeric = df[FEATURES].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any():
        raise ValueError('Clustering features must be finite, non-negative numbers.')
    revenue = df['Revenue'].astype(str).str.strip().str.lower().map({'true': True, 'false': False})
    if revenue.isna().any():
        raise ValueError('Revenue must contain only True or False.')
    df[FEATURES] = numeric
    df['Revenue'] = revenue.astype(bool)
    return df


def prepare_features(df):
    # log1p accommodates zeros and reduces extreme right-skew.
    logged = np.log1p(df[FEATURES])
    scaler = StandardScaler()
    return scaler.fit_transform(logged), scaler


def audit_data(df):
    return {
        'rows': len(df), 'columns': len(df.columns),
        'missing_cells': int(df.isna().sum().sum()),
        'identical_rows_after_first': int(df.duplicated().sum()),
        'purchases': int(df.Revenue.sum()), 'purchase_rate': float(df.Revenue.mean()),
        'positive_count_zero_duration': {
            f: int(((df[f] > 0) & (df[f + '_Duration'] == 0)).sum())
            for f in ['Administrative', 'Informational', 'ProductRelated']
        },
        'row_policy': 'All sessions retained; identical aggregate records may be separate visits.'
    }


def cluster_summary(df, labels):
    work = df[FEATURES + ['Revenue']].copy()
    work['cluster'] = labels
    grouped = work.groupby('cluster')
    summary = grouped.Revenue.agg(sessions='size', purchases='sum', purchase_rate='mean')
    return summary.join(grouped[FEATURES].median().add_prefix('median_'))


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)


def draw_figures(df, X, scores, selected, profiles, out):
    sns.set_theme(style='whitegrid', font_scale=1.0)
    colours = ['#2864a5', '#db8b35']
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, feature, name in zip(axes.flat, FEATURES, SHORT):
        sns.histplot(np.log1p(df[feature]), bins=35, color=colours[0], ax=ax)
        ax.set(xlabel=f'log(1 + {name.lower()})', ylabel='Sessions', title=name)
    fig.suptitle('Browsing distributions (log scale transformation)', y=1.02)
    save_figure(fig, out / 'distributions.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, feature in zip(axes, ['ProductRelated', 'ProductRelated_Duration']):
        for purchased, colour in zip([False, True], colours):
            values = np.log1p(df.loc[df.Revenue == purchased, feature])
            sns.kdeplot(values, ax=ax, color=colour, cut=0,
                        label='Purchase' if purchased else 'No purchase')
        ax.set(xlabel=f'log(1 + {feature})', ylabel='Density within outcome group')
        ax.legend()
    fig.suptitle('Descriptive purchase comparison; each curve has equal total area', y=1.03)
    save_figure(fig, out / 'purchase_distributions.png')

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    km, gm = scores[scores.method == 'KMeans'], scores[scores.method == 'GMM']
    axes[0].plot(km.k, km.inertia, 'o-', color=colours[0])
    axes[0].set(title='K-means elbow', xlabel='Clusters', ylabel='Inertia (lower with more groups)')
    axes[1].plot(km.k, km.silhouette, 'o-', color=colours[0])
    axes[1].set(title='K-means separation', xlabel='Clusters', ylabel='Sample silhouette (higher is better)')
    axes[2].plot(gm.k, gm.bic, 'o-', color=colours[1])
    axes[2].set(title='GMM model selection', xlabel='Components', ylabel='BIC (lower is better)')
    save_figure(fig, out / 'model_selection.png')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (method, model) in zip(axes, selected.items()):
        scaled = pd.DataFrame(X, columns=SHORT).assign(cluster=model.predict(X))
        sns.heatmap(scaled.groupby('cluster').mean(), cmap='vlag', center=0, vmin=-3, vmax=3,
                    annot=True, fmt='.1f', ax=ax, cbar_kws={'label': 'Mean standardised log feature'})
        ax.set(title=method, xlabel='', ylabel='Cluster (arbitrary ID)')
        ax.tick_params(axis='x', rotation=40)
    fig.suptitle('Browsing profiles on the model input scale', y=1.03)
    save_figure(fig, out / 'cluster_profiles.png')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (method, profile) in zip(axes, profiles.items()):
        bars = ax.bar(profile.index.astype(str), 100 * profile.purchase_rate, color=colours[0])
        for bar, count in zip(bars, profile.sessions):
            ax.annotate(f'n={count:,}', (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(0, 4), textcoords='offset points', ha='center', fontsize=9)
        ax.axhline(100 * df.Revenue.mean(), ls='--', color='gray', label='Overall rate')
        ax.set(title=method, xlabel='Cluster (arbitrary ID)', ylabel='Purchase rate (%)')
        ax.legend()
        ax.margins(y=.2)
    save_figure(fig, out / 'purchase_rates.png')

    probabilities = selected['GMM'].predict_proba(X)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(probabilities.max(axis=1), bins=np.linspace(0, 1, 26), color=colours[1])
    ax.set(xlabel='Highest GMM membership probability', ylabel='Sessions',
           title='Membership uncertainty (not purchase probability)')
    save_figure(fig, out / 'gmm_membership.png')


def run_analysis(data_path=None, output_dir=None, max_k=6):
    if not 2 <= max_k <= 20:
        raise ValueError('max_k must be between 2 and 20.')
    data_path = Path(data_path or ROOT / 'data/Original dataset/online_shoppers_intention.csv')
    out = Path(output_dir or ROOT / 'results/uci')
    for folder in ['figures', 'tables']:
        (out / folder).mkdir(parents=True, exist_ok=True)
    df = load_data(data_path)
    audit = audit_data(df)
    X, _ = prepare_features(df)
    print(f'Loaded {len(df):,} sessions. Fitting candidate models...', flush=True)
    with threadpool_limits(limits=1):
        scores, selected = fit_candidates(X, max_k)
        stability = assess_stability(X, selected)
    profiles = {method: cluster_summary(df, model.predict(X)) for method, model in selected.items()}
    scores.to_csv(out / 'tables/model_selection.csv', index=False)
    stability.to_csv(out / 'tables/seed_stability.csv', index=False)
    for method, profile in profiles.items():
        profile.to_csv(out / f'tables/{method.lower()}_profiles.csv')
        assert profile.sessions.sum() == len(df)
        assert profile.purchases.sum() == df.Revenue.sum()
    assignments = pd.DataFrame({'source_row': np.arange(len(df)), 'Revenue': df.Revenue})
    for method, model in selected.items():
        assignments[method] = model.predict(X)
    assignments['GMM_max_membership'] = selected['GMM'].predict_proba(X).max(axis=1)
    assignments.to_csv(out / 'session_assignments.csv', index=False)
    draw_figures(df, X, scores, selected, profiles, out / 'figures')
    result = {
        'audit': audit,
        'features': FEATURES,
        'preprocessing': 'log1p followed by StandardScaler, fitted on all sessions for descriptive analysis',
        'selected_clusters': {m: int(len(p)) for m, p in profiles.items()},
        'selected_gmm_components': int(selected['GMM'].n_components),
        'mean_seed_stability_ari': stability.groupby('method').adjusted_rand_index.mean().to_dict(),
        'between_method_ari': adjusted_rand_score(assignments.KMeans, assignments.GMM),
        'gmm_fraction_max_membership_below_0_8': float((assignments.GMM_max_membership < .8).mean()),
        'max_k_examined': max_k,
        'data_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                     'pandas': pd.__version__, 'numpy': np.__version__},
    }
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-k', type=int, default=6)
    args = parser.parse_args()
    run_analysis(args.data, args.output, args.max_k)
