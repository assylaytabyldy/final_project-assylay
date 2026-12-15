"""Exploratory UCI maps; outcomes never enter the embedding.

Run: python -m src.tsne
Repeat without replacing references: python -m src.tsne --output rerun_results/tsne
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

from src.analysis import ROOT, FEATURES, load_data, prepare_features
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
import numpy as np
import pandas as pd
import sklearn
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from matplotlib.lines import Line2D
from threadpoolctl import threadpool_limits

SETTINGS = [(30, 42), (10, 42), (50, 42), (30, 7)]
NAMES = ['Administrative pages', 'Administrative duration', 'Informational pages',
         'Informational duration', 'Product pages', 'Product duration']


def fit_embedding(X, perplexity=30, seed=42):
    model = TSNE(n_components=2, perplexity=perplexity, init='random',
                 learning_rate='auto', max_iter=1500, early_exaggeration=12,
                 method='barnes_hut', angle=0.5, metric='euclidean',
                 random_state=seed, n_jobs=1)
    with threadpool_limits(limits=1):
        coordinates = model.fit_transform(X)
    if not np.isfinite(coordinates).all():
        raise RuntimeError('Non-finite t-SNE coordinates.')
    return coordinates, float(model.kl_divergence_), int(model.n_iter_)


def decorate(ax, title):
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=12)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor('#f6f8fb')


def save(fig, directory, name):
    fig.savefig(directory / (name + '.png'), dpi=190, bbox_inches='tight', facecolor='white')
    fig.savefig(directory / (name + '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def draw(df, maps, directory):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': '#203047',
                         'axes.labelcolor': '#203047', 'font.size': 10})
    xy = maps[30, 42]
    # Fixed outcome-independent drawing order limits systematic overplotting.
    order = np.random.default_rng(42).permutation(len(df))
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.subplots_adjust(top=.86, bottom=.10, hspace=.25, wspace=.22)
    fig.suptitle('A map of online browsing behaviour', x=.08, ha='left', y=.97,
                 fontsize=22, fontweight='bold')
    fig.text(.08, .915, '12,330 visits · One shared t-SNE map · Colour shows each browsing measurement', fontsize=12)
    for ax, column, name in zip(axes.flat, FEATURES, NAMES):
        values = df[column].to_numpy()
        norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=values.max())
        points = ax.scatter(xy[order, 0], xy[order, 1], c=values[order], norm=norm,
                            cmap='viridis', s=3, alpha=.85, linewidths=0, rasterized=True)
        decorate(ax, name)
        cb = fig.colorbar(points, ax=ax, fraction=.035, pad=.02)
        ticks = [v for v in [0, 1, 10, 100, 1000, 10000] if v <= values.max()]
        cb.set_ticks(ticks)
        cb.set_ticklabels([f'{v:,}' for v in ticks])
        cb.ax.tick_params(labelsize=8)
    fig.text(.08, .035, 'Colour bars use log(1 + value) spacing with original-value labels. Duration units follow the source.\n'
             'Map axes have no business units; island sizes and gaps are not measures of shopper types.', fontsize=10)
    save(fig, directory, 'browsing_map')

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    fig.subplots_adjust(top=.79, bottom=.13, wspace=.12)
    fig.suptitle('Where do purchasing visits appear?', x=.08, ha='left', y=.96,
                 fontsize=22, fontweight='bold')
    fig.text(.08, .88, 'The map uses browsing features only. Purchase outcomes are added afterwards.', fontsize=12)
    for ax, outcome, colour, title in zip(axes, [False, True], ['#2864a5', '#c05b23'],
                                        ['No purchase', 'Purchase']):
        ax.scatter(xy[:, 0], xy[:, 1], s=3, c='#d9dfe6', linewidths=0, rasterized=True)
        subset = xy[df.Revenue.to_numpy() == outcome]
        ax.scatter(subset[:, 0], subset[:, 1], s=4, c=colour, alpha=.65,
                   linewidths=0, rasterized=True)
        decorate(ax, f'{title} · {len(subset):,} visits ({len(subset)/len(df):.2%})')
        ax.set_xlim(xy[:, 0].min()-2, xy[:, 0].max()+2)
        ax.set_ylim(xy[:, 1].min()-2, xy[:, 1].max()+2)
    fig.text(.08, .035, 'Identical coordinates and scales in both panels; grey dots show all visits.\n'
             'Unequal outcome counts and overlapping dots affect visual density. This is not a purchase-probability map.', fontsize=10)
    save(fig, directory, 'purchase_map')

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    fig.subplots_adjust(top=.88, bottom=.08, hspace=.18, wspace=.10)
    fig.suptitle('How much does the map change?', x=.08, ha='left', y=.97,
                 fontsize=22, fontweight='bold')
    fig.text(.08, .92, 'Same visits and features · Colour always shows product-page count', fontsize=12)
    values = df.ProductRelated.to_numpy()
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=values.max())
    for ax, setting in zip(axes.flat, SETTINGS):
        coords = maps[setting]
        points = ax.scatter(coords[order, 0], coords[order, 1], c=values[order], norm=norm,
                            cmap='viridis', s=3, alpha=.85, linewidths=0, rasterized=True)
        decorate(ax, f'Perplexity {setting[0]} · seed {setting[1]}' + (' · primary' if setting == (30, 42) else ''))
    cb = fig.colorbar(points, ax=axes.ravel().tolist(), fraction=.02, pad=.02)
    cb.set_ticks([0, 1, 10, 100]); cb.set_ticklabels(['0', '1', '10', '100'])
    cb.set_label('Product pages · log-spaced colour')
    fig.text(.08, .025, 'Settings change the layout; coordinates are not aligned across panels.\n'
             'Do not infer cluster counts, meaningful gaps or model quality from visual separation.', fontsize=10)
    save(fig, directory, 'settings_check')


def draw_clusters(df, xy, directory):
    """Overlay the main four-group K-means fit, never fit on t-SNE coordinates."""
    X, _ = prepare_features(df)
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=4, n_init=20, random_state=42).fit_predict(X)
    colours = np.array(['#0072B2', '#E69F00', '#009E73', '#CC79A7'])
    order = np.random.default_rng(42).permutation(len(df))
    # Report-sized serif text; no large presentation title inside the figure.
    with plt.rc_context({'font.family': 'serif',
                         'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                         'font.size': 10, 'text.color': 'black', 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        fig.subplots_adjust(left=.02, right=.98, bottom=.20, top=.93)
        ax.scatter(xy[order, 0], xy[order, 1], c=colours[labels[order]],
                   s=4, alpha=.85, linewidths=0, rasterized=True)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title('t-SNE map coloured by K-means browsing groups', fontsize=10)
        handles = [Line2D([], [], linestyle='', marker='o', markersize=6,
                          color=colours[k], label=f'Group {k} (n = {(labels == k).sum():,})')
                   for k in range(4)]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .075),
                   ncol=2, frameon=False, fontsize=10)
        fig.text(.5, .025, 'Groups fitted on six browsing features; t-SNE supplies coordinates only.',
                 ha='center', fontsize=10)
        save(fig, directory, 'kmeans_groups')
    return labels


def run(data, output, plots_only=False):
    output = Path(output)
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    df = load_data(data)
    X, _ = prepare_features(df)
    maps, records = {}, []
    if plots_only:
        summary = json.loads((output / 'summary.json').read_text())
        if summary['source_sha256'] != hashlib.sha256(Path(data).read_bytes()).hexdigest():
            raise ValueError('Cached t-SNE input fingerprint differs; rerun without --plots-only.')
        for perplexity, seed in SETTINGS:
            saved = pd.read_csv(output / f'coordinates_p{perplexity}_s{seed}.csv')
            xy = saved[['tsne_1', 'tsne_2']].to_numpy()
            if (xy.shape != (len(df), 2) or not np.isfinite(xy).all()
                    or not np.array_equal(saved.source_row.to_numpy(), np.arange(len(df)))):
                raise ValueError('Invalid cached t-SNE coordinates or row order.')
            maps[perplexity, seed] = xy
        draw(df, maps, figures)
        labels = draw_clusters(df, maps[30, 42], figures)
        summary['cluster_overlay'] = {'method': 'KMeans', 'k': 4, 'n_init': 20,
            'seed': 42, 'fit_space': 'six log1p and standardised browsing features',
            'counts': np.bincount(labels).tolist()}
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(f'Redrawn figures from cached coordinates in {output}', flush=True)
        return
    for perplexity, seed in SETTINGS:
        print(f't-SNE: perplexity={perplexity}, seed={seed}', flush=True)
        xy, kl, iterations = fit_embedding(X, perplexity, seed)
        maps[perplexity, seed] = xy
        pd.DataFrame({'source_row': np.arange(len(df)), 'tsne_1': xy[:, 0],
                      'tsne_2': xy[:, 1]}).to_csv(output / f'coordinates_p{perplexity}_s{seed}.csv', index=False)
        records.append({'perplexity': perplexity, 'seed': seed, 'kl_divergence': kl,
                        'iterations': iterations})
    draw(df, maps, figures)
    labels = draw_clusters(df, maps[30, 42], figures)
    summary = {'rows': len(df), 'features': FEATURES, 'preparation': 'log1p then StandardScaler',
               'source_sha256': hashlib.sha256(Path(data).read_bytes()).hexdigest(),
               'python': platform.python_version(), 'sklearn': sklearn.__version__,
               'primary': {'perplexity': 30, 'seed': 42},
               'parameters': {'init': 'random', 'learning_rate': 'auto', 'max_iter': 1500,
                              'early_exaggeration': 12, 'method': 'barnes_hut', 'angle': .5,
                              'metric': 'euclidean', 'n_jobs': 1, 'numerical_threads': 1},
               'runs': records, 'note': 'Exploration only. No cluster labels or outcomes enter fitting. '
               'Primary settings are fixed in advance. KL is a diagnostic, not a model ranking.'}
    summary['cluster_overlay'] = {'method': 'KMeans', 'k': 4, 'n_init': 20,
        'seed': 42, 'fit_space': 'six log1p and standardised browsing features',
        'counts': np.bincount(labels).tolist()}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved maps and settings to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/Original dataset/online_shoppers_intention.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/tsne')
    parser.add_argument('--plots-only', action='store_true', help='Redraw using existing, input-verified coordinates.')
    args = parser.parse_args()
    run(args.data, args.output, args.plots_only)
