"""Repeat the browsing-cluster workflow on the separate cosmetics cohort."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.analysis import ROOT, save_figure
from src.models import fit_candidates, assess_stability
from src.evaluation import wilson_interval
from src.prepare_cosmetics import FEATURES, sha256


def load_cohort():
    path = ROOT / 'data/cosmetics/sessions.csv'
    source = json.loads((path.parent / 'source.json').read_text())
    if sha256(path) != source['derived_sha256']:
        raise ValueError('Cosmetics sample checksum mismatch. Restore or regenerate the sample.')
    df = pd.read_csv(path)
    values = df[FEATURES].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid browsing inputs.')
    if (df.distinct_products > df.product_views).any() or (df.product_views < 1).any():
        raise ValueError('Invalid view counts.')
    if not df.Revenue.isin([True, False]).all():
        raise ValueError('Invalid purchase outcome.')
    return df, source


def run_cosmetics(output_dir=None):
    df, source = load_cohort()
    out = Path(output_dir or ROOT / 'results/cosmetics')
    for sub in ['tables', 'figures']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    X = StandardScaler().fit_transform(np.log1p(df[FEATURES]))
    print(f'Cosmetics: fitting {len(df):,} sessions...', flush=True)
    with threadpool_limits(limits=1):
        scores, selected = fit_candidates(X, 6)
        wide_scores, wide_selected = fit_candidates(X, 10)
        stability = assess_stability(X, selected)
        reference = {method: model.predict(X) for method, model in selected.items()}
        robustness = []
        for seed in range(100, 110):
            indices = np.random.default_rng(seed).choice(len(df), int(.8*len(df)), replace=False)
            scaler = StandardScaler().fit(np.log1p(df.iloc[indices][FEATURES]))
            train = scaler.transform(np.log1p(df.iloc[indices][FEATURES]))
            target = scaler.transform(np.log1p(df[FEATURES]))
            for method, template in selected.items():
                model = clone(template).fit(train)
                if hasattr(model, 'converged_') and not model.converged_:
                    raise RuntimeError('GMM subsample did not converge.')
                robustness.append(dict(method=method, check='80_percent_subsample', seed=seed,
                    ari=adjusted_rand_score(reference[method], model.predict(target))))
        for method, template in selected.items():
            target = StandardScaler().fit_transform(df[FEATURES])
            model = clone(template).fit(target)
            if hasattr(model, 'converged_') and not model.converged_:
                raise RuntimeError('GMM sensitivity fit did not converge.')
            robustness.append(dict(method=method, check='without_log', seed=42,
                ari=adjusted_rand_score(reference[method], model.predict(target))))
    profiles = []
    for method, labels in reference.items():
        groups = df.assign(cluster=labels).groupby('cluster')
        profile = groups.Revenue.agg(sessions='size', purchases='sum', purchase_rate='mean')
        profile = profile.join(groups[FEATURES].median().add_prefix('median_'))
        profile[['lower_95', 'upper_95']] = [wilson_interval(row.purchases, row.sessions)
                                            for row in profile.itertuples()]
        profile.insert(0, 'method', method)
        profiles.append(profile.reset_index())
    profiles = pd.concat(profiles, ignore_index=True)
    robustness = pd.DataFrame(robustness)
    for name, table in [('model_selection', scores), ('wider_model_selection', wide_scores),
                        ('seed_stability', stability), ('robustness', robustness), ('profiles', profiles)]:
        table.to_csv(out / f'tables/{name}.csv', index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, method in zip(axes, selected):
        p = profiles.loc[profiles.method.eq(method)]
        ax.bar(p.cluster.astype(str), 100*p.purchase_rate, color='#2864a5')
        ax.errorbar(p.cluster.astype(str), 100*p.purchase_rate,
                    yerr=100*np.array([p.purchase_rate-p.lower_95, p.upper_95-p.purchase_rate]),
                    fmt='none', color='#172b4d', capsize=4)
        ax.axhline(100*df.Revenue.mean(), ls='--', color='gray', label='Cohort rate')
        ax.set(title=method, xlabel='Cluster (IDs differ across models)', ylabel='Purchase sessions (%)')
        ax.legend()
    fig.suptitle('Separate cosmetics cohort: outcomes examined after clustering')
    save_figure(fig, out / 'figures/purchase_rates.png')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, feature in zip(axes, FEATURES):
        ax.hist(np.log1p(df[feature]), bins=35, color='#2864a5')
        ax.set(xlabel=f'log(1 + {feature})', ylabel='Sessions')
    save_figure(fig, out / 'figures/distributions.png')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    km = wide_scores.loc[wide_scores.method.eq('KMeans')]
    gm = wide_scores.loc[wide_scores.method.eq('GMM')]
    axes[0].plot(km.k, km.silhouette, 'o-', color='#2864a5')
    axes[0].set(xlabel='K-means clusters', ylabel='Sample silhouette')
    axes[1].plot(gm.k, gm.bic, 'o-', color='#db8b35')
    axes[1].set(xlabel='GMM components', ylabel='BIC')
    save_figure(fig, out / 'figures/model_selection.png')

    counts = lambda models: {m: int(v.n_clusters if m == 'KMeans' else v.n_components)
                              for m, v in models.items()}
    result = dict(sessions=len(df), purchases=int(df.Revenue.sum()), purchase_rate=float(df.Revenue.mean()),
                  features=FEATURES, data_sha256=source['derived_sha256'],
                  selected_clusters=counts(selected), wider_selected_clusters=counts(wide_selected),
                  mean_seed_ari=stability.groupby('method').adjusted_rand_index.mean().to_dict(),
                  mean_subsample_ari=robustness.loc[robustness.check.eq('80_percent_subsample')].groupby('method').ari.mean().to_dict(),
                  without_log_ari=robustness.loc[robustness.check.eq('without_log')].set_index('method').ari.to_dict(),
                  between_method_ari=float(adjusted_rand_score(reference['KMeans'], reference['GMM'])),
                  single_view_fraction=float(df.product_views.eq(1).mean()),
                  zero_span_fraction=float(df.view_span_seconds.eq(0).mean()),
                  interpretation='Independent descriptive replication with different features and refitted models, not external validation of a trained UCI model. Outcome excluded from selection, transformation and fitting. Intervals condition on fixed clusters; distinct tracked IDs may not imply independent people.')
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run_cosmetics(args.output)
