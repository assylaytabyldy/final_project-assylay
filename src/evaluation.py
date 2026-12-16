"""Robustness checks and conditional purchase-rate uncertainty for the final report."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.models import fit_candidates
from src.analysis import ROOT, FEATURES, load_data, prepare_features, cluster_summary, save_figure


def wilson_interval(successes, total, z=1.959963984540054):
    """95% binomial reference interval, conditional on fixed cluster assignment."""
    if total <= 0 or successes < 0 or successes > total:
        raise ValueError('Require total > 0 and 0 <= successes <= total.')
    p = successes / total
    denominator = 1 + z*z/total
    centre = (p + z*z/(2*total)) / denominator
    radius = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return max(0.0, centre-radius), min(1.0, centre+radius)


def fitted_predictions(template, train, target, transform='log1p', features=None, **settings):
    features = FEATURES if features is None else features
    if not features or not set(features).issubset(FEATURES):
        raise ValueError('Representation features must come from the six browsing measures.')
    train_values, target_values = train[features], target[features]
    if transform == 'log1p':
        train_values, target_values = np.log1p(train_values), np.log1p(target_values)
    scaler = StandardScaler().fit(train_values)
    model = clone(template).set_params(**settings).fit(scaler.transform(train_values))
    if hasattr(model, 'converged_') and not model.converged_:
        raise RuntimeError('A robustness GMM did not converge.')
    return model.predict(scaler.transform(target_values))


def compare_representations(df, selected, reference, without_log):
    """Compare fixed-count fits and describe their groups in the original units."""
    feature_sets = {
        'counts_only': [feature for feature in FEATURES if not feature.endswith('_Duration')],
        'durations_only': [feature for feature in FEATURES if feature.endswith('_Duration')],
    }
    agreements, profiles, transitions = [], [], []
    for name, model in selected.items():
        assignments = {'all_log': reference[name], 'all_no_log': without_log[name]}
        for setting, features in feature_sets.items():
            assignments[setting] = fitted_predictions(model, df, df, features=features)

        for setting, labels in assignments.items():
            profile = cluster_summary(df, labels).reset_index()
            profile.insert(0, 'representation', setting)
            profile.insert(0, 'method', name)
            intervals = [wilson_interval(row.purchases, row.sessions)
                         for row in profile.itertuples(index=False)]
            profile['lower_95'], profile['upper_95'] = np.array(intervals).T
            profiles.append(profile)
            agreements.append({
                'method': name, 'representation': setting,
                'groups': len(profile),
                'ari_against_primary': adjusted_rand_score(reference[name], labels),
                'largest_group_share': profile.sessions.max() / len(df),
                'min_purchase_rate': profile.purchase_rate.min(),
                'max_purchase_rate': profile.purchase_rate.max(),
            })
            overlap = pd.crosstab(reference[name], labels).rename_axis(
                index='primary_cluster', columns='alternative_cluster')
            counts = overlap.stack().rename('sessions').reset_index()
            counts['share_of_primary'] = counts.sessions / counts.groupby(
                'primary_cluster').sessions.transform('sum')
            counts.insert(0, 'representation', setting)
            counts.insert(0, 'method', name)
            transitions.append(counts)

    return pd.DataFrame(agreements), pd.concat(profiles, ignore_index=True), pd.concat(
        transitions, ignore_index=True)


def run_evaluation(data_path=None, output_dir=None):
    df = load_data(data_path or ROOT / 'data/Original dataset/online_shoppers_intention.csv')
    out = Path(output_dir or ROOT / 'results/uci/robustness')
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    (out / 'figures').mkdir(exist_ok=True)
    X, _ = prepare_features(df)
    with threadpool_limits(limits=1):
        _, selected = fit_candidates(X, 6)
        silhouette_samples = []
        for k in range(2, 7):
            candidate = clone(selected['KMeans']).set_params(n_clusters=k).fit(X)
            for sample_seed in [42, 7, 19, 31, 83]:
                silhouette_samples.append({'k': k, 'sample_seed': sample_seed,
                    'silhouette': silhouette_score(X, candidate.labels_, sample_size=2000,
                                                   random_state=sample_seed)})
        reference = {name: model.predict(X) for name, model in selected.items()}
        subsamples, sensitivity = [], []
        for seed in range(100, 110):
            indices = np.random.default_rng(seed).choice(len(df), int(.8*len(df)), replace=False)
            training = df.iloc[indices]
            for name, model in selected.items():
                labels = fitted_predictions(model, training, df)
                subsamples.append({'method': name, 'sample_seed': seed, 'training_sessions': len(training),
                                   'ari_against_full_data': adjusted_rand_score(reference[name], labels)})
        # Keep cluster counts fixed to isolate sensitivity to these choices.
        # Deduplicate on observed inputs/metadata, never on the purchase outcome.
        unique = df.loc[~df.drop(columns='Revenue').duplicated()]
        without_log = {}
        for name, model in selected.items():
            for setting, training, transform in [
                ('standardisation_without_log', df, 'none'),
                ('repeated_predictor_rows_removed', unique, 'log1p')]:
                labels = fitted_predictions(model, training, df, transform)
                if transform == 'none':
                    without_log[name] = labels
                sensitivity.append({'method': name, 'setting': setting, 'training_sessions': len(training),
                                    'ari_against_primary': adjusted_rand_score(reference[name], labels)})
        for regularisation in [1e-6, 1e-4, 1e-2]:
            labels = fitted_predictions(selected['GMM'], df, df, reg_covar=regularisation)
            sensitivity.append({'method': 'GMM', 'setting': f'reg_covar={regularisation:g}',
                                'training_sessions': len(df),
                                'ari_against_primary': adjusted_rand_score(reference['GMM'], labels)})
        agreements, representation_profiles, transitions = compare_representations(
            df, selected, reference, without_log)
    subsamples = pd.DataFrame(subsamples)
    silhouette_samples = pd.DataFrame(silhouette_samples)
    silhouette_samples.to_csv(out / 'tables/silhouette_samples.csv', index=False)
    sensitivity = pd.DataFrame(sensitivity)
    subsamples.to_csv(out / 'tables/subsampling.csv', index=False)
    sensitivity.to_csv(out / 'tables/sensitivity.csv', index=False)
    agreements.to_csv(out / 'tables/representation_comparison.csv', index=False)
    representation_profiles.to_csv(out / 'tables/representation_profiles.csv', index=False)
    transitions.to_csv(out / 'tables/representation_transitions.csv', index=False)
    intervals = []
    for name, labels in reference.items():
        profile = cluster_summary(df, labels)
        for cluster, row in profile.iterrows():
            low, high = wilson_interval(row.purchases, row.sessions)
            intervals.append({'method': name, 'cluster': cluster, 'sessions': int(row.sessions),
                              'purchases': int(row.purchases), 'purchase_rate': row.purchase_rate,
                              'lower_95': low, 'upper_95': high})
    intervals = pd.DataFrame(intervals)
    intervals.to_csv(out / 'tables/purchase_intervals.csv', index=False)
    description = df[FEATURES].agg(['min', 'median', 'mean', 'max', 'skew']).T
    description['zero_fraction'] = df[FEATURES].eq(0).mean()
    description['percentile_99'] = df[FEATURES].quantile(.99)
    description.to_csv(out / 'tables/feature_distributions.csv')
    zero_profiles = []
    for name, labels in reference.items():
        frame = df[FEATURES].eq(0).assign(cluster=labels).groupby('cluster').mean()
        frame.insert(0, 'method', name)
        zero_profiles.append(frame.reset_index())
    pd.concat(zero_profiles).to_csv(out / 'tables/cluster_zero_fractions.csv', index=False)

    plt.rcParams.update({'font.size': 11})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, name in zip(axes, selected):
        table = intervals[intervals.method == name]
        ax.errorbar(table.cluster, 100*table.purchase_rate,
                    yerr=100*np.vstack([table.purchase_rate-table.lower_95,
                                       table.upper_95-table.purchase_rate]),
                    fmt='o', capsize=5, color='#2864a5')
        ax.axhline(100*df.Revenue.mean(), color='gray', ls='--', label='Overall 15.47%')
        ax.set(title=name, xlabel='Cluster ID', ylabel='Purchase rate (%)', xticks=table.cluster)
        ax.grid(alpha=.2)
        ax.legend(loc='lower right')
    fig.suptitle('Purchase rates with 95% Wilson intervals\nConditional on fixed clusters; no clustering uncertainty included', y=1.05)
    save_figure(fig, out / 'figures/purchase_intervals.png')

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, colour) in enumerate([('KMeans', '#2864a5'), ('GMM', '#db8b35')]):
        values = subsamples.loc[subsamples.method == name, 'ari_against_full_data'].to_numpy()
        ax.scatter(i + np.linspace(-.09, .09, len(values)), values, color=colour, s=45)
        ax.plot([i-.18, i+.18], [values.mean()]*2, color=colour, lw=3)
    ax.set(xticks=[0, 1], xticklabels=['K-means (4 groups)', 'GMM (6 components)'],
           ylabel='ARI against full-data fit', ylim=(0, 1.03),
           title='Ten refits on 80% samples\nAll sessions reassigned for comparison; bars show means')
    ax.grid(axis='y', alpha=.2)
    save_figure(fig, out / 'figures/subsampling_stability.png')

    # Cluster IDs are arbitrary; the overlap matrix compares the same visits directly.
    overlap = transitions.loc[
        (transitions.method == 'KMeans') & (transitions.representation == 'all_no_log')]
    matrix = overlap.pivot(index='primary_cluster', columns='alternative_cluster',
                           values='share_of_primary')
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    image = ax.imshow(100 * matrix.to_numpy(), cmap='Blues', vmin=0, vmax=100)
    for i, row in enumerate(matrix.to_numpy()):
        for j, share in enumerate(row):
            ax.text(j, i, f'{100*share:.1f}%', ha='center', va='center',
                    color='white' if share > .55 else '#1a2c3b')
    ax.set(xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
           yticks=range(len(matrix.index)), yticklabels=matrix.index,
           xlabel='Group without log transformation', ylabel='Group with log transformation',
           title='Where do the original K-means visits move?')
    fig.colorbar(image, ax=ax, label='Share of original group (%)')
    save_figure(fig, out / 'figures/representation_transitions.png')
    summary = {
        'subsampling': subsamples.groupby('method').ari_against_full_data.agg(['min', 'mean', 'max']).to_dict('index'),
        'sessions_after_predictor_deduplication': len(unique),
        'silhouette_winner_by_sample_seed': silhouette_samples.loc[
            silhouette_samples.groupby('sample_seed').silhouette.idxmax()].set_index('sample_seed').k.to_dict(),
        'interval_method': '95% Wilson, conditional on fixed partition; not simultaneous or post-selection intervals',
        'scope': 'Fixed selected counts; subsample preprocessing is refitted; all sessions used for assignment comparison.'
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    run_evaluation()
