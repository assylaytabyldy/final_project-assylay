"""Build an outcome-independent, one-session-per-user October cohort.

python -m src.prepare_cosmetics --raw /path/to/2019-Oct.csv.gz
The original compressed file is required, and its SHA-256 is verified.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = 'https://data.rees46.com/datasets/cosmetics/2019-Oct.csv.gz'
RAW_SHA256 = 'c6b2c2871f8b800157e173cfeedd146483305c7d8a4e6d3395fb88aeff767d16'
FEATURES = ['product_views', 'distinct_products', 'view_span_seconds']
KEYS = ['user_id', 'user_session']


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def aggregate_sessions(events):
    """Keep all observed rows of selected users; never sample individual events."""
    events = events.dropna(subset=KEYS).copy()
    events['event_time'] = pd.to_datetime(events.event_time, utc=True, errors='raise')
    if events.event_time.isna().any() or events.product_id.isna().any():
        raise ValueError('Missing timestamp or product identifier.')
    if not events.event_type.isin(['view', 'cart', 'remove_from_cart', 'purchase']).all():
        raise ValueError('Unexpected event type.')
    all_sessions = events.groupby(KEYS).event_time.agg(first='min', last='max')
    views = events.loc[events.event_type.eq('view')]
    grouped = views.groupby(KEYS)
    result = grouped.agg(product_views=('product_id', 'size'),
                         distinct_products=('product_id', 'nunique'),
                         first_view=('event_time', 'min'), last_view=('event_time', 'max'))
    result['view_span_seconds'] = (result.last_view - result.first_view).dt.total_seconds()
    purchase_keys = events.loc[events.event_type.eq('purchase')].groupby(KEYS).size().index
    result['Revenue'] = result.index.isin(purchase_keys)
    result = result.join(all_sessions)
    # Exclude boundary days to reduce monthly truncation; this cannot certify tracking completeness.
    eligible = result.loc[(result['first'] >= pd.Timestamp('2019-10-02', tz='UTC')) &
                          (result['last'] < pd.Timestamp('2019-10-31', tz='UTC'))].reset_index()
    eligible['session_rank'] = [hashlib.sha256(f'42:{u}:{s}'.encode()).hexdigest()
                                for u, s in eligible[KEYS].itertuples(index=False, name=None)]
    selected = (eligible.sort_values(['user_id', 'session_rank'])
                .drop_duplicates('user_id').sort_values('user_id'))
    audit = {'observed_sessions_for_sampled_users': len(all_sessions),
             'sessions_with_views': len(result), 'eligible_sessions': len(eligible),
             'selected_sessions': len(selected)}
    # Omit all user and session identifiers from the shareable derived file.
    return selected[FEATURES + ['Revenue']].reset_index(drop=True), audit


def prepare(raw, output=None, chunksize=250000):
    raw = Path(raw)
    if sha256(raw) != RAW_SHA256:
        raise ValueError('Raw file checksum mismatch; use the documented original .csv.gz.')
    users = set()
    rows = 0
    missing_users = 0
    for chunk in pd.read_csv(raw, usecols=['user_id'], dtype={'user_id': 'Int64'}, chunksize=chunksize):
        rows += len(chunk)
        missing_users += int(chunk.user_id.isna().sum())
        users.update(chunk.user_id.dropna().astype(int).unique())
    sampled = set(np.random.default_rng(42).choice(sorted(users), min(20000, len(users)), replace=False))
    parts, missing_keys, event_counts = [], 0, {}
    for chunk in pd.read_csv(raw, usecols=KEYS + ['event_time', 'event_type', 'product_id'],
                             dtype={'user_id': 'Int64', 'product_id': 'Int64'}, chunksize=chunksize):
        missing_keys += int(chunk[KEYS].isna().any(axis=1).sum())
        for name, n in chunk.event_type.value_counts(dropna=False).items():
            event_counts[str(name)] = event_counts.get(str(name), 0) + int(n)
        parts.append(chunk.loc[chunk.user_id.isin(sampled)])
    df, audit = aggregate_sessions(pd.concat(parts, ignore_index=True))
    out = Path(output or ROOT / 'data/cosmetics')
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'sessions.csv'
    df.to_csv(target, index=False)
    audit.update(source_url=SOURCE_URL, dataset_page='https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop',
                 raw_sha256=RAW_SHA256, derived_sha256=sha256(target), raw_rows=rows,
                 raw_distinct_users=len(users), missing_user_rows=missing_users,
                 missing_key_rows=missing_keys, raw_event_counts=event_counts,
                 sampled_users=len(sampled), sampled_users_event_rows=sum(map(len, parts)),
                 seed=42, purchases=int(df.Revenue.sum()), purchase_rate=float(df.Revenue.mean()),
                 features=FEATURES,
                 policy='Sample 20,000 distinct users uniformly with seed 42; retain one eligible session per user by SHA-256 rank. Eligibility: at least one view; all observed events within October 2-30 UTC. Purchase outcome never determines selection. Exact duplicate events retained because no event ID is available.',
                 timing='View span is last minus first product-view timestamp, not dwell time. Full-session description, including any views after purchasing.',
                 attribution='REES46 Marketing Platform; Mikhail Kechinov, eCommerce Events History in Cosmetics Shop, Kaggle. See data/cosmetics/README.md.')
    (out / 'source.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--chunksize', type=int, default=250000)
    args = parser.parse_args()
    prepare(args.raw, args.output, args.chunksize)
