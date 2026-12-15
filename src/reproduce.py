"""Rerun both analyses and compare numeric outputs with the submitted results."""
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from src.analysis import ROOT, run_analysis
from src.download_data import download, verify_data
from src.evaluation import run_evaluation
from src.cosmetics import run_cosmetics
from src.spectral import run_spectral


def check_environment():
    reference = json.loads((ROOT / 'results/uci/summary.json').read_text())['versions']
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('Use Python 3.12 to reproduce the submitted environment.')
    for package, version in [('scikit-learn', reference['sklearn']),
                             ('pandas', reference['pandas']), ('numpy', reference['numpy'])]:
        actual = importlib.metadata.version(package)
        if actual != version:
            raise RuntimeError(f'{package}: expected {version}, found {actual}. Install requirements.txt.')
    pinned = dict(line.split('==', 1) for line in (ROOT / 'requirements-lock.txt').read_text().splitlines()
                  if '==' in line and ';' not in line)
    for package in ['scipy', 'joblib', 'threadpoolctl']:
        if importlib.metadata.version(package) != pinned[package]:
            raise RuntimeError(f'{package} does not match requirements-lock.txt.')


def compare_numeric_tables(reference, actual):
    compared = []
    for original in sorted((reference / 'tables').glob('*.csv')):
        reproduced = actual / 'tables' / original.name
        a, b = pd.read_csv(original), pd.read_csv(reproduced)
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-6, atol=1e-8)
        compared.append(original.name)
    if not compared:
        raise RuntimeError('No reference tables found.')
    return compared


def compare_tables(reference, actual):
    compared = compare_numeric_tables(reference, actual)
    a = json.loads((reference / 'summary.json').read_text())
    b = json.loads((actual / 'summary.json').read_text())
    for key in ['selected_clusters', 'selected_gmm_components', 'data_sha256', 'features', 'max_k_examined']:
        if a[key] != b[key]:
            raise AssertionError(f'Result mismatch: {key}')
    for key in ['between_method_ari', 'gmm_fraction_max_membership_below_0_8']:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-6, atol=1e-8)
    return compared


def run_verification(out):
    check_environment()
    path = download()
    verify_data(path)
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                   cwd=ROOT, check=True)
    checks = {}
    for name, max_k, reference in [('original_range', 6, ROOT / 'results/uci'),
                                  ('wider_range', 10, ROOT / 'results/uci/range_sensitivity')]:
        destination = out / name
        run_analysis(path, destination, max_k)
        checks[name] = compare_tables(reference, destination)
    run_evaluation(path, out / 'evaluation')
    checks['evaluation'] = compare_numeric_tables(ROOT / 'results/uci/robustness', out / 'evaluation')
    cosmetics = run_cosmetics(out / 'cosmetics')
    checks['cosmetics'] = compare_numeric_tables(ROOT / 'results/cosmetics', out / 'cosmetics')
    expected = json.loads((ROOT / 'results/cosmetics/summary.json').read_text())
    for key in ['selected_clusters', 'wider_selected_clusters', 'data_sha256', 'features']:
        if cosmetics[key] != expected[key]:
            raise AssertionError(f'Cosmetics result mismatch: {key}')
    spectral = run_spectral(path, out / 'spectral')
    checks['spectral'] = compare_numeric_tables(ROOT / 'results/spectral', out / 'spectral')
    expected = json.loads((ROOT / 'results/spectral/summary.json').read_text())
    for key in ['selected_k', 'wider_selected_k', 'primary_neighbors', 'neighbor_settings',
                'selected_k_by_neighbors', 'successful_subsample_fits', 'data_sha256', 'features']:
        if spectral[key] != expected[key]:
            raise AssertionError(f'Spectral result mismatch: {key}')
    total = sum(len(names) for names in checks.values())
    if total != 28:
        raise AssertionError(f'Expected 28 result tables, compared {total}.')
    return total


def main():
    try:
        with TemporaryDirectory(prefix='shopping-verification-') as temporary:
            total = run_verification(Path(temporary))
        print(f'PASS: all {total} result tables match. Temporary outputs removed.')
    except Exception as error:
        print(f'FAIL: {error}', file=sys.stderr)
        raise


if __name__ == '__main__':
    main()
