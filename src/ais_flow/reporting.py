from __future__ import annotations

import os
from datetime import datetime

import pandas as pd


def save_all_results(all_results, output_dir, suffix=''):
    os.makedirs(output_dir, exist_ok=True)
    results_df = pd.DataFrame(all_results)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fname = f'all_classifiers_results_{suffix}_{timestamp}.csv' if suffix else f'all_classifiers_results_{timestamp}.csv'
    csv_path = os.path.join(output_dir, fname)
    results_df.to_csv(csv_path, index=False)
    print(f'\n[OK] All results saved to: {csv_path}')
    for result in all_results:
        clf_name = result['classifier']
        single_df = pd.DataFrame([result])
        sfname = f'{clf_name}_results_{suffix}_{timestamp}.csv' if suffix else f'{clf_name}_results_{timestamp}.csv'
        single_df.to_csv(os.path.join(output_dir, sfname), index=False)
    return csv_path


def print_comparison_table(all_results):
    print('\n' + '=' * 120)
    print(' ' * 45 + 'CLASSIFIERS COMPARISON')
    print('=' * 120)
    print(f"{'Classifier':<15} {'AUC':>8} {'AUPR':>8} {'ACC':>8} {'Sen':>8} {'Spe':>8} {'Pre':>8} {'F1':>8} {'MCC':>8}")
    print('-' * 120)
    for r in all_results:
        print(f"{r['classifier']:<15} {r['AUC']:>8.4f} {r['AUPR']:>8.4f} {r['ACC']:>8.4f} {r['Sen']:>8.4f} {r['Spe']:>8.4f} {r['Pre']:>8.4f} {r['F1']:>8.4f} {r['MCC']:>8.4f}")
    print('=' * 120)
    print('\n' + '=' * 60 + '\nBest Performers:\n' + '=' * 60)
    for metric in ['AUC', 'AUPR', 'ACC', 'F1', 'MCC']:
        best = max(all_results, key=lambda x: x[metric])
        print(f"Best {metric:>4}: {best['classifier']:<15} ({best[metric]:.4f})")
