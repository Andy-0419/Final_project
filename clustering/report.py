import csv
import json
from pathlib import Path
import numpy as np


def write_csv(path, rows):
    if not rows:
        Path(path).write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def report(output, manifest, metrics, stability, distributions, errors):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected = [r for r in metrics if r['split'] == 'val']
    config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
    expected = sum(len(config['k_values']) * (len(config['covariance_types']) if a == 'gmm' else 1)
                   if a != 'hdbscan' else len(config['min_cluster_sizes'])*len(config['min_samples_values'])
                   for a in config['algorithms']) * (int(not config.get('skip_raw', False)) + len(config['pca_dimensions']))
    columns = ['experiment', 'cluster_count', 'silhouette', 'davies_bouldin', 'calinski_harabasz', 'coverage', 'size_cv',
               'seed_stability_ari', 'subsample_stability_ari', 'fit_time_s', 'prediction_time_s', 'peak_memory_mb',
               'max_probability_mean', 'entropy_mean']
    for r in selected:
        for mode in ('seed', 'subsample'):
            values = [s['ari'] for s in stability if s['experiment'] == r['experiment'] and s['scope'] == 'both_assigned' and s['mode'] == mode]
            r[mode + '_stability_ari'] = float(np.nanmean(values)) if values and np.isfinite(values).any() else np.nan
    lines = ['# CPU latent action clustering comparison', '',
             f'Validation candidates saved: {len(selected)}/{expected}. '
             + ('Grid complete.' if len(selected) == expected else 'Partial grid: stopped/unrun conditions are recorded in run_status.json.'),
             f'Diagnostic subset: {manifest.get("diagnostic_subset", False)}; used splits: {manifest.get("used_split_counts", {})}. '
             'A completed subset grid must not be described as a completed full-train study.',
             f'Representation: {manifest.get("representation", "R4-C-h")}. Euclidean distance; raw input is not renormalized.',
             'Only train is fitted; validation supports comparison. Test remains untouched.',
             'Strategy metrics are post-hoc ESConv-only references and never training targets.',
             'HDBSCAN validation uses approximate_predict with prediction_data=True: existing clusters only, no new clusters.',
             'The configured CPU neighbor backend changes only exact PredictionData queries; it does not replace HDBSCAN or its Euclidean MST.',
             'Quality metrics exclude noise; coverage is reported separately. No automatic winner is selected.',
             'RSS includes native allocations and existing memory. HDBSCAN loky workers are included as summed process-tree RSS sampled every 50 ms. '
             'Shared pages may be counted more than once; brief peaks may be missed. Sampling interval is recorded per metric row; '
             'historical full-train single-process KMeans/GMM references used 10 ms sampling.',
             'Prediction time includes soft assignments; excludes metrics and file I/O. Preprocessing has separate timing.',
             'Main fits are cold. HDBSCAN stability may reuse cached linkage trees; its repeat timings can be warm.',
             'Stability keeps the train-fitted PCA basis fixed; only clustering seeds or training subsets change.',
             '', '## Data and environment', '```json', json.dumps(manifest, indent=2, ensure_ascii=False), '```',
             '', '## Validation comparisons within each preprocessing condition']
    for condition in dict.fromkeys(r['condition'] for r in selected):
        lines.extend([f'### {condition}', '| ' + ' | '.join(columns) + ' |',
                      '| ' + ' | '.join(['---']*len(columns)) + ' |'])
        for r in selected:
            if r['condition'] == condition:
                lines.append('| ' + ' | '.join(f'{r.get(c):.5g}' if isinstance(r.get(c), float) else str(r.get(c, '')) for c in columns) + ' |')
    preprocessing_path = output / 'preprocessing.csv'
    if preprocessing_path.exists():
        lines.extend(['', '## Preprocessing measurements', '```csv', preprocessing_path.read_text(encoding='utf-8'), '```',
                      'PCA is fitted on train only. Explained variance retention describes compression and does not establish action quality.'])
    lines.extend(['', '## Quantitative summary by preprocessing condition'])
    for condition, algorithm in dict.fromkeys((r['condition'], r['algorithm']) for r in selected):
        group = [r for r in selected if r['condition'] == condition and r['algorithm'] == algorithm]
        def describe(field):
            values = np.array([r.get(field, np.nan) for r in group], dtype=float)
            values = values[np.isfinite(values)]
            return f'{values.min():.5g}–{values.max():.5g}' if len(values) else 'undefined'
        lines.append(f'- {condition}/{algorithm}: {len(group)} candidates; silhouette {describe("silhouette")}; '
                     f'clusters {describe("cluster_count")}; coverage {describe("coverage")}; '
                     f'subsample ARI {describe("subsample_stability_ari")}; size CV {describe("size_cv")}; '
                     f'fit seconds {describe("fit_time_s")}; peak RSS MiB {describe("peak_memory_mb")}.')
        if algorithm == 'gmm':
            lines.append(f'  Maximum assignment probability mean {describe("max_probability_mean")}; entropy mean {describe("entropy_mean")} nats. '
                         'Soft-assignment ambiguity is measurable; semantic or policy gains require subsequent evaluation.')
        if algorithm == 'hdbscan':
            lines.append(f'  Noise ratio {describe("noise_ratio")}. Read assigned-only quality with coverage and stability scope.')
    plots = [('cluster_count', 'Cluster count'), ('silhouette', 'Silhouette (assigned only)'),
             ('coverage', 'Coverage'), ('subsample_stability_ari', 'Subsampling ARI (both assigned)'),
             ('noise_ratio', 'Noise ratio'), ('max_probability_mean', 'GMM confidence'),
             ('fit_time_s', 'Fit time (s)'), ('peak_memory_mb', 'Peak RSS (MiB)')]
    for condition in dict.fromkeys(r['condition'] for r in selected):
        comparable = [r for r in selected if r['condition'] == condition]
        tick_labels = []
        for r in comparable:
            params = json.loads(r['parameters'])
            if r['algorithm'] == 'hdbscan':
                tick_labels.append(f"HDB C{params['min_cluster_size']} S{params['min_samples']}")
            else:
                tick_labels.append(f"{r['algorithm']} K{params['k']}")
        fig, axes = plt.subplots(4, 2, figsize=(16, 18))
        for ax, (field, title) in zip(axes.flat, plots):
            ax.bar(range(len(comparable)), [r.get(field, np.nan) for r in comparable])
            ax.set_title(title)
            ax.set_xticks(range(len(comparable)), tick_labels, rotation=90, fontsize=7)
        fig.tight_layout()
        fig.savefig(output / f'figures/comparison_{condition}.png', dpi=120)
        plt.close(fig)
        lines.extend(['', f'![Comparison: {condition}](figures/comparison_{condition}.png)'])
    train = [r for r in distributions if r['split'] == 'train']
    experiments = list(dict.fromkeys(r['experiment'] for r in train))
    if experiments:
        fig, axes = plt.subplots(len(experiments), 1, figsize=(12, max(3, 2*len(experiments))), squeeze=False)
        for ax, name in zip(axes.flat, experiments):
            rows = [r for r in train if r['experiment'] == name]
            ax.bar([str(r['cluster']) for r in rows], [r['count'] for r in rows])
            ax.set_title(name, fontsize=8)
        fig.tight_layout()
        fig.savefig(output / 'figures/cluster_sizes.png', dpi=100)
        plt.close(fig)
        lines.extend(['', '![Cluster sizes](figures/cluster_sizes.png)'])
    lines.extend(['', '## Interpretation limits',
                  'Compare raw and PCA conditions separately. GMM confidence and entropy quantify assignment ambiguity, not semantic utility.',
                  'HDBSCAN stability must be read with common assigned sample count and coverage; an all-noise solution can have perfect all-sample ARI.',
                  'Small-cluster ratio and size CV describe candidate availability; action suitability still requires researcher review.',
                  'Seed and subsampling stability are separate protocols; both-assigned sample counts and all-noise comparisons are in stability.csv.',
                  '', '## Errors and warnings', *[str(e) for e in errors]])
    probes = sorted((output / 'probes').glob('*.json'))
    if probes:
        lines.extend(['', '## Interrupted performance probes',
                      'These attempts did not finish and are not completed fit benchmarks.'])
        for path in probes:
            lines.extend([f'### {path.name}', '```json', path.read_text(encoding='utf-8'), '```'])
    (output / 'clustering_report.md').write_text('\n'.join(lines), encoding='utf-8')


def read_csv(path):
    if not path.exists() or not path.stat().st_size:
        return []
    def value(v):
        if v == '':
            return np.nan
        try:
            return float(v)
        except ValueError:
            return v
    with path.open(encoding='utf-8', newline='') as f:
        return [{k: value(v) for k, v in r.items()} for r in csv.DictReader(f)]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Regenerate figures/report from saved CSVs without refitting')
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    root = Path(args.run_dir)
    manifest = json.loads((root / 'data_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('test_evaluated'):
        parser.error('Regeneration is for comparison sweeps before final test evaluation')
    report(root, manifest, read_csv(root / 'metrics.csv') + read_csv(root / 'recovered_metrics.csv'), read_csv(root / 'stability.csv'),
           read_csv(root / 'cluster_distribution.csv') + read_csv(root / 'recovered_cluster_distribution.csv'),
           json.loads((root / 'errors.json').read_text(encoding='utf-8')))
