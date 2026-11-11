import argparse
import json


def parse_args():
    parser = argparse.ArgumentParser(description='CPU R4-C-h clustering comparison; test excluded from sweep')
    parser.add_argument('--config', help='JSON defaults; CLI options take precedence')
    parser.add_argument('--resume-run', help='Resume an interrupted output directory with identical settings')
    parser.add_argument('--embedding-path', default='predictor/embeddings/normalized/r4_c_h_action_all.npz')
    parser.add_argument('--metadata-path', default='dataset/data/integration/reaction_dataset_normalized.jsonl')
    parser.add_argument('--output-dir', default='clustering/outputs')
    parser.add_argument('--representation-name', default='R4-C-h', help='Descriptive provenance label; no encoder substitution')
    parser.add_argument('--algorithms', nargs='+', choices=['kmeans', 'gmm', 'hdbscan'], default=['kmeans', 'gmm', 'hdbscan'])
    parser.add_argument('--k-values', nargs='+', type=int, default=[8, 12, 16, 20, 24, 30])
    parser.add_argument('--min-cluster-sizes', nargs='+', type=int, default=[30, 50, 100, 200])
    parser.add_argument('--min-samples-values', nargs='+', type=int, default=[5, 10, 20])
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--pca-dimensions', nargs='+', type=int, default=[])
    parser.add_argument('--skip-raw', action='store_true', help='Run separate PCA-only conditions after a raw-input bottleneck study')
    parser.add_argument('--silhouette-sample-size', type=int, default=2000)
    parser.add_argument('--stability-repeats', type=int, default=3)
    parser.add_argument('--covariance-types', nargs='+', choices=['diag', 'full'], default=['diag'])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--joblib-temp-folder', help='Writable ASCII temporary directory for loky on Windows')
    parser.add_argument('--hdbscan-algorithm', choices=['best', 'boruvka_kdtree', 'boruvka_balltree', 'prims_kdtree'],
                        default='boruvka_kdtree', help='CPU linkage implementation; recorded as a model hyperparameter')
    parser.add_argument('--hdbscan-neighbor-backend', choices=['kdtree', 'brute'], default='kdtree',
                        help='Exact CPU prediction-cache neighbor engine; clustering metric/MST unchanged')
    parser.add_argument('--duplicate-policy', choices=['error', 'exclude'], default='error',
                        help='Exclude removes every row in a cross-split duplicate triple group, before fitting')
    parser.add_argument('--max-train-samples', type=int, help='Explicit diagnostic subset; never claim full-data results')
    parser.add_argument('--max-val-samples', type=int)
    preliminary, _ = parser.parse_known_args()
    if preliminary.config:
        defaults = json.loads(open(preliminary.config, encoding='utf-8').read())
        unknown = set(defaults) - {a.dest for a in parser._actions}
        if unknown:
            parser.error(f'Unknown config keys: {unknown}')
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    if args.skip_raw and not args.pca_dimensions:
        parser.error('--skip-raw requires --pca-dimensions')
    for name in ('k_values', 'min_cluster_sizes', 'min_samples_values'):
        if not getattr(args, name) or any(v < 1 for v in getattr(args, name)):
            parser.error(name + ' must contain positive integers')
    if args.stability_repeats < 2 or args.silhouette_sample_size < 3 or args.threads < 1:
        parser.error('Require stability-repeats >=2, silhouette-sample-size >=3, threads >=1')
    for name in ('max_train_samples', 'max_val_samples'):
        if getattr(args, name) is not None and getattr(args, name) < 2:
            parser.error(name + ' must be >=2')
    return args
