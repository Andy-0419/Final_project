"""Export inspection utterances from saved Train clusters; no fit/predict/Test."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from .data_loader import fingerprint


def normalize(text):
    return ' '.join(text.split()).casefold()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', default='clustering/outputs/pilot/run_20261110_155646_357389')
    parser.add_argument('--output-dir', default='clustering/cluster_samples/pilot384_train_seed42')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    run, output = Path(args.run_dir), Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory to preserve existing exports: {output}')
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    manifest = json.loads((run / 'data_manifest.json').read_text(encoding='utf-8'))
    source_hash = fingerprint(config['embedding_path'])
    if source_hash['sha256'] != manifest['embedding']['sha256']:
        raise ValueError('Source embeddings changed since the experiment')
    metadata = {}
    with (run / 'aligned_metadata.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['split'] == 'train':
                metadata[r['key']] = r
    candidates = [
        ('kmeans_k16', 'raw_kmeans_k16', 16),
        ('kmeans_k8', 'raw_kmeans_k8', 8),
        ('hdbscan_c30_s5', 'raw_hdbscan_min_cluster_size30_min_samples5_algorithmboruvka_kdtree_core_dist_n_jobs4_neighbor_backendbrute', 26),
    ]
    exports, summaries, sources = {}, [], []
    with np.load(config['embedding_path'], allow_pickle=False) as source:
        source_keys, source_x = source['keys'], source['embeddings']
        common_keys = None
        for candidate_index, (name, stem, expected_clusters) in enumerate(candidates):
            path = run / 'labels' / f'{stem}_train.npz'
            with np.load(path, allow_pickle=False) as saved:
                keys, labels, indices = saved['keys'], saved['labels'], saved['row_indices']
                strength = saved['membership_strength'].copy() if 'membership_strength' in saved else None
            np.testing.assert_array_equal(source_keys[indices], keys)
            if common_keys is None:
                common_keys = keys
            else:
                np.testing.assert_array_equal(keys, common_keys)
            x = source_x[indices].astype(np.float64)
            clusters = sorted(int(c) for c in np.unique(labels) if c >= 0)
            assert len(clusters) == expected_clusters and len(keys) == 10000
            assert all(metadata[k]['split'] == 'train' for k in keys)
            model = joblib.load(run / 'models' / f'{stem}.joblib')['model'] if strength is None else None
            selected_rows = []
            for cluster in clusters:
                members = np.flatnonzero(labels == cluster)
                center = model.cluster_centers_[cluster] if model is not None else x[members].mean(axis=0)
                distances = np.linalg.norm(x[members] - center, axis=1)
                distance_lookup = dict(zip(members.tolist(), distances.tolist()))
                if strength is None:
                    order = np.lexsort((keys[members], distances))
                    method = 'nearest_learned_kmeans_centroid'
                else:
                    order = np.lexsort((keys[members], distances, -strength[members]))
                    method = 'highest_membership_strength_then_nearest_cluster_mean'
                representative, seen_texts = [], set()
                for index in members[order]:
                    text = normalize(metadata[keys[index]]['agent_response'])
                    if text not in seen_texts:
                        representative.append(int(index))
                        seen_texts.add(text)
                    if len(representative) == 10:
                        break
                if len(representative) != 10:
                    raise ValueError(f'{name} cluster {cluster}: fewer than 10 unique responses')
                pool = np.array([i for i in members if i not in set(representative)])
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, candidate_index, cluster]))
                random = rng.choice(pool, 10, replace=False).tolist()
                assert not set(representative) & set(random)
                selected = representative + random
                text_counts = {}
                for i in selected:
                    text = normalize(metadata[keys[i]]['agent_response'])
                    text_counts[text] = text_counts.get(text, 0) + 1
                unique_cluster = len({normalize(metadata[keys[i]]['agent_response']) for i in members})
                for selection, chosen in [('representative', representative), ('random', random)]:
                    for rank, index in enumerate(chosen, 1):
                        r = metadata[keys[index]]
                        text = normalize(r['agent_response'])
                        selected_rows.append({
                            'candidate': name, 'condition': 'raw_384D', 'split': 'train',
                            'cluster_id': cluster, 'selection_type': selection, 'rank': rank,
                            'key': str(keys[index]), 'embedding_row_index': int(indices[index]),
                            'dataset': r['dataset'], 'source_dataset': r['source_dataset'],
                            'conv_id': r['conv_id'], 'turn_id': r['turn_id'],
                            'agent_response': r['agent_response'], 'current_user': r.get('current_user', ''),
                            'context_json': json.dumps(r.get('context', []), ensure_ascii=False),
                            'strategy_reference_only': r.get('strategy') or '',
                            'representative_method': method,
                            'center_type': 'learned_kmeans_centroid' if model is not None else 'empirical_cluster_mean_tiebreak_only',
                            'euclidean_distance_to_center': distance_lookup[index],
                            'membership_strength': float(strength[index]) if strength is not None else '',
                            'cluster_train_sample_count': len(members),
                            'cluster_unique_response_count': unique_cluster,
                            'text_occurrences_in_selected_20': text_counts[text],
                            'same_text_as_representative': text in seen_texts,
                        })
                summaries.append({'candidate': name, 'cluster_id': cluster,
                                  'cluster_train_sample_count': len(members),
                                  'cluster_unique_response_count': unique_cluster,
                                  'representative_count': 10, 'random_count': 10,
                                  'selected_unique_keys': len(set(selected)),
                                  'selected_unique_responses': len(text_counts),
                                  'random_rows_with_representative_text': sum(normalize(metadata[keys[i]]['agent_response']) in seen_texts for i in random)})
            exports[name] = selected_rows
            sources.append({'candidate': name, 'experiment': stem, 'cluster_count': len(clusters),
                            'input_train_samples': len(keys), 'noise_samples_excluded': int((labels < 0).sum()),
                            'output_rows': len(selected_rows), 'labels': str(path),
                            'model': str(run / 'models' / f'{stem}.joblib')})
    assert sum(map(len, exports.values())) == 1000 and len(summaries) == 50
    output.mkdir(parents=True)
    for name, rows in exports.items():
        write_csv(output / f'{name}.csv', rows)
    write_csv(output / 'cluster_summary.csv', summaries)
    document = {'source_run': str(run), 'source_embedding': source_hash,
                'representation': 'Original frozen R4-C-h 384D; no PCA', 'split': 'train',
                'seed': args.seed, 'representatives_per_cluster': 10, 'random_per_cluster': 10,
                'representative_text_deduplication': 'Whitespace-normalized and casefolded response; highest ranked row retained',
                'random_sampling': 'Uniform sample of 10 distinct remaining rows; representative keys excluded; text duplicates retained as source data',
                'random_seed_derivation': 'SeedSequence([seed, candidate_index, cluster_id]); candidate order k16,k8,hdbscan',
                'strategy_labels_used_for_selection': False, 'test_accessed_for_selection': False,
                'fit_or_prediction_performed': False, 'candidates': sources,
                'validation': {'clusters': 50, 'rows': 1000, 'each_cluster_10_plus_10': True,
                               'within_cluster_sample_key_overlap': False, 'original_npz_row_alignment': 'passed'}}
    (output / 'manifest.json').write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding='utf-8')
    short = [r for r in summaries if r['cluster_unique_response_count'] < 20]
    readme = ['# 군집별 발화 검토용 추출', '',
              '기준: Pilot Train 10,000개, 원본 R4-C-h 384D. 저장된 할당만 사용했으며 재학습·재예측·Test 평가는 하지 않았다.', '',
              '| 파일 | 군집 수 | 대표 발화 | 무작위 발화 | 전체 행 |', '|---|---:|---:|---:|---:|',
              '| kmeans_k16.csv | 16 | 160 | 160 | 320 |',
              '| kmeans_k8.csv | 8 | 80 | 80 | 160 |',
              '| hdbscan_c30_s5.csv | 26 | 260 | 260 | 520 |', '',
              'CSV는 Excel 호환 UTF-8 BOM이다. cluster_id와 selection_type으로 필터링하면 된다. rank는 선택 유형 안에서 1–10이며 random의 rank는 품질 순위가 아니다.', '',
              'K-Means 대표: 저장된 학습 중심에 Euclidean 거리가 가까운 순서. HDBSCAN 대표: 저장된 membership strength 내림차순, 동률이면 해당 군집의 경험적 평균에 가까운 순서. HDBSCAN 평균은 tie-break용이며 HDBSCAN이 학습한 centroid가 아니다.',
              '대표 10개는 공백·대소문자 차이를 정리한 고유 응답을 선택한다. 무작위 10개는 대표로 뽑은 샘플 행을 제외하고 균등 비복원 추출한다. 같은 샘플 key가 대표/무작위에 중복되지 않지만 원본에 같은 문장이 반복되면 text는 중복될 수 있다. 중복 수와 대표 문장 겹침을 각 CSV에 표시했다.',
              'HDBSCAN -1 noise는 26개 군집에 포함하지 않으며 추출 대상에서 제외했다. strategy는 참고용으로만 저장했고 선별에는 사용하지 않았다. 이 파일은 검토용 예시이며 최종 알고리즘 선정이나 Action Candidate Bank가 아니다.', '',
              '`cluster_summary.csv`: 군집별 원본 샘플 수·고유 문장 수·추출 수·문장 중복 수. `manifest.json`: 입력 SHA256, 모델/할당 경로, seed, 선별 규칙 및 검증 결과.', '',
              '`embedding_row_index`는 원본 embedding NPZ 행 번호이며 JSONL 줄 번호가 아니다. 군집 ID는 후보별 로컬 ID이므로 서로 다른 후보의 같은 번호가 같은 군집을 뜻하지 않는다.', '',
              f'20개 고유 문장을 확보할 수 없는 군집: {json.dumps(short, ensure_ascii=False)}', '',
              '재현: 저장소 루트에서 PYTHONPATH를 설치 환경에 맞춘 후 `python -m clustering.export_cluster_samples --output-dir 새로운_폴더` 실행. 기존 export 폴더는 덮어쓰지 않는다.']
    (output / 'README.md').write_text('\n'.join(readme), encoding='utf-8')
    print(json.dumps({'output': str(output), 'clusters': len(summaries), 'rows': sum(map(len, exports.values())),
                      'files': {name+'.csv': len(rows) for name, rows in exports.items()},
                      'limited_unique_response_clusters': short}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
