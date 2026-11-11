"""Count dataset composition using saved Train labels and metadata only."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DISPLAY = {'esconv': 'ESConv', 'emowoz': 'EmoWOZ',
           'empathetic_dialogues': 'EmpatheticDialogues', 'failed_esconv': 'Failed ESConv'}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(value):
    return round(float(value), 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', default='clustering/outputs/real/run_20261110_144104_451543/labels/raw_kmeans_k16_train.npz')
    parser.add_argument('--metadata', default='clustering/outputs/real/run_20261110_144104_451543/aligned_metadata.jsonl')
    parser.add_argument('--output-dir', default='clustering/dataset_distribution/full_train384_k16')
    args = parser.parse_args()
    label_path, metadata_path, output = map(Path, (args.labels, args.metadata, args.output_dir))
    if not label_path.name.endswith('_train.npz'):
        raise ValueError('Only an explicitly saved Train assignment file is allowed')
    if output.exists():
        raise FileExistsError(f'Output already exists; choose a new directory: {output}')
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in (label_path, metadata_path)}
    labels_hash = file_hash(label_path)
    with np.load(label_path, allow_pickle=False) as saved:
        keys = saved['keys'].astype(str)
        labels = saved['labels'].copy()
        row_indices = saved['row_indices'].copy()
    if len(set(keys)) != len(keys) or not (len(keys) == len(labels) == len(row_indices)):
        raise ValueError('Duplicate keys or inconsistent assignment array lengths')
    if set(labels.tolist()) != set(range(16)):
        raise ValueError('Expected exactly K-Means cluster IDs 0..15')
    wanted = dict(zip(keys.tolist(), row_indices.tolist()))
    matched = {}
    records_parsed = 0
    with metadata_path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            records_parsed += 1
            key = r.get('key')
            if key not in wanted:
                continue
            if r.get('split') != 'train':
                raise ValueError(f'Non-Train metadata matched a Train key: {key}')
            if key in matched:
                raise ValueError(f'Duplicate matching metadata key: {key}')
            if int(r['_embedding_row_index']) != wanted[key]:
                raise ValueError(f'Original NPZ row mismatch: {key}')
            matched[key] = (str(r['dataset']), str(r['source_dataset']))
            # Current saved metadata has Train first: do not consume later splits.
            if len(matched) == len(wanted):
                break
    if len(matched) != len(keys):
        raise ValueError(f'Missing Train metadata for {len(keys)-len(matched)} keys')

    total = len(keys)
    cluster_n = Counter(labels.tolist())
    dataset_n, pair_n, cluster_dataset, cluster_pair = Counter(), Counter(), Counter(), Counter()
    fields_digest = hashlib.sha256()
    for key, cluster in zip(keys, labels):
        dataset, source = matched[key]
        dataset_n[dataset] += 1
        pair_n[(dataset, source)] += 1
        cluster_dataset[(int(cluster), dataset)] += 1
        cluster_pair[(int(cluster), dataset, source)] += 1
        fields_digest.update((json.dumps([str(key), 'train', dataset, source, wanted[key]],
                                        ensure_ascii=False) + '\n').encode('utf-8'))
    datasets = [d for d in DISPLAY if d in dataset_n] + sorted(set(dataset_n)-set(DISPLAY))
    overall = [{'dataset': d, 'dataset_display': DISPLAY.get(d,d), 'train_sample_count': dataset_n[d],
                'overall_train_total': total, 'overall_train_pct': number(100*dataset_n[d]/total)} for d in datasets]
    distribution, summaries, source_distribution = [], [], []
    for cluster in range(16):
        n = cluster_n[cluster]
        summary = {'cluster_id': cluster, 'cluster_sample_count': n,
                   'cluster_share_of_all_train_pct': number(100*n/total)}
        for d in datasets:
            count, baseline = cluster_dataset[(cluster,d)], dataset_n[d]/total
            share = count/n
            distribution.append({'cluster_id': cluster, 'cluster_sample_count': n,
                                 'dataset': d, 'dataset_display': DISPLAY.get(d,d),
                                 'dataset_sample_count': count, 'within_cluster_pct': number(100*share),
                                 'dataset_total_train_count': dataset_n[d],
                                 'overall_train_pct': number(100*baseline),
                                 'difference_percentage_points': number(100*(share-baseline)),
                                 'ratio_to_overall_share': number(share/baseline),
                                 'expected_count_at_overall_share': number(n*baseline),
                                 'share_of_this_dataset_in_cluster_pct': number(100*count/dataset_n[d])})
            summary[d+'_count'] = count
            summary[d+'_pct'] = number(100*share)
            summary[d+'_difference_pp'] = number(100*(share-baseline))
        summaries.append(summary)
        for (d, source), global_count in sorted(pair_n.items()):
            count = cluster_pair[(cluster,d,source)]
            source_distribution.append({'cluster_id': cluster, 'cluster_sample_count': n,
                                        'dataset': d, 'source_dataset': source, 'sample_count': count,
                                        'within_cluster_pct': number(100*count/n),
                                        'overall_train_source_count': global_count,
                                        'overall_train_source_pct': number(100*global_count/total),
                                        'difference_percentage_points': number(100*(count/n-global_count/total))})
    assert sum(cluster_n.values()) == sum(dataset_n.values()) == total == 89488
    for cluster in range(16):
        assert sum(cluster_dataset[(cluster,d)] for d in datasets) == cluster_n[cluster]
        assert sum(cluster_pair[(cluster,d,s)] for d,s in pair_n) == cluster_n[cluster]
    for d in datasets:
        assert sum(cluster_dataset[(c,d)] for c in range(16)) == dataset_n[d]
    after = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in (label_path, metadata_path)}
    assert before == after and file_hash(label_path) == labels_hash
    output.mkdir(parents=True)
    write_csv(output/'dataset_overall.csv', overall)
    write_csv(output/'cluster_summary.csv', summaries)
    write_csv(output/'cluster_dataset_distribution.csv', distribution)
    write_csv(output/'source_dataset_distribution.csv', source_distribution)
    manifest = {'condition': 'Full Train R4-C-h 384D, saved K-Means K=16 assignments',
                'labels_path': str(label_path), 'labels_sha256': labels_hash,
                'metadata_path': str(metadata_path), 'metadata_records_parsed': records_parsed,
                'matched_train_samples': total, 'clusters': 16, 'dataset_categories': datasets,
                'used_train_metadata_fields_sha256': fields_digest.hexdigest(),
                'used_fields_hash_format': 'label-order JSON lines [key,train,dataset,source_dataset,embedding_row_index], UTF-8',
                'model_loaded_or_refit': False, 'prediction_performed': False,
                'embedding_file_loaded': False, 'validation_test_records_used': 0,
                'existing_input_size_mtime_and_labels_hash_unchanged': True,
                'count_checks': 'Cluster totals and dataset marginals both sum to 89488; 16 clusters; key/row alignment verified',
                'unit': 'Saved Train sample/response row, not distinct conversation or unique text',
                'grouping': 'Main tables: dataset. Supplemental table: dataset + source_dataset.',
                'new_deduplication_or_filtering': False}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')

    lines = ['# 전체 Train 384D K-Means K=16: 데이터셋 구성', '',
             '**대상:** 기존 저장된 Train 할당 89,488개, Cluster 0–15. 전체 Train 384D 결과이며 Pilot/PCA32 결과가 아니다.',
             '**기준 비율:** 이 분석의 전체 비율은 해당 Train 89,488개만을 분모로 한다. Validation/Test는 집계하지 않았다.',
             '모델·임베딩을 불러오지 않고 저장된 Train labels와 metadata만 연결했다. 재학습·재예측·새 clustering·시각화·추가 중복 제거는 하지 않았다.', '',
             '## 전체 Train 구성', '', '| 데이터셋 (`dataset`) | 샘플 수 | 전체 Train 비율 |', '|---|---:|---:|']
    for r in overall:
        lines.append(f"| {r['dataset_display']} (`{r['dataset']}`) | {r['train_sample_count']:,} | {r['overall_train_pct']:.2f}% |")
    lines.extend(['', '## Cluster별 구성', '',
                  '| Cluster | 전체 샘플 수 | 전체 Train에서의 비율 | '+' | '.join(DISPLAY.get(d,d) for d in datasets)+' |',
                  '|---|---:|---:|'+'---:|'*len(datasets)])
    for r in summaries:
        cells = [f"{r[d+'_count']:,} ({r[d+'_pct']:.2f}%)" for d in datasets]
        lines.append(f"| {r['cluster_id']} | {r['cluster_sample_count']:,} | {r['cluster_share_of_all_train_pct']:.2f}% | "+' | '.join(cells)+' |')
    lines.extend(['', '각 데이터셋 셀은 `샘플 수 (해당 Cluster 내부 비율)`이다. 각 행의 데이터셋 수 합계는 Cluster 전체 샘플 수와 일치한다.', '',
                  '## 전체 비율과 비교한 관측 범위', '',
                  '| 데이터셋 | 전체 Train 비율 | Cluster 내 최솟값 | Cluster 내 최댓값 | 최댓값의 전체 대비 차이 |',
                  '|---|---:|---|---|---:|'])
    observations = []
    for d in datasets:
        rows = [r for r in distribution if r['dataset']==d]
        lo = min(rows,key=lambda r:(r['within_cluster_pct'],r['cluster_id']))
        hi = max(rows,key=lambda r:(r['within_cluster_pct'],-r['cluster_id']))
        lines.append(f"| {DISPLAY.get(d,d)} | {hi['overall_train_pct']:.2f}% | C{lo['cluster_id']}: {lo['dataset_sample_count']:,}/{lo['cluster_sample_count']:,} ({lo['within_cluster_pct']:.2f}%) | C{hi['cluster_id']}: {hi['dataset_sample_count']:,}/{hi['cluster_sample_count']:,} ({hi['within_cluster_pct']:.2f}%) | {hi['difference_percentage_points']:+.2f} pp |")
        observations.append({'dataset': d, 'overall_pct': hi['overall_train_pct'], 'maximum_cluster': hi['cluster_id'],
                             'maximum_cluster_pct': hi['within_cluster_pct'], 'difference_pp': hi['difference_percentage_points']})
    lines.extend(['', '`pp`는 퍼센트포인트다. 상세 CSV의 `difference_percentage_points`는 Cluster 내부 비율 − 전체 Train 비율, `ratio_to_overall_share`는 두 비율의 비(1이면 같음)다. `expected_count_at_overall_share`는 전체 구성과 동일하다고 가정했을 때의 단순 기준 개수이며 통계 검정 결과가 아니다.',
                  '', '## 데이터셋 이름과 세부 출처', '',
                  '| dataset | source_dataset | 전체 Train 샘플 수 | 전체 Train 비율 |', '|---|---|---:|---:|'])
    for (d,source),n in sorted(pair_n.items()):
        lines.append(f'| {d} | {source} | {n:,} | {100*n/total:.2f}% |')
    lines.extend(['', '주 비교는 `dataset`을 기준으로 하며, EmoWOZ의 `multiwoz`와 `dialmage`는 주 표에서 EmoWOZ로 함께 집계했다. `failed_esconv`는 ESConv와 합치지 않고 저장된 구분을 유지했다. 세부 출처별 구성은 `source_dataset_distribution.csv`에 별도 제공한다.', '',
                  '## 해석 범위', '',
                  '- 데이터셋별 입력 규모가 다르므로 한 Cluster에서 EmoWOZ가 가장 많다는 사실만으로 편향을 단정할 수 없다. 반드시 전체 Train 기준 비율과 차이를 함께 봐야 한다.',
                  '- 표는 관측된 구성 차이를 설명한다. 구성 차이의 원인, 부당한 편향 여부, 군집의 대화 행동 의미 또는 모델 우수성을 검증한 것은 아니다.',
                  '- 단위는 원본 할당의 샘플 행이다. 대화 수 기준·고유 문장 기준 집계가 아니며 같은 대화의 여러 turn과 반복 문장도 기존 Train 할당대로 포함한다.',
                  '- 기존 실험에서 중복 제거 후 저장한 Train 집합을 그대로 사용했다. 이 작업에서는 표본 추출·재가중·추가 정제·군집 ID 변경을 하지 않았다.',
                  '', '## 파일', '',
                  '- `dataset_overall.csv`: 전체 Train의 데이터셋별 수와 비율.',
                  '- `cluster_summary.csv`: Cluster별 전체 수와 데이터셋별 수·비율·전체 대비 pp 차이를 가로로 정리한 16행.',
                  '- `cluster_dataset_distribution.csv`: Cluster×dataset 전체 조합 64행. 0개 조합도 포함. 기준 비율·pp 차이·비율의 비·기준 개수 포함.',
                  '- `source_dataset_distribution.csv`: Cluster×(dataset, source_dataset) 세부 조합 80행.',
                  '- `manifest.json`: 입력 경로·Train label SHA256·연결/합계 검사·읽기 범위·기존 파일 불변 확인.',
                  '', f'입력 labels: `{label_path.as_posix()}`', f'입력 metadata: `{metadata_path.as_posix()}`'])
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'output':str(output),'train_samples':total,'metadata_records_parsed':records_parsed,
                      'overall':overall,'observations':observations,
                      'csv_rows':{'cluster_summary':len(summaries),'cluster_dataset_distribution':len(distribution),
                                  'dataset_overall':len(overall),'source_dataset_distribution':len(source_distribution)}},
                     ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
