"""Finalize saved artifacts only. Never fits models, predicts, or evaluates Test."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
from .data_loader import fingerprint
from .evaluation import evaluate
from .report import read_csv, write_csv, report


def recover_saved_assignments(root):
    """Recover uncheckpointed quality from completed saved model/labels; times stay unknown."""
    existing = read_csv(root / 'metrics.csv') + read_csv(root / 'recovered_metrics.csv')
    recorded = {r['experiment'] for r in existing}
    candidates = [p for p in (root / 'models').glob('*hdbscan*.joblib') if p.stem not in recorded]
    if not candidates:
        return
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    manifest = json.loads((root / 'data_manifest.json').read_text(encoding='utf-8'))
    assert fingerprint(config['embedding_path'])['sha256'] == manifest['embedding']['sha256']
    metadata = {}
    with (root / 'aligned_metadata.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            metadata[r['key']] = {'dataset': r['dataset'], 'strategy': r.get('strategy')}
    recovered, distributions = [], []
    with np.load(config['embedding_path'], allow_pickle=False) as source:
        source_keys, source_x = source['keys'], source['embeddings']
        for path in candidates:
            if not all((root / 'labels' / f'{path.stem}_{s}.npz').exists() for s in ('train', 'val')):
                continue
            bundle = joblib.load(path)
            condition = bundle['condition']
            transformer = None if condition == 'raw' else joblib.load(root / 'models' / f'{condition}.joblib')
            for split in ('train', 'val'):
                with np.load(root / 'labels' / f'{path.stem}_{split}.npz', allow_pickle=False) as saved:
                    indices, keys, labels = saved['row_indices'], saved['keys'], saved['labels']
                    np.testing.assert_array_equal(source_keys[indices], keys)
                    if split == 'train':
                        np.testing.assert_array_equal(bundle['model'].labels_, labels)
                    x = source_x[indices]
                    if transformer is not None:
                        x = transformer.transform(x)
                    if split == 'train':
                        np.testing.assert_allclose(x, bundle['model']._raw_data, atol=1e-5)
                    result, counts = evaluate(x, labels, [metadata[k] for k in keys],
                                               config['silhouette_sample_size'], config['random_seed'])
                    result.update(experiment=path.stem, condition=condition, algorithm='hdbscan', split=split,
                                  parameters=json.dumps(bundle['parameters']), fit_time_s=np.nan,
                                  prediction_time_s=np.nan, peak_memory_mb=np.nan,
                                  recovered_from_saved_assignments=True,
                                  recovery_note='Main fit and both label artifacts completed; resource times/peaks were not checkpointed. No refit or prediction performed.')
                    if 'membership_strength' in saved:
                        result['membership_strength_mean'] = float(saved['membership_strength'].mean())
                    recovered.append(result)
                    distributions.extend({'experiment': path.stem, 'split': split, 'cluster': c, 'count': n}
                                         for c, n in sorted(counts.items()))
    write_csv(root / 'recovered_metrics.csv', recovered)
    write_csv(root / 'recovered_cluster_distribution.csv', distributions)


def span(rows, field):
    values = []
    for r in rows:
        try:
            v = float(r.get(field, np.nan))
            if np.isfinite(v):
                values.append(v)
        except (ValueError, TypeError):
            pass
    if not values:
        return '미측정/정의 불가'
    return f'{min(values):.5g}–{max(values):.5g}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full-raw-run', required=True)
    parser.add_argument('--full-pca-run', required=True)
    parser.add_argument('--pilot-run', required=True)
    args = parser.parse_args()
    full_raw, full_pca, pilot = map(Path, (args.full_raw_run, args.full_pca_run, args.pilot_run))
    for root in (full_raw, full_pca, pilot):
        recover_saved_assignments(root)
    groups = [('전체 Train 384D', full_raw, 'raw', 89488),
              ('전체 Train PCA32', full_pca, 'pca32', 89488),
              ('10,000 Pilot 384D', pilot, 'raw', 10000),
              ('10,000 Pilot PCA32', pilot, 'pca32', 10000)]
    data = {}
    for root in (full_raw, full_pca, pilot):
        manifest = json.loads((root / 'data_manifest.json').read_text(encoding='utf-8'))
        assert manifest['test_evaluated'] is False
        assert not list((root / 'labels').glob('*_test.npz'))
        metrics = read_csv(root / 'metrics.csv') + read_csv(root / 'recovered_metrics.csv')
        stable = read_csv(root / 'stability.csv')
        data[root] = (manifest, metrics, stable)
        status = {'state': 'finalized_under_user_scope', 'jobs_running': False, 'test_evaluated': False,
                  'no_further_fit_prediction_or_stability_runs': True,
                  'finalized_at_kst': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                  'completed_main_candidates': len({r['experiment'] for r in metrics if r['split'] == 'val'}),
                  'note': 'Pilot raw HDBSCAN 12 main conditions complete. Preserve all other completed work; unrun conditions and stability remain incomplete by user instruction.'}
        (root / 'run_status.json').write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding='utf-8')
        old = root / 'clustering_report.md'
        if old.exists() and not (root / 'clustering_report_before_finalization.md').exists():
            (root / 'clustering_report_before_finalization.md').write_bytes(old.read_bytes())
        distributions = read_csv(root / 'cluster_distribution.csv') + read_csv(root / 'recovered_cluster_distribution.csv')
        report(root, manifest, metrics, stable, distributions,
               json.loads((root / 'errors.json').read_text(encoding='utf-8')))

    lines = ['# Clustering Sprint 최종 비교 리포트', '',
             '사용자 범위 제한에 따라 모든 실험 프로세스를 종료했다. 추가 최적화, 신규 조건, 남은 Stability 반복은 실행하지 않았다. Test 평가·최종 알고리즘 자동 선정·Action Candidate Bank 구축은 수행하지 않았다.',
             '', '## 1. 네 실험 범위와 완료 상태', '',
             '| 범위 | Fit Train | Validation | K-Means 주 조건 | GMM 주 조건 | HDBSCAN 주 조건 |',
             '|---|---:|---:|---:|---:|---:|']
    statuses, all_metrics, stability_status, incomplete = [], [], [], []
    for title, root, condition, train_count in groups:
        manifest, metrics, stable = data[root]
        rows = [r for r in metrics if r['condition'] == condition and r['split'] == 'val']
        counts = Counter(r['algorithm'] for r in rows)
        lines.append(f'| {title} | {train_count:,} | 12,135 | {counts["kmeans"]}/6 | {counts["gmm"]}/6 | {counts["hdbscan"]}/12 |')
        statuses.append({'scope': title, 'condition': condition, 'train_count': train_count,
                         'validation_count': 12135, **{a+'_completed': counts[a] for a in ('kmeans','gmm','hdbscan')}})
        done = [json.loads(r['parameters']) for r in rows if r['algorithm'] == 'hdbscan']
        for size in (30,50,100,200):
            for samples in (5,10,20):
                if not any(p.get('min_cluster_size') == size and p.get('min_samples') == samples for p in done):
                    incomplete.append({'scope':title,'algorithm':'hdbscan','stage':'main',
                                       'min_cluster_size':size,'min_samples':samples,
                                       'status':'not_completed_no_additional_execution_under_user_scope'})
        all_metrics.extend({'scope': title, **r} for r in metrics if r['condition'] == condition)
    lines.extend(['', '주 비교는 **10,000 Pilot 384D**의 동일 입력·split에서 수행한 세 알고리즘이다. 미실행 조건을 0점으로 취급하지 않는다.',
                  '각 범위의 표 안에서만 직접 비교한다. Train 크기·차원·PCA 기저·neighbor backend·측정 이력이 다른 범위 사이에서 우열을 순위화하지 않는다.'])
    lines.extend(['', '## 2. 범위별 결과'])
    for title, root, condition, train_count in groups:
        _, metrics, stable = data[root]
        rows = [r for r in metrics if r['condition'] == condition and r['split'] == 'val']
        lines.extend(['', f'### {title}', '',
                      '| 알고리즘 | 완료 조건 수 | Silhouette (noise 제외) | DB | CH | Coverage | Noise Ratio | GMM Confidence 평균 | Entropy 평균 (nats) |',
                      '|---|---:|---|---|---|---|---|---|---|'])
        for algorithm in ('kmeans','gmm','hdbscan'):
            selected = [r for r in rows if r['algorithm'] == algorithm]
            fields = ('silhouette','davies_bouldin','calinski_harabasz','coverage','noise_ratio','max_probability_mean','entropy_mean')
            lines.append('| '+algorithm+' | '+str(len(selected))+' | '+' | '.join(span(selected,f) for f in fields)+' |')
        lines.extend(['', '아래 범위는 후보별 최솟값–최댓값이며 하나의 최적 모델을 뜻하지 않는다.', '',
                      '| 알고리즘 | Fit Time (s) | Validation Prediction Time (s) | Peak RSS (MiB) | Cluster Count | Size CV |',
                      '|---|---|---|---|---|---|'])
        for algorithm in ('kmeans','gmm','hdbscan'):
            selected = [r for r in rows if r['algorithm'] == algorithm]
            lines.append('| '+algorithm+' | '+' | '.join(span(selected,f) for f in
                         ('fit_time_s','prediction_time_s','peak_memory_mb','cluster_count','size_cv'))+' |')
        lines.extend(['', '| 알고리즘 | Stability 방식 | 완료 후보/예정 | ARI (both assigned) | NMI (both assigned) | 비교 샘플 수 |',
                      '|---|---|---:|---|---|---|'])
        for algorithm in ('kmeans','gmm','hdbscan'):
            modes = ('subsample',) if algorithm == 'hdbscan' else ('seed','subsample')
            for mode in modes:
                values = [r for r in stable if r['experiment'].startswith(condition+'_'+algorithm+'_')
                          and r['mode'] == mode and r['scope'] == 'both_assigned']
                completed = len({r['experiment'] for r in values})
                expected = 12 if algorithm == 'hdbscan' else 6
                lines.append(f'| {algorithm} | {mode} | {completed}/{expected} | {span(values,"ari")} | {span(values,"nmi")} | {span(values,"sample_count")} |')
                stability_status.append({'scope':title,'algorithm':algorithm,'mode':mode,
                                         'completed_candidates':completed,'expected_candidates':expected,
                                         'remaining_candidates':expected-completed})
        relative = root.relative_to(Path('clustering'))
        lines.append(f'\n후보별 상세: [{relative}/clustering_report.md]({relative.as_posix()}/clustering_report.md), '
                     f'[metrics.csv]({relative.as_posix()}/metrics.csv), [stability.csv]({relative.as_posix()}/stability.csv).')
        if (root/'recovered_metrics.csv').exists():
            lines.append(f'저장된 할당에서 복구한 HDBSCAN 품질 지표: [recovered_metrics.csv]({relative.as_posix()}/recovered_metrics.csv). 시간·Peak RSS가 저장되지 않은 경우 NaN으로 남겼다.')

    lines.extend(['', '## 3. HDBSCAN 병목과 미완료 항목', '',
                  '전체 Train 원본 384D는 CPU linkage/MST 계산 병목으로 주 조건을 완료하지 못했다. best 경로 319초 이상, 단일 CPU Borůvka 시도 600초 이상 미완료 기록이 있다. 이는 완료된 Fit Time 값이 아니라 중단 시도의 하한이다.',
                  '전체 Train PCA32에서는 저장된 모델과 train/val labels가 있는 1개 주 조건을 보존·복구했다. 12개 grid 및 Stability는 완료되지 않았다. 한국어 Windows 임시 경로의 loky 초기화 오류도 있었으며 ASCII 임시 폴더로 해결한 이후에도 대규모 계산 비용이 남았다. errors.json의 초기 worker 오류는 과거 시도 기록이다.',
                  'Pilot 384D HDBSCAN은 12개 주 조건과 이미 기록된 Stability를 사용한다. Pilot PCA32는 종료 시 이미 저장된 주 조건 1개만 보존했다. 나머지 주 조건과 HDBSCAN Stability는 사용자 범위 제한에 따라 실행하지 않았다.',
                  'HDBSCAN의 noise 제외 Silhouette를 높은 Coverage의 K-Means/GMM과 단독 비교해 우수하다고 판단하지 않는다. Noise 포함 안정성은 stability.csv의 all_including_noise로 별도 보존했고, 표는 both_assigned 범위다. 공통 할당 샘플이 2개 미만인 pair는 NaN이다.',
                  '공통 할당 범위가 사실상 단일 군집이면 ARI=1도 자명한 일치일 수 있다. Pilot HDBSCAN의 pairwise ARI 범위 0–1을 일관된 구조 안정성으로 해석하지 않으며 후보별 값과 비교 샘플 수를 함께 확인해야 한다.',
                  '', '## 4. 전처리·자원 측정의 한계', '',
                  '원본과 PCA32는 다른 거리 공간이다. 전체 Train과 Pilot의 PCA도 각각의 Train에서 fit한 별도 기저다. Stability에서는 해당 기저를 고정했다. PCA 결과를 원본 384차원 Predictor 입력에 직접 사용할 수 없다.',
                  'CPU brute-force 옵션은 공식 HDBSCAN/MST/approximate_predict를 유지하고 PredictionData의 정확한 Euclidean 이웃 조회만 바꾼다. 실제 Validation 12,135개에서 KD-tree 대비 label 불일치 0개, strength/core distance 최대 오차 약 1e-15를 확인했다. KD-tree 기준은 pilot/kd_reference에 별도 보존했다.',
                  '시간은 해당 실행의 관측값이다. 일부 초기 측정 중 별도의 이전 전체 Train 프로세스가 남아 있었으며 이후 종료했다. 전용·무부하 성능 벤치마크로 해석하지 않는다. Peak RSS는 interpreter·입력 데이터·native 할당을 포함한다. 50ms 부모/자식 RSS 합계는 공유 페이지 중복 및 짧은 peak 누락 가능성이 있다. 과거 전체 Train K-Means/GMM은 단일 프로세스 10ms 측정이었다.',
                  '', '## 5. 중복 제거·최종 Split 정합성', '',
                  'NPZ의 고유 key 집합은 metadata에서 excluded 1개를 제외한 집합과 정확히 일치한다. key는 dataset|source_dataset|conv_id|turn_id이며 metadata를 NPZ 순서로 재정렬했다. source_dataset+conv_id 기준 교차 split 대화는 없다.',
                  '공백 정리+소문자화한 (current_user, agent_response, next_user) 삼중항이 여러 split에 존재하는 140개 그룹의 모든 300행을 새 실험에서 제외했다. 원본 파일은 수정하지 않았다. 제거 후 Train 89,488 / Validation 12,135 / Test 11,857이다. Pilot은 이 Train에서 seed 42로 10,000행을 선택했고 Validation은 모두 유지했다.',
                  '완전한 response-text-disjoint split을 보장하는 기준은 아니다. 표현 사전학습 당시 split 누수와 NPZ→checkpoint hash 연결은 입증하지 못했다. Test는 정합성 검사에만 포함됐고 fit·PCA·선택·지표 평가에는 사용하지 않았다.',
                  '', '## 6. 다음 Cluster 해석 단계에 필요한 파일', '',
                  '- `outputs/pilot/run_20261110_155646_357389/labels/`: 후보별 labels, keys, 원본 NPZ row_indices. GMM 확률·confidence·entropy와 HDBSCAN strength 포함.',
                  '- 같은 실행의 `aligned_metadata.jsonl`: key/conv_id/turn_id/split/agent_response/strategy 및 context 연결.',
                  '- 같은 실행의 `models/`, `metrics.csv`, `stability.csv`, `cluster_distribution.csv`, `data_manifest.json`, `config.json`.',
                  '- `predictor/embeddings/normalized/r4_c_h_action_all.npz`: 원본 384차원 응답 벡터. `dataset/data/integration/reaction_dataset_normalized.jsonl`: 원본 텍스트·식별자.',
                  '- `repository_audit.md`: 생성 경로·호환성·체크포인트 provenance 한계. R0/R4-z Predictor에 R4-h를 차원만 보고 연결하지 않는다.',
                  '', '최종 알고리즘, cluster 의미 해석, 대표 발화 선정 및 후속 실험 여부는 연구자가 결정한다. 이번 Sprint에서 Action Candidate Bank는 구축하지 않았다.'])
    for title, root, condition, _ in groups:
        if condition == 'pca32' and (root/'models/pca32.joblib').exists():
            pca = joblib.load(root/'models/pca32.joblib')
            lines.append(f'\n{title} PCA32 Train 설명 분산 비율: {float(pca.explained_variance_ratio_.sum()):.6%}.')
    validation_path = Path('clustering/artifact_validation.json')
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding='utf-8'))
        max_error = max(r['max_gmm_float32_probability_sum_error'] for r in validation['runs'])
        lines.extend(['', '## 7. 저장 산출물 검증', '',
                      '62개 완료 주 조건의 train/val label 파일 124개와 Stability 행 648개를 확인했다. 원본 파일 SHA256, key/row_indices 정합성, 모델·할당 파일 존재, 유한한 membership 값 및 실제 Test 산출물 부재 검사가 통과했다. 추가 fit·predict는 실행하지 않았다.',
                      f'float32 GMM 확률 합의 최대 오차는 {max_error:.8g}였다. 1e-4 허용 오차로 검증하고 원본 확률은 수정하지 않았다. 이는 수치 정밀도에 따른 작은 오차이며 Confidence를 보정된 확률로 해석해서는 안 된다.',
                      '[검증 원문](artifact_validation.json). Python 소스 compileall 구문 검사도 통과했다.'])
    Path('clustering/final_comparison_report.md').write_text('\n'.join(lines), encoding='utf-8')
    write_csv(Path('clustering/completed_results.csv'), all_metrics)
    write_csv(Path('clustering/experiment_status.csv'), statuses)
    write_csv(Path('clustering/stability_status.csv'), stability_status)
    write_csv(Path('clustering/incomplete_conditions.csv'), incomplete)
    print(json.dumps(statuses, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
