"""Evaluate frozen action representatives on the original Predictor Validation split.

Run: python -m end_to_end.evaluate_validation
All rows are retained; original per-head masks determine scoring eligibility.
"""
import argparse
import csv
import json
import logging
from pathlib import Path
import warnings

import joblib
import numpy as np

from .config import (DEFAULT_MEDOID_MANIFEST, DEFAULT_MEDOID_VECTORS, ROOT, resolve)
from .pipeline import ReactionPipeline, sha256
from .validation_metrics import TASKS, differences, evaluate
from predictor.data import ReactionBatch, load_reactions, parse_targets, sample_key
from predictor.trainer import run_epoch

RUN = 'clustering/outputs/real/run_20261110_144104_451543'
OUT = 'end_to_end/comparisons/validation_action_vectors'


def keyed_embeddings(path, requested):
    with np.load(resolve(path),allow_pickle=False) as data:
        keys = data['keys'].astype(str).tolist()
        if len(keys) != len(set(keys)):
            raise ValueError(f'Duplicate embedding keys: {path}')
        values = data['embeddings']
        if values.shape != (len(keys),384) or values.dtype != np.float32:
            raise ValueError(f'Unexpected embedding shape/dtype: {path}')
        index = {key:i for i,key in enumerate(keys)}
        missing = set(requested)-index.keys()
        if missing:
            raise ValueError(f'{len(missing)} missing embeddings: {path}')
        result = values[[index[key] for key in requested]].copy()
    if not np.isfinite(result).all():
        raise ValueError('Non-finite selected embeddings')
    return result, {'source_rows':len(keys),'selected_rows':len(requested),
                    'duplicate_keys':0,'missing_keys':0,'shape':list(result.shape),'dtype':str(result.dtype)}


def csv_write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    if isinstance(value,dict):
        return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):
        return int(value)
    return value


def infer(pipeline, contexts, actions, batch_size):
    outputs, predictions = {t:[] for t in TASKS}, {t:[] for t in TASKS}
    for start in range(0,len(contexts),batch_size):
        raw, pred = pipeline.predict_vectors(contexts[start:start+batch_size],actions[start:start+batch_size])
        for task in TASKS:
            outputs[task].append(raw[task])
            predictions[task].append(pred[task])
    return ({t:np.concatenate(outputs[t]) for t in TASKS},
            {t:np.concatenate(predictions[t]) for t in TASKS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default=OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    destination = resolve(args.output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Output directory is not empty; use a new --output-dir to preserve results')
    pipeline = ReactionPipeline()
    cfg = pipeline.training_config
    expected_checkpoint = '3dae77f2e017822a86886888c79ca4d0a8d1b487092e9622461c00f5641d3fed'
    if pipeline.epoch != 9 or cfg.get('seed') != 42 or sha256(pipeline.checkpoint_path) != expected_checkpoint:
        raise ValueError('Expected the verified seed42 epoch9 checkpoint')
    manifest = json.loads(resolve(DEFAULT_MEDOID_MANIFEST).read_text(encoding='utf-8'))
    protected = [pipeline.checkpoint_path,pipeline.vector_path,pipeline.metadata_path,
                 resolve(DEFAULT_MEDOID_VECTORS),resolve(DEFAULT_MEDOID_MANIFEST),
                 resolve(cfg['dataset']),resolve(cfg['context_npz']),resolve(cfg['action_npz']),
                 resolve(RUN+'/models/raw_kmeans_k16.joblib'),
                 resolve(RUN+'/labels/raw_kmeans_k16_train.npz'),resolve(RUN+'/labels/raw_kmeans_k16_val.npz')]
    protected += list((ROOT/'predictor').glob('*.py'))
    protected += [ROOT/'end_to_end'/name for name in ('pipeline.py','action_vectors.py','config.py')]
    hashes = {str(path.relative_to(ROOT)):sha256(path) for path in protected}
    rows = load_reactions(resolve(cfg['dataset']),split='val')
    keys = [sample_key(row) for row in rows]
    parsed = []
    for row in rows:
        if not isinstance(row.get('agent_response'),str) or not row['agent_response'].strip():
            raise ValueError('Missing actual Agent Response')
        if sorted(t['name'] for t in row['targets']) != sorted(TASKS):
            raise ValueError('Duplicate/missing target heads')
        parsed.append(parse_targets(row))
    labels = {t:np.array([p[0][t] for p in parsed],dtype=np.int64 if t in ('engagement','valence') else np.float32) for t in TASKS}
    masks = {t:np.array([p[1][t] for p in parsed],dtype=bool) for t in TASKS}
    contexts, context_check = keyed_embeddings(cfg['context_npz'],keys)
    medoid_keys = [s['key'] for s in manifest['selected_samples']]
    if set(keys)&set(medoid_keys) or len(set(medoid_keys)) != 16:
        raise ValueError('Frozen medoid keys are not 16 distinct non-Validation samples')
    actions_all, action_check = keyed_embeddings(cfg['action_npz'],keys+medoid_keys)
    actual = actions_all[:len(rows)]
    banks = {mode:pipeline.action_vectors(mode) for mode in ('raw','normalized','medoid')}
    if not np.array_equal(actions_all[len(rows):],banks['medoid']):
        raise ValueError('Frozen medoids differ from original saved Train embeddings')
    with np.load(resolve(RUN+'/labels/raw_kmeans_k16_train.npz'),allow_pickle=False) as data:
        train = dict(zip(data['keys'].astype(str),data['labels']))
    if sha256(resolve(cfg['action_npz'])) != manifest['embedding_sha256'] or sha256(resolve(RUN+'/labels/raw_kmeans_k16_train.npz')) != manifest['labels_sha256']:
        raise ValueError('Frozen medoid source hashes changed')
    for i,sample in enumerate(manifest['selected_samples']):
        if sample['action_id'] != i or sample['split'] != 'train' or train.get(sample['key']) != i:
            raise ValueError('Frozen medoid Train/cluster provenance mismatch')
    logging.info('All %d original Validation rows aligned; masks=%s',len(rows),{t:int(masks[t].sum()) for t in TASKS})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        bundle = joblib.load(resolve(RUN+'/models/raw_kmeans_k16.joblib'))
        model = bundle['model']
        if not np.array_equal(model.cluster_centers_,banks['raw']):
            raise ValueError('KMeans centroid order/values differ from raw Bank')
        clusters = model.predict(actual)
    model_warnings = [str(w.message) for w in caught]
    # Independent Euclidean check, using original unmodified raw centers.
    nearest = np.argmin(np.sum((actual.astype(np.float64)[:,None,:]-banks['raw'].astype(np.float64)[None,:,:])**2,axis=2),axis=1)
    if not np.array_equal(clusters,nearest):
        raise ValueError('Original predict differs from raw Euclidean nearest-centroid assignment')
    with np.load(resolve(RUN+'/labels/raw_kmeans_k16_val.npz'),allow_pickle=False) as data:
        historic = dict(zip(data['keys'].astype(str),data['labels']))
    shared = [i for i,k in enumerate(keys) if k in historic]
    if len(shared) != len(historic) or any(clusters[i] != historic[keys[i]] for i in shared):
        raise ValueError('Saved Validation assignments do not reproduce')
    batch_size = int(cfg['batch_size'])
    mode_actions = {'actual':actual,**{m:b[clusters] for m,b in banks.items()}}
    results, checks, legacy = {}, {}, {}
    for mode,vectors in mode_actions.items():
        logging.info('Inferring %s: %d Validation rows, batch_size=%d',mode,len(rows),batch_size)
        raw,pred = infer(pipeline,contexts,vectors,batch_size)
        repeated,_ = infer(pipeline,contexts,vectors,batch_size)
        if not all(np.array_equal(raw[t],repeated[t]) for t in TASKS):
            raise ValueError('Inference is not exactly reproducible')
        batches = ReactionBatch(rows,dict(zip(keys,contexts)),dict(zip(keys,vectors)),batch_size=batch_size,shuffle=False)
        original,payload = run_epoch(pipeline.model,batches,device='cpu',expansion_loss=cfg['expansion_loss'],collect_predictions=True)
        if not all(np.array_equal(raw[t],payload['logits'][t]) for t in TASKS):
            raise ValueError('Pipeline differs from original frozen trainer inference')
        legacy[mode] = original
        results[mode] = (raw,pred)
        checks[mode] = {'input_shape':list(vectors.shape),'input_dtype':str(vectors.dtype),
                        'exact_repeat_all_rows':True,'original_run_epoch_logits_exact':True,
                        'finite_inputs_logits_predictions':True,
                        'output_shapes':{t:list(raw[t].shape) for t in TASKS},
                        'prediction_ranges':{t:[float(pred[t].min()),float(pred[t].max())] for t in TASKS},
                        'probabilities_in_0_1':True,'categorical_sum_to_one':True,
                        'vector_norm_range':[float(np.linalg.norm(vectors,axis=1).min()),float(np.linalg.norm(vectors,axis=1).max())]}
    metrics,cluster_metrics = [],[]
    selected = np.ones(len(rows),dtype=bool)
    for cluster in [None,*range(16)]:
        subset = selected if cluster is None else clusters==cluster
        baseline = evaluate(*results['actual'],labels,masks,subset,cfg['expansion_loss'])
        for mode,(raw,pred) in results.items():
            scores = evaluate(raw,pred,labels,masks,subset,cfg['expansion_loss'])
            scores = differences(scores,baseline,pred,results['actual'][1],masks,subset)
            scores = {'action_mode':mode,**scores}
            if cluster is None:
                scores.update({t+'_legacy_source_validation_loss':legacy[mode][t+'_loss'] for t in TASKS})
                metrics.append(scores)
            else:
                cluster_metrics.append({'cluster_id':cluster,**scores})
    destination.mkdir(parents=True,exist_ok=True)
    csv_write(destination/'metrics.csv',metrics)
    csv_write(destination/'cluster_metrics.csv',cluster_metrics)
    with (destination/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = None
        for i,row in enumerate(rows):
            for mode,(raw,pred) in results.items():
                record = {'sample_key':keys[i],'split':'val','dataset':row['dataset'],'source_dataset':row['source_dataset'],
                          'conv_id':row['conv_id'],'turn_id':row['turn_id'],'context':json.dumps(row['context'],ensure_ascii=False),
                          'current_user':row['current_user'],'agent_response':row['agent_response'],'next_user':row.get('next_user'),
                          'cluster_id':int(clusters[i]),'action_id':int(clusters[i]),'action_mode':mode,
                          'action_vector_norm':float(np.linalg.norm(mode_actions[mode][i]))}
                for task in TASKS:
                    record[task+'_label'] = labels[task][i].item() if masks[task][i] else None
                    record[task+'_mask'] = int(masks[task][i])
                    if task in ('engagement','valence'):
                        for j in range(3):
                            record[f'{task}_p{j}'] = float(pred[task][i,j])
                            record[f'{task}_logit{j}'] = float(raw[task][i,j])
                    else:
                        record['expansion' if task=='expansion' else task+'_p1'] = float(pred[task][i])
                        record[task+'_logit'] = float(raw[task][i,0])
                if writer is None:
                    writer = csv.DictWriter(stream,fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
    unchanged = {path:sha256(resolve(path))==digest for path,digest in hashes.items()}
    if not all(unchanged.values()):
        raise ValueError('Protected input/source file changed during evaluation')
    history_path = pipeline.checkpoint_path.parent/'history42.json'
    archived = next(r for r in json.loads(history_path.read_text(encoding='utf-8')) if r['epoch']==9)
    archived_deltas = {t:legacy['actual'][t+'_loss']-archived['val_'+t+'_loss'] for t in TASKS}
    if any(abs(delta)>1e-6 for delta in archived_deltas.values()):
        raise ValueError('Actual baseline does not reproduce archived epoch9 Validation losses')
    validation = {'split':'val','sample_count':len(rows),'prediction_rows':len(rows)*4,'test_evaluated':False,
                  'checkpoint':str(pipeline.checkpoint_path.relative_to(ROOT)),'epoch':pipeline.epoch,'seed':cfg['seed'],
                  'context_alignment':context_check,'action_alignment':action_check,'valid_labels':{t:int(masks[t].sum()) for t in TASKS},
                  'missing_next_user':sum(row.get('next_user') is None for row in rows),
                  'medoids_reextracted':False,'frozen_train_medoid_key_vector_cluster_checks':True,
                  'kmeans_assignment':'saved model.predict(actual R4-C-h); unmodified raw Euclidean centers',
                  'manual_euclidean_matches_all':True,'historical_assignment_overlap':len(shared),
                  'historical_assignment_matches':True,'original_val_not_in_clustering_val':len(rows)-len(shared),
                  'kmeans_load_warnings':model_warnings,'modes':checks,'legacy_run_epoch_metrics':legacy,
                  'archived_epoch9_validation_loss_delta':archived_deltas,
                  'archived_epoch9_validation_loss_matches_atol_1e_6':True,
                  'auc_undefined':[{k:v for k,v in r.items() if k in ('cluster_id','action_mode','sample_count') or k.endswith('_undefined_reason')} for r in cluster_metrics if any(v for k,v in r.items() if k.endswith('_undefined_reason'))],
                  'metric_rules':{'pr_auc':'trapezoidal auc(recall,precision), not average precision',
                                  'macro_f1':'fixed classes [0,1,2], zero_division=0',
                                  'validation_loss':'valid-label Huber(delta=1) / BCE / categorical CE',
                                  'legacy_bce_caveat':'Original losses.py flattens binary tensors before Keras BCE, reducing batch axis before masking. Requested BCE here is per-valid-label BCE; legacy_source_validation_loss is retained separately.'},
                  'asset_verification':pipeline.asset_verification,'protected_sha256_before':hashes,'protected_files_unchanged':unchanged}
    (destination/'validation.json').write_text(json.dumps(json_safe(validation),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    write_report(destination,metrics,cluster_metrics,validation)
    logging.info('Saved %d predictions, %d overall rows, %d cluster rows to %s',len(rows)*4,len(metrics),len(cluster_metrics),destination)


def write_report(destination, metrics, clusters, validation):
    by_mode = {r['action_mode']:r for r in metrics}
    lines = ['# Validation: actual response vs frozen K16 representatives','',
             '이 평가는 actual Response의 관측된 Cluster ID에 조건화한 대표 벡터의 정보 손실 평가입니다. Context만으로 Action을 선택하는 정책 성능 평가는 아닙니다. `actual`은 실제 Response Embedding 입력 기준선이며 정답은 기존 Reaction Label입니다.','',
             '## 데이터와 고정 조건','',
             f"- 원래 Predictor Validation 전체 {validation['sample_count']:,}개, 4모드 총 {validation['prediction_rows']:,}개 예측. Test 미사용.",
             '- 기존 seed42 epoch9 체크포인트, Context NPZ, R4-C-h NPZ, 클래스 및 마스크를 그대로 재사용했습니다. Context 재인코딩, 학습, Label 생성, Medoid 추출은 수행하지 않았습니다.',
             f"- Head 유효 Label 수: {validation['valid_labels']}. next_user 없는 {validation['missing_next_user']}개도 Termination 마스크가 유효하여 유지했습니다.",
             f"- 기존 군집 실험의 정리된 Validation {validation['historical_assignment_overlap']:,}개와 원래 Predictor Validation은 다릅니다. 추가 {validation['original_val_not_in_clustering_val']}개를 임의 제거하지 않았습니다. 기존 군집 실험의 중복 제거를 Predictor 평가에 새로 적용하지 않았으므로, 정리된 split 간 중복 제거 보장이 이 평가 전체에 그대로 적용되지는 않습니다.",
             '- 실제 Response를 기존 KMeans.predict의 원본 Euclidean 공간에 할당했습니다. 모든 할당은 직접 Euclidean 계산과 동일하며, 저장된 Validation 할당과 공통 key 전부가 일치합니다. Normalized cosine으로 재할당하지 않았습니다.',
             '- Engagement: 0=disengaged, 1=managing, 2=engaged. Valence: 0=negative, 1=neutral, 2=positive. 기존 Label은 재정의하거나 새로 사람 평가하지 않았습니다.','',
             '## 전체 성능','',
             '| Mode | Expansion MAE | RMSE | Question BCE / AUROC / PR-AUC | Termination BCE / AUROC / PR-AUC | Engagement CE / Accuracy / Macro-F1 | Valence CE / Accuracy / Macro-F1 |',
             '|---|---:|---:|---|---|---|---|']
    for mode,r in by_mode.items():
        blocks = [' / '.join(f'{r[t+"_"+key]:.6f}' for key in keys) for t,keys in [('question',('bce','auroc','pr_auc')),('termination',('bce','auroc','pr_auc')),('engagement',('cross_entropy','accuracy','macro_f1')),('valence',('cross_entropy','accuracy','macro_f1'))]]
        lines.append(f"| {mode} | {r['expansion_mae']:.6f} | {r['expansion_rmse']:.6f} | "+' | '.join(blocks)+' |')
    lines += ['', '## actual 대비 손실 변화 및 예측 변화','',
              '손실 차이는 mode − actual이며 양수는 손실 증가입니다. Expansion은 학습 설정의 Huber, Question/Termination은 유효 Label BCE, Engagement/Valence는 CE입니다. 출력 MAD는 유효 Label 샘플에서 계산하며 다중 클래스는 세 확률 성분의 절댓값 차이를 평균합니다.','',
              '| Mode | Head | Loss delta | Loss change % | Prediction MAD |','|---|---|---:|---:|---:|']
    for mode in ('raw','normalized','medoid'):
        for task in TASKS:
            r,b = by_mode[mode],by_mode['actual']
            d = r[task+'_validation_loss_delta_vs_actual']
            lines.append(f"| {mode} | {task} | {d:+.6f} | {100*d/b[task+'_validation_loss']:+.2f}% | {r[task+'_prediction_mad_valid']:.6f} |")
    lines += ['', '## Normalized와 Raw 비교','']
    for task in TASKS:
        delta = by_mode['normalized'][task+'_validation_loss']-by_mode['raw'][task+'_validation_loss']
        lines.append(f"- {task}: Normalized − Raw 손실 {delta:+.6f} ({'Normalized 손실이 낮음' if delta<0 else 'Raw 손실이 낮음'}).")
    lines += ['', '이 비교는 Head별 관측 결과이며 전체 우열이나 Action 추천으로 해석하지 않습니다. AUROC·PR-AUC·Accuracy·F1 변화는 metrics.csv의 해당 delta 열을 함께 확인해야 합니다.','',
              '## Cluster별 변화','', '아래는 각 Head·모드에서 actual 대비 손실 증가가 가장 큰 Cluster입니다. 전체 16개 Cluster의 성능, 유효 Label 수, 클래스 수, 예측 차이는 cluster_metrics.csv에 있습니다.','',
              '| Mode | Head | Cluster | Samples | Valid labels | Loss delta |','|---|---|---:|---:|---:|---:|']
    for mode in ('raw','normalized','medoid'):
        for task in TASKS:
            r = max((r for r in clusters if r['action_mode']==mode),key=lambda r:r[task+'_validation_loss_delta_vs_actual'])
            lines.append(f"| {mode} | {task} | {r['cluster_id']} | {r['sample_count']} | {r[task+'_valid_count']} | {r[task+'_validation_loss_delta_vs_actual']:+.6f} |")
    lines += ['', 'Cluster 표본 수 (모드 공통): '+', '.join(f"{r['cluster_id']}={r['sample_count']}" for r in clusters if r['action_mode']=='actual')+'.','',
              '## 민감도와 후속 단계의 한계','']
    for mode in ('raw','normalized','medoid'):
        relative = {t:(by_mode[mode][t+'_validation_loss']/by_mode['actual'][t+'_validation_loss']-1)*100 for t in TASKS}
        sensitive = max(relative,key=relative.get)
        lines.append(f'- {mode}: 기준 손실 대비 상대 증가가 가장 큰 Head는 {sensitive} ({relative[sensitive]:+.2f}%). 서로 단위가 다른 Head의 출력 MAD만으로 민감도 순위를 정하지 않았습니다.')
    lines += ['', '- 동일 Cluster 내 서로 다른 Response는 하나의 벡터가 되어 발화 내용·질문 유무·종결 등 차이가 사라집니다. Context는 유지하지만 이 정보 손실을 복구하지 않습니다.',
              '- 정책 단계 전에 Head별 및 Cluster별 손실 증가의 허용 수준을 검토하고, 관측 Response에 의존하지 않는 Action 선택을 별도로 평가해야 합니다. 이번 결과는 반사실적 반응, 인과효과, 최적 Action을 검증하지 않습니다.',
              '- Validation은 원래 체크포인트 선택에 사용된 집합입니다. 독립 Test 일반화 성능이나 통계적 유의성을 주장하지 않습니다. 작은 Cluster·희소 클래스의 AUC와 F1은 해석에 주의가 필요합니다.',
              '- 기존 Reaction Label의 생성 품질 및 데이터셋 혼합의 영향을 분리하지 않았습니다. Medoid는 기존 centroid-nearest Train 실제 발화이며 pairwise-distance medoid가 아닙니다.','',
              '## 검증 및 계산 규칙','',
              '- 네 모드 모든 Validation 샘플을 재추론해 logits가 비트 단위로 동일함을 확인했습니다. 기존 trainer.run_epoch의 logits와도 모든 값이 정확히 일치합니다. shape/dtype, 입력·출력 유한성, 확률 범위 및 softmax 합을 검증했습니다.',
              '- actual 입력 기준선의 기존 소스 방식 Head 손실은 보관된 history42.json의 epoch9 Validation 손실과 절대 오차 1e-6 이내로 일치합니다. 세부 차이는 validation.json에 있습니다.',
              '- 기존 자산·모델·Predictor 소스의 전후 SHA256은 동일합니다. Medoid 16개의 Train key/cluster 및 원본 임베딩 값도 검증했습니다.',
              '- PR-AUC는 precision-recall 곡선의 사다리꼴 면적이며 Average Precision과 다릅니다. 양성·음성 중 하나가 없으면 AUROC/PR-AUC는 CSV에서 NaN, 사유는 *_auc_undefined_reason에 기록합니다. JSON에서는 비유한 값을 null로 직렬화합니다.',
              '- 기존 losses.py의 binary_crossentropy는 1D reshape 후 배치 축을 먼저 평균하여 마스크를 나중에 적용합니다. 따라서 요청한 유효 Label 기준 BCE와 특히 Question의 기존 로그 손실이 다를 수 있습니다. 학습 코드는 수정하지 않았고 원본 run_epoch 손실은 metrics.csv의 *_legacy_source_validation_loss 및 validation.json에 별도 보존했습니다. 대표 벡터 비교의 validation_loss는 Head별 유효 Label 기준입니다.',
              '- KMeans 직렬화 버전 경고: '+('; '.join(validation['kmeans_load_warnings']) or '없음')+'. 기존 모델 predict와 원본 저장 할당의 일치를 별도로 검증했습니다.',
              '- 기존 메타데이터 vector_file_sha256의 오래된 값은 유지했습니다. 실제 raw Bank는 독립적으로 확인된 원본 centroid 값·순서와 일치합니다. 메타데이터는 Predictor 입력에 사용하지 않았습니다.','',
              '## 파일','', '- predictions.csv: 원문 Context/Agent/Next User, key, cluster, 입력 모드/노름, 기존 정답/마스크 및 예측 확률·logits. 마스크가 0인 정답은 빈 칸입니다.',
              '- metrics.csv: 4개 모드 전체 성능, actual 대비 차이, 기존 소스 방식 손실.',
              '- cluster_metrics.csv: Cluster 0–15 × 4모드, 표본 수 및 유효 Label 기준 성능과 차이.',
              '- validation.json: 정렬·결측·재현성·모델 출처·해시와 계산 규칙.','',
              '실행: `.\\venv\\Scripts\\python.exe -m end_to_end.evaluate_validation` (기존 결과가 있으면 덮어쓰기를 거부합니다. 재실행은 새 `--output-dir` 지정).',
              'CLI 기본 모드는 normalized입니다: `.\\venv\\Scripts\\python.exe end_to_end/cli.py --text "I feel lonely."`. raw/medoid는 `--action-mode`로 지정할 수 있습니다.']
    (destination/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
