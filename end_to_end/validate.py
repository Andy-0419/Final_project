"""Frozen inference checks on Train examples only. No training or Test split evaluation."""
import argparse
import copy
import importlib.metadata
import json
import logging
import tempfile

import numpy as np
import torch

from predictor.data import ReactionBatch, sample_key
from predictor.embedding_extractor import context_text
from predictor.trainer import predict_test as original_reference_inference
from .config import DEFAULT_CHECKPOINT, ROOT, resolve
from .pipeline import ReactionPipeline, saved_vectors, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',default=DEFAULT_CHECKPOINT)
    parser.add_argument('--report',default='end_to_end/validation_report.json')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    pipeline = ReactionPipeline(checkpoint=args.checkpoint)
    cfg = pipeline.training_config
    bank_before = pipeline.vectors.copy()
    metadata_before = sha256(pipeline.metadata_path)
    norm_diagnostics = pipeline.log_reference_norms()
    train_rows, parity_rows = [], []
    have_multiturn = have_long = False
    with resolve(cfg['dataset']).open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row.get('split') != 'train':
                continue
            if len(train_rows)<16:
                train_rows.append(row)
            is_multi = len(row['context'])>1
            count = len(pipeline.tokenizer(context_text(row),truncation=False)['input_ids'])
            if not parity_rows or (is_multi and not have_multiturn) or (count>256 and not have_long):
                parity_rows.append(row)
                have_multiturn |= is_multi
                have_long |= count>256
            if len(train_rows)==16 and have_multiturn and have_long:
                break
    assert len(train_rows)==16 and have_long
    parity_keys = [sample_key(row) for row in parity_rows]
    cached = saved_vectors(cfg['context_npz'],parity_keys)
    regenerated = np.concatenate([pipeline.encode_turns(row['context']) for row in parity_rows])
    np.testing.assert_allclose(regenerated,cached,atol=2e-5,rtol=2e-5)
    parity = [{'key':key,'token_count_before_truncation':len(pipeline.tokenizer(context_text(row),truncation=False)['input_ids']),
               'max_abs_error':float(np.max(np.abs(a-b)))}
              for key,row,a,b in zip(parity_keys,parity_rows,regenerated,cached)]

    keys = [sample_key(row) for row in train_rows]
    contexts = saved_vectors(cfg['context_npz'],keys)
    actions = saved_vectors(cfg['action_npz'],keys)
    batches = ReactionBatch(train_rows,dict(zip(keys,contexts)),dict(zip(keys,actions)),batch_size=16,shuffle=False)
    # Existing function name is predict_test, but its sole batch here contains
    # the 16 selected TRAIN rows above. No Test dataset loader is called.
    _, reference = original_reference_inference(pipeline.model,batches,device='cpu',expansion_loss=cfg['expansion_loss'])
    raw, processed = pipeline.predict_vectors(contexts,actions)
    reference_errors = {}
    for task in raw:
        np.testing.assert_allclose(raw[task],reference['logits'][task],atol=1e-6,rtol=1e-6)
        np.testing.assert_allclose(processed[task],reference['predictions'][task],atol=1e-6,rtol=1e-6)
        reference_errors[task] = float(np.max(np.abs(processed[task]-reference['predictions'][task])))

    text = 'I have been feeling lonely and worried about my work lately.'
    context = pipeline.encode_context(text)
    expanded = np.repeat(context,16,axis=0)
    raw_a, pred_a = pipeline.predict_vectors(expanded,pipeline.vectors)
    raw_b, pred_b = pipeline.predict_vectors(expanded,pipeline.vectors)
    context_again = pipeline.encode_context(text)
    np.testing.assert_array_equal(context,context_again)
    for task in raw_a:
        np.testing.assert_array_equal(raw_a[task],raw_b[task])
        np.testing.assert_array_equal(pred_a[task],pred_b[task])
    batch_single_error = {}
    for i in range(16):
        single,_ = pipeline.predict_vectors(context,pipeline.vectors[i:i+1])
        for task in single:
            difference = float(np.max(np.abs(single[task]-raw_a[task][i:i+1])))
            batch_single_error[task] = max(batch_single_error.get(task,0.),difference)
            np.testing.assert_allclose(single[task],raw_a[task][i:i+1],atol=2e-5,rtol=2e-5)

    before_rows = pipeline.infer(text)
    original_metadata = copy.deepcopy(pipeline.metadata)
    for action in pipeline.metadata.values():
        action['label_for_humans_only'] = 'metadata-is-never-a-model-input'
    after_rows = pipeline.infer(text)
    for a,b in zip(before_rows,after_rows):
        a,b = dict(a),dict(b)
        a.pop('label_for_humans_only'); b.pop('label_for_humans_only')
        assert a==b
    pipeline.metadata = original_metadata

    centroids = np.load(resolve('clustering/cluster_samples/kmeans_k16_centroids.npy'),allow_pickle=False)
    np.testing.assert_array_equal(pipeline.vectors,centroids)
    with np.load(resolve('clustering/outputs/real/run_20261110_144104_451543/labels/raw_kmeans_k16_train.npz'),allow_pickle=False) as d:
        found = np.flatnonzero(d['keys']==keys[0])
        assert len(found)==1
        cluster = int(d['labels'][found[0]])
    comparison_actions = np.stack([actions[0],pipeline.vectors[cluster]])
    comparison_raw,comparison_pred = pipeline.predict_vectors(np.repeat(contexts[:1],2,axis=0),comparison_actions)
    comparison = {'train_key':keys[0],'assigned_cluster_id':cluster,
                  'actual_agent_response':train_rows[0]['agent_response'],
                  'input_order':['actual_response_embedding','raw_centroid'],
                  'action_norms':np.linalg.norm(comparison_actions,axis=1).tolist(),
                  'predictions':{k:v.tolist() for k,v in comparison_pred.items()},
                  'note':'Same saved context, frozen model, different action vectors. Numerical sensitivity only; not an action quality evaluation.'}
    np.testing.assert_array_equal(pipeline.vectors,bank_before)
    assert sha256(pipeline.metadata_path)==metadata_before

    invalid_checks = []
    for bad in (np.full((16,384),np.nan,dtype=np.float32), np.zeros((16,383),dtype=np.float32)):
        with tempfile.TemporaryDirectory(dir=resolve('end_to_end')) as temporary:
            path = resolve(temporary)/'bad.npy'
            np.save(path,bad)
            try:
                ReactionPipeline(vectors=path)
            except ValueError:
                invalid_checks.append('rejected')
            else:
                raise AssertionError('Invalid Action Bank was accepted')
    report = {'status':'passed','checkpoint':str(pipeline.checkpoint_path.relative_to(ROOT)),
              'checkpoint_sha256':sha256(pipeline.checkpoint_path),'checkpoint_epoch':pipeline.epoch,
              'architecture':cfg['model'],'strict_state_loading':True,
              'source_reuse':['predictor.model_c.build_predictor','predictor.embedding_extractor.context_text',
                              'predictor.embedding_extractor.encode'],
              'postprocessing_reference':'predictor.trainer.predict_test on 16 Train rows ONLY',
              'reference_postprocess_max_abs_error':reference_errors,
              'context_encoder':{'name':'sentence-transformers/all-MiniLM-L6-v2',
                                 'revision':getattr(pipeline.encoder.config,'_commit_hash',None),
                                 'max_length':256,'pooling':'masked mean','l2_normalized':True,
                                 'saved_train_embedding_parity':parity},
              'inputs':{'context_shape':[16,384],'action_shape':[16,384],'dtype':'float32'},
              'heads':{k:{'logit_shape':list(v.shape),'dtype':str(v.dtype),
                          'processed_shape':list(pred_a[k].shape),'processed_min':float(pred_a[k].min()),
                          'processed_max':float(pred_a[k].max())} for k,v in raw_a.items()},
              'same_input_reproducibility':'bitwise equal context embeddings and raw logits on CPU',
              'batch16_vs_single_max_abs_error':batch_single_error,
              'metadata_excluded_from_model_input':True,'bank_unchanged':True,
              'bank_equals_original_centroids_row_for_row':True,'bank_sha256':sha256(pipeline.vector_path),
              'asset_metadata_integrity':pipeline.asset_verification,
              'norm_diagnostics':norm_diagnostics,'actual_response_vs_centroid':comparison,
              'invalid_bank_checks':invalid_checks,'nan_inf_checks':'passed',
              'test_split_evaluated':False,'training_performed':False,'action_ranking_or_selection':False,
              'versions':{p:importlib.metadata.version(p) for p in ('torch','keras','transformers','numpy')}}
    output = resolve(args.report)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(f'PASS: {output}; all references are Train-only; no training, Test evaluation, or action selection.')


if __name__ == '__main__':
    main()
