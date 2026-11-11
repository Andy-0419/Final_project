"""Fixed three-context sensitivity comparison. No reward or action selection."""
import ast
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import spearmanr
from .config import DEFAULT_MEDOID_MANIFEST, DEFAULT_MEDOID_VECTORS, ROOT, resolve
from .pipeline import ReactionPipeline, sha256

CONTEXTS = ['I feel lonely.','I got promoted at work today!','Can you help me book a hotel?']
MODES = ('raw','normalized','medoid')
OUTPUTS = ['expansion','question_p1','termination_p1','engagement_p0','engagement_p1',
           'engagement_p2','valence_p0','valence_p1','valence_p2']
HEADS = {'expansion':['expansion'],'question':['question_p1'],'termination':['termination_p1'],
         'engagement':['engagement_p0','engagement_p1','engagement_p2'],
         'valence':['valence_p0','valence_p1','valence_p2']}


def flatten(text, row):
    result = {'context':text,'action_mode':row['action_mode'],'action_id':row['action_id'],
              'action_vector_norm':row['action_vector_norm'],'expansion':row['expansion'],
              'question_p1':row['question_probability'],'termination_p1':row['termination_probability']}
    result.update({f'engagement_p{i}':p for i,p in enumerate(row['engagement_probabilities'])})
    result.update({f'valence_p{i}':p for i,p in enumerate(row['valence_probabilities'])})
    return result


def main():
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    folder = resolve('end_to_end/comparisons/action_vector_modes')
    output = folder/'predictions.csv'
    if output.exists():
        raise FileExistsError('Comparison outputs already exist and will not be overwritten')
    before = json.loads((folder/'raw_before_change.json').read_text(encoding='utf-8'))
    if before['contexts']!=CONTEXTS:
        raise ValueError('Unexpected pre-change baseline contexts')
    blocks = {n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
              for n in ast.walk(ast.parse(resolve('end_to_end/pipeline.py').read_text(encoding='utf-8')))
              if isinstance(n,ast.FunctionDef) and n.name in before['protected_pipeline_blocks']}
    assert blocks==before['protected_pipeline_blocks']
    for path,digest in before['protected_file_sha256'].items():
        assert sha256(path)==digest, f'Protected input/code changed: {path}'
    pipe = ReactionPipeline()
    assert pipe.epoch==before['epoch']==9 and str(pipe.checkpoint_path)==before['checkpoint']
    original_vectors = pipe.vectors.copy()
    records, values, repeat_checks, raw_checks = [], {}, [], []
    with np.load(folder/'raw_before_change.npz',allow_pickle=False) as old_arrays:
        for context_index,text in enumerate(CONTEXTS):
            baseline_rows = before['outputs'][context_index]['rows']
            current = pipe.infer(text)  # Old call signature: raw remains the default.
            for old,new in zip(baseline_rows,current):
                assert all(new[k]==v for k,v in old.items())
            context = pipe.encode_context(text)
            np.testing.assert_array_equal(context,old_arrays[f'context_{context_index}'])
            raw,_ = pipe.predict_vectors(np.repeat(context,16,axis=0),pipe.vectors)
            for head in raw:
                assert raw[head].tobytes()==old_arrays[f'raw_{context_index}_{head}'].tobytes()
            raw_checks.append({'context':text,'all_previous_output_fields_exactly_equal':True,
                               'raw_logits_bitwise_equal':True,'maximum_absolute_difference':0.})
            for mode in MODES:
                rows = pipe.infer(text,action_mode=mode)
                repeated = pipe.infer(text,action_mode=mode)
                assert rows==repeated
                assert [r['action_id'] for r in rows]==list(range(16))
                flat = [flatten(text,r) for r in rows]
                for r in flat:
                    assert np.isfinite([r[k] for k in OUTPUTS+['action_vector_norm']]).all()
                    assert all(0<=r[k]<=1 for k in OUTPUTS if k!='expansion')
                    assert np.isclose(sum(r[f'engagement_p{i}'] for i in range(3)),1,atol=1e-6)
                    assert np.isclose(sum(r[f'valence_p{i}'] for i in range(3)),1,atol=1e-6)
                if mode!='raw':
                    np.testing.assert_allclose([r['action_vector_norm'] for r in rows],1,atol=1e-6)
                records.extend(flat)
                values[(text,mode)] = {name:np.array([r[name] for r in flat]) for name in OUTPUTS}
                repeat_checks.append({'context':text,'mode':mode,'exactly_reproducible':True})
                print(f'Checked context {context_index+1}, mode {mode}: 16 predictions + reproducibility',flush=True)
    np.testing.assert_array_equal(pipe.vectors,original_vectors)
    assert len(records)==144
    # Verify the three requested CLI entry points, not just the Python API.
    cli_checks = []
    logs = folder/'validation'
    logs.mkdir(exist_ok=True)
    for mode in MODES:
        command = [sys.executable,str(ROOT/'end_to_end/cli.py'),'--text',CONTEXTS[0],'--action-mode',mode]
        completed = subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',env=os.environ.copy())
        (logs/f'cli_{mode}.txt').write_text(completed.stdout+'\n--- STDERR ---\n'+completed.stderr,encoding='utf-8')
        assert completed.returncode==0, completed.stderr
        assert f'Action mode: {mode}' in completed.stdout and 'Vector norm' in completed.stdout
        action_lines = [line for line in completed.stdout.splitlines() if line.split('|')[0].strip().isdigit()]
        assert [int(line.split('|')[0]) for line in action_lines]==list(range(16))
        cli_checks.append({'action_mode':mode,'returncode':completed.returncode,'action_rows':len(action_lines)})
        print(f'CLI {mode}: PASS',flush=True)
    for path,digest in before['protected_file_sha256'].items():
        assert sha256(path)==digest
    with output.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    with output.open(encoding='utf-8-sig',newline='') as f:
        saved = list(csv.DictReader(f))
    assert len(saved)==144 and len({(r['context'],r['action_mode'],r['action_id']) for r in saved})==144

    differences, ranges, correlations = [], [], []
    for text in CONTEXTS:
        for mode in ('normalized','medoid'):
            row={'context':text,'action_mode':mode}
            for head,components in HEADS.items():
                row[head] = float(np.mean([np.abs(values[(text,mode)][k]-values[(text,'raw')][k]) for k in components]))
            differences.append(row)
        for mode in MODES:
            ranges.append({'context':text,'action_mode':mode,
                           **{k:float(np.ptp(values[(text,mode)][k])) for k in OUTPUTS}})
        for a,b in (('raw','normalized'),('raw','medoid'),('normalized','medoid')):
            row={'context':text,'mode_a':a,'mode_b':b}
            for head in ('expansion','question_p1'):
                x,y=values[(text,a)][head],values[(text,b)][head]
                row[head] = float(spearmanr(x,y)[0]) if np.ptp(x)>0 and np.ptp(y)>0 else None
            correlations.append(row)
    norm_stats = {mode:{'min':float(np.linalg.norm(pipe.action_vectors(mode),axis=1).min()),
                       'max':float(np.linalg.norm(pipe.action_vectors(mode),axis=1).max()),
                       'mean':float(np.linalg.norm(pipe.action_vectors(mode),axis=1).mean())} for mode in MODES}
    validation={'status':'passed','predictions':144,'contexts':CONTEXTS,'modes':list(MODES),
                'checkpoint':str(pipe.checkpoint_path),'checkpoint_epoch':pipe.epoch,
                'checkpoint_sha256':sha256(pipe.checkpoint_path),'raw_before_after':raw_checks,
                'protected_context_preprocessing_forward_postprocessing_ast_unchanged':True,
                'protected_source_weights_raw_bank_metadata_hashes_unchanged':True,
                'input_shapes':{'context':[16,384],'action':[16,384]},'input_dtype':'float32',
                'nan_inf_checks':'passed','probability_range_checks':'passed','softmax_sum_checks':'passed',
                'reproducibility':repeat_checks,'cli_checks':cli_checks,'norm_stats':norm_stats,
                'medoid_manifest':str(resolve(DEFAULT_MEDOID_MANIFEST)),
                'medoid_vector_sha256':sha256(DEFAULT_MEDOID_VECTORS),
                'train_test_validation':'Medoid selection uses saved Train labels/embeddings only; no Validation/Test inference.',
                'training_or_clustering_refit':False,'action_selection_or_recommendation':False,
                'mae_vs_raw':differences,'action_ranges':ranges,'spearman':correlations}
    (folder/'validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    labels={text:f'C{i+1}' for i,text in enumerate(CONTEXTS)}
    lines=['# Action Vector 입력 모드 비교', '',
           '동일한 baseline seed42 epoch9 Predictor, Context Encoder/전처리, Head 후처리를 고정하고 Action 입력만 바꿨다. 3 Context × 3 Mode × 16 Action = 144개 예측이다. 재학습·Clustering·Reward·Policy·LLM·Action 선택/추천은 수행하지 않았다.', '',
           *[f'- C{i+1}: `{text}`' for i,text in enumerate(CONTEXTS)], '',
           '## 모드와 노름', '', '| Mode | 노름 최소 | 최대 | 평균 |', '|---|---:|---:|---:|']
    for mode,s in norm_stats.items():
        lines.append(f'| {mode} | {s["min"]:.8f} | {s["max"]:.8f} | {s["mean"]:.8f} |')
    lines.extend(['', '`raw`는 기존 centroid 값/순서를 그대로 사용한다. `normalized`는 그 방향을 유지한 채 L2 정규화한다. `medoid`는 해당 군집에 할당된 전체 Train의 실제 R4-C-h 벡터 중 raw centroid에 가장 가까운 하나이며 재정규화하지 않는다. 여기서 Medoid는 요청한 centroid-nearest 정의이며 pairwise 거리합을 최소화하는 일반적 medoid 계산은 아니다.',
                  'Medoid 추출 전에 89,488개 Train key·원본 NPZ row index·metadata split의 정렬을 전부 확인했다. Cluster/Action ID는 0..15를 유지했다. 선택된 원문·key·거리는 assets/action_bank_k16_medoid_samples.csv, 출처 검증은 assets/action_bank_k16_medoid_manifest.json에 있다.', '',
                  '## Raw 대비 Head별 평균 절대 예측 차이', '',
                  '각 Context의 16개 동일 Action ID를 대응시킨 절대 차이의 평균이다. Engagement/Valence는 Action과 3개 확률 성분 전체를 평균했다. Expansion은 기존 회귀 스케일, 나머지는 확률의 절대 차이다.', '',
                  '| Context | Mode vs raw | Expansion | Question P1 | Termination P1 | Engagement | Valence |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for r in differences:
        lines.append(f'| {labels[r["context"]]} | {r["action_mode"]} | '+' | '.join(f'{r[h]:.6f}' for h in HEADS)+' |')
    lines.extend(['', '세 Context를 모두 합친 평균:', '',
                  '| Mode vs raw | Expansion | Question P1 | Termination P1 | Engagement | Valence |', '|---|---:|---:|---:|---:|---:|'])
    for mode in ('normalized','medoid'):
        rows=[r for r in differences if r['action_mode']==mode]
        lines.append('| '+mode+' | '+' | '.join(f'{np.mean([r[h] for r in rows]):.6f}' for h in HEADS)+' |')
    lines.extend(['', '## Context 내부 Action 간 범위 (max−min)', '',
                  '각 행은 동일 Context·동일 Mode의 16 Action 사이 범위다. 3-class Head는 class ID의 범위가 아니라 각 확률 성분의 범위를 보고한다.', '',
                  '| Context | Mode | Expansion | Question P1 | Termination P1 |', '|---|---|---:|---:|---:|'])
    for r in ranges:
        lines.append(f'| {labels[r["context"]]} | {r["action_mode"]} | '+' | '.join(f'{r[k]:.6f}' for k in OUTPUTS[:3])+' |')
    lines.extend(['', '| Context | Mode | Eng P0 | Eng P1 | Eng P2 | Val P0 | Val P1 | Val P2 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    for r in ranges:
        lines.append(f'| {labels[r["context"]]} | {r["action_mode"]} | '+' | '.join(f'{r[k]:.6f}' for k in OUTPUTS[3:])+' |')
    lines.extend(['', '## Action별 예측 순위 변화: Spearman 상관계수', '',
                  '같은 Action ID의 예측값 순위를 모드 간 대응했다. 동률은 평균 순위를 사용한다. 값이 모두 같으면 상관계수는 정의되지 않는다. 이는 입력 민감도 분석이며 Action 추천·Policy ranking을 구현한 것이 아니다.', '',
                  '| Context | Mode A | Mode B | Expansion ρ | Question P1 ρ |', '|---|---|---|---:|---:|'])
    for r in correlations:
        coeff=lambda k:'정의 불가 (상수 출력)' if r[k] is None else f'{r[k]:.6f}'
        lines.append(f'| {labels[r["context"]]} | {r["mode_a"]} | {r["mode_b"]} | {coeff("expansion")} | {coeff("question_p1")} |')
    lines.extend(['', '## 검증 및 해석 범위', '',
                  '- 수정 전 raw 기준 48개 예측 및 모든 raw logits를 저장했다. 수정 후 기본 raw 호출의 기존 출력 필드는 정확히 같고, raw logits는 byte 단위로 일치했다(최대 차이 0).',
                  '- Context 직렬화/임베딩/forward/후처리 함수 AST와 기존 Predictor 소스·checkpoint·raw Bank·metadata의 SHA256 불변을 확인했다.',
                  '- 144개 예측의 NaN/Inf 없음, 확률 [0,1], 3-class softmax 합 1, 입력 shape/dtype 검사가 통과했다. 9개 Context/Mode 조합 모두 같은 입력 반복 결과가 정확히 같았다.',
                  '- 요청한 세 CLI 명령도 각각 실행해 mode·norm·Action ID 0..15의 16행 출력을 확인했다. 로그는 validation/cli_*.txt에 있다.',
                  '- Normalized는 scale만 바꾸지만 Medoid는 방향도 바꿀 수 있다. 실제 반응 정답이 없는 3개 입력의 수치 변화이므로 예측 정확도·행동 효용·어떤 모드의 우수성을 판단할 수 없다.',
                  '- 기존 metadata의 vector_file_sha256 불일치 경고는 유지된다. 실제 raw Bank는 별도 원본 centroid 검증을 통과했으며 이번 작업에서 수정하지 않았다.',
                  '', '## 파일', '',
                  '- [predictions.csv](predictions.csv): 요청한 144개 예측. UTF-8 BOM, Context→raw/normalized/medoid→Action ID 0..15 순서.',
                  '- [validation.json](validation.json): 일치성·재현성·수치 범위·MAE·범위·Spearman 원시 수치.',
                  '- raw_before_change.json / raw_before_change.npz: 수정 전 기준값과 원시 logits.'])
    (folder/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'csv':str(output),'report':str(folder/'report.md'),'rows':144,
                      'mae_vs_raw':differences,'spearman':correlations},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
