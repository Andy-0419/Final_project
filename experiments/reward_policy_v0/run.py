"""Frozen, fixed-weight sensitivity analysis; no ground-truth reward optimization.

Run from repository root: python -m experiments.reward_policy_v0.run
"""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from contextlib import redirect_stdout

import numpy as np

from end_to_end.config import ROOT, resolve
from end_to_end.pipeline import ReactionPipeline, sha256
from end_to_end.cli import table
from reward import RewardConfig, score_actions
from policy import select_action

CONTEXTS = ['I feel lonely.','I got promoted at work today!','Can you help me book a hotel?']


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='experiments/reward_policy_v0/results')
    args=parser.parse_args()
    out=resolve(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Preserving existing results: specify a new --output-dir')
    pipeline=ReactionPipeline(action_mode='raw')
    config=RewardConfig()
    protected=[pipeline.checkpoint_path,pipeline.vector_path,pipeline.metadata_path]
    protected+=list((ROOT/'predictor').glob('*.py'))
    protected+=list((ROOT/'end_to_end/assets').glob('*'))
    protected+=list((ROOT/'end_to_end/comparisons').rglob('*'))
    protected=[p for p in protected if p.is_file()]
    before={str(p.relative_to(ROOT)):sha256(p) for p in protected}
    golden=json.loads(resolve('end_to_end/comparisons/action_vector_modes/raw_before_change.json').read_text(encoding='utf-8'))
    checks={'mode_checks':{},'protected_sha256_before':before,'seed':42,'epoch':pipeline.epoch,
            'weights':dict(config.weights),'no_training':True,'no_test_evaluation':True,
            'no_validation_next_user_labels_used':True}
    scores, summaries, ablations, selections=[],[],[],[]
    stored=[]
    # Three requested online contexts, plus a deterministic small Validation sample.
    # Stream only original context turns and identifying fields; no target access.
    validation=[]
    with resolve(pipeline.training_config['dataset']).open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row.get('split')=='val':
                validation.append((row['context'],{k:row[k] for k in ('dataset','source_dataset','conv_id','turn_id')}))
                if len(validation)==8: break
    cases=[(f'text_{i}',text,None,'requested') for i,text in enumerate(CONTEXTS)]
    cases += [(f'validation_{i}',json.dumps(turns,ensure_ascii=False),turns,'validation_context_only') for i,(turns,_) in enumerate(validation)]
    for case_id,context,turns,source in cases:
        print('Scoring',case_id,flush=True)
        if turns is None:
            rows=pipeline.infer(context)
        else:
            # Reuse the exact original context serialization, encoder and postprocessing.
            encoded=pipeline.encode_turns(turns)
            _,pred=pipeline.predict_vectors(np.repeat(encoded,16,axis=0),pipeline.action_vectors('raw'))
            rows=[dict(action_id=i,action_mode='raw',expansion=float(pred['expansion'][i]),
                       question_probability=float(pred['question'][i]),termination_probability=float(pred['termination'][i]),
                       engagement_probabilities=pred['engagement'][i].tolist(),valence_probabilities=pred['valence'][i].tolist()) for i in range(16)]
        scored=score_actions(rows,config)
        selected=select_action(scored)
        stored.append(dict(context_id=case_id,context=context,source=source,policy=selected))
        rewards=np.array([a['reward'] for a in selected['ranked_actions']])
        top5=[a['action_id'] for a in selected['ranked_actions'][:5]]
        selections.append(dict(context_id=case_id,context=context,source=source,action_mode='raw',
                               selected_action_id=selected['selected_action_id'],selected_reward=selected['selected_reward'],
                               top5_action_ids=json.dumps(top5),top1_top2_gap=float(rewards[0]-rewards[1]),
                               reward_range=float(np.ptp(rewards)),
                               near_tie_pairs_within_1e_3=sum(abs(float(a-b))<=1e-3 for i,a in enumerate(rewards) for b in rewards[i+1:])))
        for action in selected['ranked_actions']:
            record=dict(context_id=case_id,context=context,source=source,action_mode='raw',action_id=action['action_id'],
                        rank=action['rank'],reward=action['reward'],selected_action_id=selected['selected_action_id'],top5_action_ids=json.dumps(top5))
            raw=action['reaction_prediction']
            record.update(expansion=raw['expansion'],question_p1=raw['question_probability'],termination_p1=raw['termination_probability'])
            for task in ('engagement','valence'):
                record.update({f'{task}_p{i}':p for i,p in enumerate(raw[task+'_probabilities'])})
            for head in config.weights:
                record[head+'_score']=action['scores'][head]
                record[head+'_contribution']=action['contributions'][head]
            scores.append(record)
        for head in config.weights:
            values=np.array([a['scores'][head] for a in scored])
            contributions=values*config.weights[head]
            summaries.append(dict(context_id=case_id,source=source,head=head,weight=config.weights[head],
                                  score_min=float(values.min()),score_max=float(values.max()),score_range=float(np.ptp(values)),
                                  contribution_min=float(contributions.min()),contribution_max=float(contributions.max()),
                                  contribution_mean=float(contributions.mean()),contribution_range=float(np.ptp(contributions)),
                                  contribution_std=float(contributions.std(ddof=0)),
                                  termination_shared_constant=.2 if head=='termination' else 0.))
            # Remove only this contribution. Do not renormalize other weights.
            without=[dict(a,reward=a['reward']-a['contributions'][head]) for a in scored]
            dropped=select_action(without)
            ablations.append(dict(context_id=case_id,head_removed=head,original_top1=selected['selected_action_id'],
                                  ablated_top1=dropped['selected_action_id'],top1_changed=selected['selected_action_id']!=dropped['selected_action_id'],
                                  remaining_weights_renormalized=False))
    # Full end-to-end repeat, golden numeric predictions, mode and display compatibility.
    for mode in ('raw','normalized','medoid'):
        mode_results=[]
        for i,text in enumerate(CONTEXTS):
            rows=pipeline.infer(text,mode)
            repeated=pipeline.infer(text,mode)
            assert rows==repeated
            original=score_actions(rows)
            result=pipeline.infer_policy(text,mode)
            assert result==select_action(original)
            assert [r['action_id'] for r in rows]==list(range(16))
            if mode=='raw':
                reference=golden['outputs'][i]['rows']
                for a,b in zip(rows,reference):
                    for key in ('expansion','question_probability','termination_probability','engagement_probabilities','valence_probabilities'):
                        assert np.array_equal(np.asarray(a[key]),np.asarray(b[key])),(text,key)
            output=io.StringIO()
            with redirect_stdout(output): table(rows)
            assert 'No action selection or ranking.' in output.getvalue()
            mode_results.append(dict(context=text,selected_action_id=result['selected_action_id'],reward=result['selected_reward']))
        checks['mode_checks'][mode]=dict(exact_repeat_predictions=True,policy_matches_scoring=True,
                                        action_ids_in_order=True,legacy_table_supported=True,selections=mode_results)
    checks['raw_golden_predictions_exact']=True
    checks['protected_files_unchanged']={p:sha256(resolve(p))==digest for p,digest in before.items()}
    assert all(checks['protected_files_unchanged'].values())
    checks['validation_context_sources']=[metadata for _,metadata in validation]
    checks['case_count']=len(cases)
    out.mkdir(parents=True,exist_ok=True)
    for name,data in [('action_scores',scores),('head_sensitivity',summaries),('head_ablations',ablations),('selections',selections)]:
        write_csv(out/(name+'.csv'),data)
    (out/'policy_outputs.json').write_text(json.dumps(stored,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Reward Policy v0: fixed-weight sensitivity','',
           'Frozen seed42 epoch9 Predictor + unchanged raw K16 Action Bank. This is heuristic predicted-next-user scoring, not causal reward validation or learned policy evaluation.',
           '', '## Requested contexts','', '| Context | Selected Action | Reward | Top 5 | Top1–Top2 gap |', '|---|---:|---:|---|---:|']
    for r in selections[:3]:
        lines.append(f"| {r['context']} | C{r['selected_action_id']} | {r['selected_reward']:.8f} | {r['top5_action_ids']} | {r['top1_top2_gap']:.8f} |")
    lines+=['','## Contribution sensitivity','',
            'Action-wise standard deviation uses ddof=0. Leave-one-head-out subtracts that weighted contribution without renormalizing the remaining weights. Near ties are descriptive pairs with absolute reward difference <= 0.001; selection itself uses exact ties only.',
            '', '| Head | Mean contribution range | Mean contribution SD | Top-1 changes / contexts |','|---|---:|---:|---:|']
    for head in config.weights:
        rs=[r for r in summaries if r['head']==head]
        changed=sum(r['top1_changed'] for r in ablations if r['head_removed']==head)
        lines.append(f"| {head} | {np.mean([r['contribution_range'] for r in rs]):.8f} | {np.mean([r['contribution_std'] for r in rs]):.8f} | {changed}/{len(cases)} |")
    counts=Counter(r['selected_action_id'] for r in selections)
    lines+=['',f'Selected Action counts across {len(cases)} contexts: {dict(sorted(counts.items()))}. Repetition in this small ordered context sample does not establish general policy collapse.',
            '', f"Near-tie pairs (<=0.001), per context: {[(r['context_id'],r['near_tie_pairs_within_1e_3']) for r in selections]}.",
            '', 'Termination contributes 0.20 − 0.20*p_termination. The shared +0.20 shifts all rewards equally and cannot change ranking. Only -0.20*p_termination varies across Actions; the range, SD and ablation table quantify that influence. A large mean contribution does not imply ranking dominance.',
            '', 'For the three requested contexts, Termination contribution ranges are '+', '.join(f"{r['context_id']}={r['contribution_range']:.8g}" for r in summaries if r['head']=='termination' and r['source']=='requested')+'. These are small compared with its almost +0.20 common contribution; the optional Validation-context aggregate above should not be confused with these three cases.',
            '', 'The first eight original Validation contexts are an optional deterministic context-only probe (full role history preserved). No next-user labels were used for scoring, selection, weight tuning or evaluation. This is not a representative Validation performance estimate.',
            '', '## Verification','',
            '- All three Action Modes and three requested contexts repeat exactly; policy output equals direct scoring/selection.',
            '- Raw predictions match the pre-change frozen golden outputs exactly, all five Heads and all 16 Actions.',
            '- IDs remain 0..15; legacy reaction table is retained for --policy none. Model, Predictor source, assets and all existing comparison files have unchanged SHA256.',
            '- Pure unit tests are under tests/reward_policy; CLI subprocess integration tests are in that same directory.',
            '', '## Limits and next interface','',
            '- Hand-written weights and transforms are hypotheses. Question rewards next-user questions; Expansion is tanh(log word-count change), not word count. Valence/Engagement ignore neutral/managing probability except through the distribution constraints.',
            '- Centroid replacement loses within-cluster response variation, as shown by the earlier Validation experiment. Reward can amplify Predictor errors, proxy biases and mismatched numeric scales.',
            '- In the lonely context the selected C8 is described by the existing display metadata as restaurant search/food constraints. This highlights that the five-head reward has no explicit semantic relevance or task-domain compatibility term; a high score is not a response recommendation validated for that context.',
            '- No human preference, actual response quality, counterfactual benefit or optimal Action is validated. The policy is deterministic argmax, not a learned neural network or RL policy.',
            '- Termination-intent detection and forced stop handling are not implemented. A future mandatory control layer must honor explicit user exit requests before selection/generation. This single-turn tool does not generate responses or continue dialogues autonomously.',
            '- Future generation adapter input: original context, selected_action_id, action_mode and display-only metadata; retain selected_reaction_prediction, selected_reward_components and ranked_actions for audit. The selected centroid is not response text. Generated responses will need separate verification and stop controls. No LLM adapter is implemented here.',
            '', '## Files and reproduction','',
            '- action_scores.csv: all 16 predictions, transformed scores, contributions, rewards and ranks per context.',
            '- head_sensitivity.csv: head score/contribution range, mean and SD per context.',
            '- head_ablations.csv: leave-one-head-out Top-1 changes.',
            '- selections.csv and policy_outputs.json: Top-1/Top-5, near ties and complete policy schema.',
            '- validation.json: all compatibility, provenance and reproducibility checks.',
            '', 'Run: `.\\venv\\Scripts\\python.exe -m experiments.reward_policy_v0.run`. Existing nonempty output directories are never overwritten.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(selections[:3],ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
