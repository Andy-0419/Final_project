"""Prepare paired generation prompts and audit frozen Predictor/history behavior.

Default is offline preparation. --execute performs the six real API requests
when OPENAI_API_KEY is set. Human evaluation fields are never auto-filled.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from end_to_end.config import ROOT,resolve
from end_to_end.pipeline import ReactionPipeline,sha256,saved_vectors
from predictor.embedding_extractor import context_text
from predictor.data import sample_key
from conversation.history import build_predictor_context,predictor_turns
from conversation.session import ConversationSession
from generator.config import GenerationConfig
from generator.cluster_prompt_builder import build_prompt,load_representatives,DEFAULT_REPRESENTATIVES
from generator.openai_generator import OpenAIGenerator,GenerationError
from policy import select_action
from reward import score_actions

CONTEXTS=['I feel lonely.','I got promoted at work today!','Can you help me book a hotel?']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output-dir',default='experiments/llm_generation_v0/results')
    args=parser.parse_args()
    out=resolve(args.output_dir)
    if out.exists() and any(out.iterdir()): raise FileExistsError('Use a new output directory; existing results are preserved')
    pipeline=ReactionPipeline(action_mode='raw')
    config=GenerationConfig()
    generator=OpenAIGenerator(config)
    reps=load_representatives(resolve(DEFAULT_REPRESENTATIVES))
    protected=[pipeline.checkpoint_path,pipeline.vector_path,pipeline.metadata_path,
               resolve(DEFAULT_REPRESENTATIVES),resolve(pipeline.training_config['dataset']),
               resolve(pipeline.training_config['context_npz']),resolve(pipeline.training_config['action_npz'])]
    for directory in ('predictor','reward','policy'):
        protected+=list((ROOT/directory).glob('*.py'))
    protected+=list((ROOT/'end_to_end/assets').glob('*'))
    protected+=list((ROOT/'end_to_end/comparisons').rglob('*'))
    protected+=list((ROOT/'experiments/reward_policy_v0/results').glob('*'))
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in protected if p.is_file()}
    golden=json.loads(resolve('end_to_end/comparisons/action_vector_modes/raw_before_change.json').read_text(encoding='utf-8'))
    prepared=[]; evaluations=[]; golden_checks=[]
    for i,text in enumerate(CONTEXTS):
        history=[dict(role='user',content=text)]
        turns=predictor_turns(history)
        assert build_predictor_context(history)==context_text({'context':turns})
        old=pipeline.infer(text)
        structured=pipeline.infer(turns)
        assert old==structured
        for current,previous in zip(old,golden['outputs'][i]['rows']):
            for key in ('expansion','question_probability','termination_probability','engagement_probabilities','valence_probabilities'):
                assert np.array_equal(current[key],previous[key])
        decision=pipeline.infer_policy(turns)
        assert decision==select_action(score_actions(old))
        assert decision==pipeline.infer_policy(turns)
        golden_checks.append(dict(context=text,original_single_turn_matches_golden=True,
                                  structured_equals_single_user=True,reward_policy_unchanged=True,exact_repeat=True))
        for condition,cluster in [('no_action',None),('selected_action',decision['selected_action_id'])]:
            prompt=build_prompt(history,cluster,pipeline.metadata,reps)
            case=dict(context_id=i,context=text,language='en',condition=condition,
                      history=history,predictor_context=build_predictor_context(history),
                      generation_config=config.public_dict(),**prompt)
            response=''; status='not_executed'; error=None
            if args.execute:
                try:
                    response=generator.generate_response(prompt['messages'])
                    status='generated'
                except GenerationError as exc:
                    status='generation_failed'; error=str(exc)
            elif not os.environ.get('OPENAI_API_KEY'):
                status='not_executed_missing_api_key'
            case.update(status=status,generated_response=response,error=error)
            prepared.append(case)
            evaluations.append(dict(context_id=i,context=text,language='en',condition=condition,
                                    selected_action_id=cluster,prompt_mode=prompt['prompt_mode'],
                                    model=config.model,temperature=config.temperature,max_output_tokens=config.max_output_tokens,
                                    status=status,generated_response=response,
                                    response_length_characters=len(response) if response else None,
                                    response_length_whitespace_words=len(response.split()) if response else None,
                                    context_relevance=None,naturalness=None,action_adherence=None,topic_leakage=None,
                                    evaluator_notes='',error=error))
        a,b=prepared[-2:]
        assert a['history']==b['history'] and a['generation_config']==b['generation_config']
        assert a['messages'][1:]==b['messages'][1:]
    # Frozen input parity on actual, multi-message Train records from each dataset.
    samples=[]; seen=set(); lengths={}
    train_path=resolve(pipeline.training_config['dataset'])
    with train_path.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row.get('split')!='train': continue
            lengths.setdefault(row['dataset'],set()).add(len(row['context']))
            if row['dataset'] not in seen and len(row['context'])>1:
                samples.append(row); seen.add(row['dataset'])
    if any(max(v)>6 for v in lengths.values()): raise ValueError('Observed training context exceeds audited six-message rule')
    references=saved_vectors(pipeline.training_config['context_npz'],[sample_key(r) for r in samples])
    parity=[]
    for i,row in enumerate(samples):
        history=[dict(role='assistant' if t['role']=='agent' else 'user',content=t['text']) for t in row['context']]
        turns=predictor_turns(history)
        serialized=build_predictor_context(history)
        assert turns==row['context'] and serialized==context_text(row)
        encoded=pipeline.encode_turns(turns)
        error=float(np.max(abs(encoded[0]-references[i])))
        assert error<1e-6
        assert encoded.shape==(1,384) and encoded.dtype==np.float32 and np.isfinite(encoded).all()
        assert np.allclose(np.linalg.norm(encoded,axis=1),1,atol=1e-6)
        parity.append(dict(dataset=row['dataset'],key=sample_key(row),serialized=serialized,
                           context_window_size=len(turns),history_length=len(history),cached_embedding_max_abs_error=error))
    history=[dict(role='user' if i%2==0 else 'assistant',content=f'message {i}') for i in range(9)]
    window=predictor_turns(history)
    assert len(window)==6 and window[0]['text']=='message 3' and len(history)==9
    assert pipeline.tokenizer.truncation_side=='right'
    longtext=' '.join(['word']*400)
    tokenized=pipeline.tokenizer('user: '+longtext,truncation=True,max_length=256)
    assert len(tokenized['input_ids'])==256
    # Verify each chosen representative exists in the corresponding original Train cluster.
    labels_path=resolve('clustering/outputs/real/run_20261110_144104_451543/labels/raw_kmeans_k16_train.npz')
    with np.load(labels_path,allow_pickle=False) as d:
        assignments=dict(zip(d['keys'].astype(str),d['labels']))
    needed={(cluster,text) for cluster,values in reps.items() for text in values}
    provenance={}
    with train_path.open(encoding='utf-8') as f:
        for line in f:
            row=json.loads(line)
            if row.get('split')!='train': continue
            key=sample_key(row); cluster=assignments.get(key)
            pair=(int(cluster),row['agent_response']) if cluster is not None else None
            if pair in needed and pair not in provenance:
                provenance[pair]=dict(cluster_id=pair[0],agent_response=pair[1],sample_key=key,split='train')
    if set(provenance)!=needed: raise ValueError('Representative Train/cluster provenance could not be verified')
    unchanged={p:sha256(resolve(p))==digest for p,digest in hashes.items()}
    assert all(unchanged.values())
    out.mkdir(parents=True,exist_ok=True)
    (out/'comparison.json').write_text(json.dumps(prepared,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'human_evaluation.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(evaluations[0])); w.writeheader(); w.writerows(evaluations)
    (out/'representative_provenance.json').write_text(json.dumps(list(provenance.values()),ensure_ascii=False,indent=2),encoding='utf-8')
    audit=dict(predictor_window_utterances=6,encoder_max_tokens=256,truncation_side='right',
               class_roles={'user':'user','assistant':'agent'},serialization='\\n.join(role + ": " + text)',
               source_format_uses_role_text_not_special_role_tokens=True,
               short_history_padding=False,text_cleaning='No new encoder-stage normalization; source parser cleaning is retained in stored training samples',
               original_single_turn_checks=golden_checks,actual_train_context_parity=parity,
               training_context_lengths={k:sorted(v) for k,v in lengths.items()},
               full_history_kept_window_trimmed=True,llm_history_independent=True,
               checkpoint_epoch=pipeline.epoch,predictor_config=pipeline.training_config['model'],
               representative_count=len(provenance),representatives_verified_train_cluster=True,
               api_key_present=bool(os.environ.get('OPENAI_API_KEY')),real_generation_executed=any(r['status']=='generated' for r in prepared),
               protected_sha256=hashes,protected_files_unchanged=unchanged)
    (out/'validation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    # A clearly marked offline log example, never a fabricated successful generation.
    session=ConversationSession(out/'log_examples')
    session.add_user(CONTEXTS[0])
    session.emit('policy_decision',predictor_context=prepared[0]['predictor_context'],context_window_size=1,
                 context_format=audit['serialization'],history_length=1,
                 selected_action_id=prepared[1]['selected_action_id'],source='offline_prompt_preparation')
    session.emit('generation_request',messages=prepared[1]['messages'],prompt_mode='hybrid',
                 selected_action_id=prepared[1]['selected_action_id'],representative_responses=prepared[1]['representative_responses'],
                 generation_config=config.public_dict(),executed=False)
    session.close('offline_preparation_only_no_assistant_generated')
    status='실제 생성 완료' if audit['real_generation_executed'] else '실제 API 생성 미실행; 생성 응답과 사람 평가를 채우지 않았습니다.'
    report=f'''# LLM Generation v0 및 Predictor History Window 검증

{status}

## 입력 규칙 확인

- dataset/reaction/integrate_dataset.py의 max_context_turns 기본값은 6이며 ESConv/Failed ESConv/EmpatheticDialogues 파서에 전달됩니다. EmoWOZ 파서도 직전 최대 6개 발화를 사용합니다. 6은 발화 수이며 User–Assistant 쌍 수가 아닙니다.
- 실제 Train 전체의 Context 길이도 최대 6입니다. 첫 턴은 있는 발화만 사용하고 padding하지 않습니다. 현재 User까지 포함하며 아직 생성하지 않은 Assistant나 Next User를 포함하지 않습니다.
- 세션 assistant는 학습 역할 agent로 매핑합니다. 순서는 그대로 유지하고 `user: text` / `agent: text`를 newline으로 연결합니다. 역할은 일반 텍스트 토큰이며 Encoder의 별도 chat role token이 아닙니다.
- 원본 predictor.embedding_extractor.context_text와 직렬화 결과가 일치합니다. 구조화된 Window를 infer/infer_policy에 전달하므로 전체 문자열을 다시 하나의 user 발화로 감싸지 않습니다.
- Context Encoder는 기존 MiniLM, attention-mask mean pooling, 384D float32, L2 정규화를 유지합니다. tokenizer truncation=True/max_length=256/right를 그대로 사용합니다. 따라서 6개 발화 선택 후 긴 문자열의 오른쪽이 잘릴 수 있으며 최신 발화 보존을 위한 left truncation으로 임의 변경하지 않았습니다. predictor_context는 토큰화 전 실제 입력 문자열입니다.
- 원래 Context NPZ에는 추출 당시 max_length/revision sidecar가 없습니다. 256은 원본 추출기의 기본값과 기존 검증된 파이프라인 설정이며, 실제 캐시 수치 일치로 검증했습니다. 전체 corpus의 추출 설정을 암호학적으로 복원했다고 주장하지 않습니다.
- ESConv는 원본 파서에서 공백을 정리하고, ED는 _comma_ 복원과 strip을 적용하며, EmoWOZ는 원문을 보존합니다. 공통 Encoder는 추가 문장 정리를 하지 않습니다. 새 History에도 임의의 보편적 클리닝을 추가하지 않았습니다.

## 검증 결과

- 세 요청 Context의 기존 단일 입력 vs 구조화된 단일 Window vs 기존 저장 golden 예측이 정확히 일치합니다. 기존 Reward/Policy 결과도 일치하고 반복 추론이 결정적입니다.
- 4개 데이터셋의 실제 다중 발화 Train Context 직렬화 및 캐시 임베딩과 비교했습니다. 최대 절대 임베딩 오차: {max(r['cached_embedding_max_abs_error'] for r in parity):.9g}.
- 9개 발화 History에서 최근 6개만 Predictor에 전달하고 전체 9개를 유지하는 것을 확인했습니다.
- 실제 Train 대표 발화 {len(provenance)}개의 key와 기존 K16 Train 할당을 검증했습니다. 임의의 대표 발화를 생성하지 않았습니다.
- Predictor 소스, 체크포인트, Action Bank, Reward/Policy 및 기존 실험 결과의 SHA256은 동일합니다.
- 신규 History/Prompt/Session/CLI/실제 Frozen Encoder 통합 테스트와 기존 Reward/CLI 회귀 테스트의 실행 결과는 tests/llm_generation/test_results.json에 별도 저장합니다. 생성 성공 테스트는 명시적 Mock이며 실제 API 결과로 집계하지 않습니다.

## Action-conditioned / No-action 비교

영어 3 Context × 2조건 = 6개 Prompt를 comparison.json에 저장했습니다. 각 쌍의 모델, temperature, 토큰 한도, History는 같으며 선택 Cluster 설명/실제 대표 발화의 추가 여부만 다릅니다. Reaction Prediction 및 Reward 수치는 LLM에 전달하지 않습니다.

API Key가 없는 상태에서는 실제 생성·자연스러움·문맥 적합성·Action 반영·Topic Leakage를 평가할 수 없습니다. human_evaluation.csv의 응답/평가란은 비워 두었습니다. 응답 길이는 실제 생성 성공 시에만 계산합니다. Action Adherence는 사람이 해석한 설명과 예시를 기준으로 한 평가이며 Latent Action을 완전히 측정하지 않습니다. LLM-as-Judge는 사용하지 않습니다.

## 실행

`python -m experiments.llm_generation_v0.run`은 offline 준비입니다. 환경변수 OPENAI_API_KEY 설정 후 `python -m experiments.llm_generation_v0.run --execute --output-dir experiments/llm_generation_v0/live_results`로 실제 비교를 실행할 수 있습니다. 기존 결과는 덮어쓰지 않습니다.

`python end_to_end/cli.py --interactive`는 실제 멀티턴 생성, `--text "I feel lonely." --generate`는 한 턴 생성입니다. 기존 `--text`만 사용하는 추론은 API를 호출하지 않습니다.

## Session 로그와 실패 처리

전체 History는 user/assistant content만 보관하고 정책/프롬프트는 별도 Turn/Event에 저장합니다. 매 턴 predictor_context/context_window_size/context_format/history_length를 저장합니다. LLM History는 전체가 기본이며 --llm-history-messages로 별도 제한합니다. 현재 User는 History에 한 번만 포함됩니다.

API 오류 시 User를 보존하고 Assistant를 추가하지 않습니다. /retry는 같은 Turn을 재시도합니다. /exit와 /quit는 발화로 저장하지 않고 종료합니다. 명백한 종료 자연어는 보수적인 전체문장 일치로 처리하고 실제 User 발화는 보존합니다. 로컬 logs/conversations/는 Git ignore 대상입니다. API Key/headers는 저장하지 않으며 provider 오류 원문도 기록하지 않습니다.

log_examples/는 offline 준비 이벤트 예시입니다. Assistant 성공 응답을 가장하지 않습니다. 실제 성공/오류/재시도 동작은 주입 가능한 Mock을 사용한 tests/llm_generation 테스트로 검증합니다.

## 시연 전 확인 및 한계

- OPENAI_API_KEY, gpt-4.1 접근 권한, 네트워크 연결을 확인해야 합니다. 기존 SDK의 Chat Completions 방식을 유지하며 timeout, max_completion_tokens를 설정하고 SDK 자동 재시도는 끕니다. 필요하면 --omit-temperature를 사용하며 모델을 임의 대체하지 않습니다.
- [공식 Chat Completions 문서](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create)를 확인했습니다.
- 한국어 입력은 영어 중심 Predictor와 분포가 다릅니다. 이번 준비 비교는 영어 3개이며 한국어 응답 품질은 실제 생성 후 별도로 확인해야 합니다.
- Reward의 문맥 적합성 한계와 Centroid 정보 손실은 유지됩니다. Prompt는 Topic 복사를 금하고 Context를 우선하지만 이를 자동 품질 보장으로 해석할 수 없습니다.
- 종료 제어는 보수적인 문장 일치이며 포괄적 의도 감지기가 아닙니다. LLM History는 기본 전체이므로 장시간 대화에서 API Context 한도 초과 가능성이 있습니다. 자동 요약·자동 문맥 삭제는 하지 않으며 설정/오류로 명시적으로 처리합니다.
'''
    (out/'report.md').write_text(report,encoding='utf-8')
    print(json.dumps(dict(output=str(out),real_generation_executed=audit['real_generation_executed'],checks='passed'),ensure_ascii=True))


if __name__=='__main__': main()
