"""Run from repo root: python -m end_to_end.cli --text 'I feel lonely.'"""
import argparse
import logging
from pathlib import Path
import sys
import unicodedata

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from end_to_end.config import DEFAULT_CHECKPOINT, DEFAULT_METADATA, DEFAULT_VECTORS
from end_to_end.pipeline import ReactionPipeline


def width(text):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in ('W','F') else 1 for c in text)


def table(rows, show_cluster_details=False):
    print('Action mode: '+rows[0]['action_mode'])
    headers = ['Action ID','Vector norm','Description (display only)','Expansion','Question P1','Termination P1',
               'Engagement ID [P0,P1,P2]','Valence ID [P0,P1,P2]']
    values = []
    for row in rows:
        label = ' '.join(row['label_for_humans_only'].split())
        if width(label)>32:
            while width(label)>29:
                label = label[:-1]
            label += '...'
        eng = ','.join(f'{p:.3f}' for p in row['engagement_probabilities'])
        val = ','.join(f'{p:.3f}' for p in row['valence_probabilities'])
        values.append([str(row['action_id']),f"{row['action_vector_norm']:.6f}",label,f"{row['expansion']:.4f}",
                       f"{row['question_probability']:.4f}",f"{row['termination_probability']:.4f}",
                       f"{row['engagement_class']} [{eng}]",f"{row['valence_class']} [{val}]"])
    if not show_cluster_details:
        headers.pop(2)
        for row in values:
            row.pop(2)
    sizes = [max(width(r[i]) for r in [headers,*values]) for i in range(len(headers))]
    def line(row):
        return ' | '.join(value+' '*(size-width(value)) for value,size in zip(row,sizes))
    print(line(headers))
    print('-+-'.join('-'*size for size in sizes))
    for row in values:
        print(line(row))
    print('Engagement: 0=disengaged, 1=managing, 2=engaged; Valence: 0=negative, 1=neutral, 2=positive.')
    print('Expansion = predicted log(1+next-user word count) - log(1+current-user word count).')
    print('Rows remain in Action ID order 0..15. No action selection or ranking.')


def policy_table(result, metadata, top_k, conversation=False, show_cluster_details=False):
    print('Action mode: '+result['action_mode'])
    print(f"Selected Action: C{result['selected_action_id']}")
    print(f"Reward: {result['selected_reward']:.8f}")
    print('Predicted Reaction:')
    for key,value in result['selected_reaction_prediction'].items():
        print(f'  {key}: {value}')
    print('Reward Contributions (score -> weighted contribution):')
    components = result['selected_reward_components']
    for head,value in components['contributions'].items():
        print(f"  {head}: {components['scores'][head]:+.6f} -> {value:+.6f}")
    print('Top Actions:')
    for row in result['ranked_actions'][:top_k]:
        description = metadata[row['action_id']].get('label_for_humans_only','') if show_cluster_details else ''
        print(f"  {row['rank']}. C{row['action_id']} reward={row['reward']:.8f} {description}")
    print('Heuristic predicted-next-user reward; causal benefit or optimality is not established.')
    print('Question = next-user question probability; Expansion = predicted log word-count change.')
    if not conversation:
        print('Single-turn baseline: termination-intent detection/control is not implemented.')


def cluster_reference_details(action_id, metadata, representatives):
    import json
    entry=metadata[action_id]
    interpretation={key:entry[key] for key in ('label_for_humans_only','interpretation_confidence','interpretation_pattern_type') if key in entry}
    print(f'Cluster C{action_id} Interpretation: '+json.dumps(interpretation,ensure_ascii=False))
    print('Representative Responses:')
    for i,text in enumerate(representatives.get(action_id,[]),1):
        print(f'  {i}. {text}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text',help='One-shot input; omit for independent single-turn interactive inputs')
    parser.add_argument('--action-mode',choices=('raw','normalized','medoid'),default='raw')
    parser.add_argument('--policy',choices=('none','reward'),default='reward')
    parser.add_argument('--top-k',type=int,default=5)
    parser.add_argument('--interactive',action='store_true',help='Multi-turn conversation with LLM generation')
    parser.add_argument('--generate',action='store_true',help='Generate one LLM response for --text')
    parser.add_argument('--show-prompt',action='store_true')
    parser.add_argument('--show-cluster-details',action='store_true',help='Display human Cluster Interpretation and real representative responses')
    parser.add_argument('--context-encoder',default=None,help='Original MiniLM local directory; relative paths are resolved from project root')
    parser.add_argument('--llm-model',default='gpt-4.1')
    parser.add_argument('--temperature',type=float,default=.5)
    parser.add_argument('--omit-temperature',action='store_true',help='Omit temperature for models that do not support it')
    parser.add_argument('--max-output-tokens',type=int,default=512)
    parser.add_argument('--timeout',type=float,default=60.)
    parser.add_argument('--llm-history-messages',type=int,default=None,help='LLM-only message limit; default keeps full history')
    parser.add_argument('--log-dir',default='logs/conversations')
    parser.add_argument('--checkpoint',default=DEFAULT_CHECKPOINT)
    parser.add_argument('--vectors',default=DEFAULT_VECTORS)
    parser.add_argument('--metadata',default=DEFAULT_METADATA)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=4)
    args = parser.parse_args()
    if not 1<=args.top_k<=16:
        parser.error('--top-k must be in 1..16')
    if args.interactive and args.text is not None:
        parser.error('--interactive and --text cannot be combined')
    if args.generate and args.text is None and not args.interactive:
        parser.error('--generate requires --text (or --interactive)')
    if (args.interactive or args.generate) and args.policy=='none':
        parser.error('Generation requires --policy reward; use the comparison experiment for the explicit no-action baseline')
    if args.show_prompt and not args.show_cluster_details:
        parser.error('--show-prompt contains cluster guidance; also specify --show-cluster-details')
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    try:
        pipeline = ReactionPipeline(args.checkpoint,args.vectors,args.metadata,args.device,args.threads,action_mode=args.action_mode,
                                    context_encoder=args.context_encoder)
        from end_to_end.config import resolve
        if all(resolve(pipeline.training_config[k]).is_file() for k in ('dataset','action_npz')):
            pipeline.log_reference_norms()
        else:
            logging.info('Optional Train norm diagnostic skipped; datasets and embedding NPZs are not required for inference.')
        def generation_display(result):
            policy_table(result['policy'],pipeline.metadata,args.top_k,conversation=True,
                         show_cluster_details=args.show_cluster_details)
            if args.show_cluster_details:
                action_id=result['policy']['selected_action_id']
                cluster_reference_details(action_id,pipeline.metadata,
                                          {action_id:result['prompt']['representative_responses']})
            print('Assistant:\n'+result['response'])
        if args.interactive or args.generate:
            from conversation.session import ConversationSession
            from conversation.history import should_end
            from generator.config import GenerationConfig
            from generator.openai_generator import OpenAIGenerator, GenerationError
            from generator.cluster_prompt_builder import load_representatives
            from end_to_end.conversation_runner import ConversationRunner
            from end_to_end.config import ROOT
            config=GenerationConfig(model=args.llm_model,temperature=None if args.omit_temperature else args.temperature,
                                    max_output_tokens=args.max_output_tokens,timeout=args.timeout,
                                    llm_history_messages=args.llm_history_messages)
            runner=ConversationRunner(pipeline,OpenAIGenerator(config),
                                      load_representatives(ROOT/'clustering/cluster_samples/full_train384_k16_center_boundary.csv'))
            session=ConversationSession(args.log_dir)
            print('Session ID: '+session.session_id)
            print('Session log: '+str(session.log_path))
            reason='single_turn_complete'
            try:
                if args.generate and not args.interactive:
                    result=runner.respond(session,args.text,args.show_prompt)
                    if result:
                        generation_display(result)
                else:
                    print('Multi-turn mode. /retry retries a failed turn; /quit or /exit ends the session.')
                    reason='user_exit'
                    while True:
                        try: text=input('You: ')
                        except EOFError:
                            reason='eof'; break
                        if not text.strip(): continue
                        if should_end(text):
                            session.add_user(text); break
                        if text.strip()=='/retry' and session.pending is None:
                            print('There is no failed turn to retry.'); continue
                        if session.pending is not None and text.strip()!='/retry':
                            print('A failed turn is pending. Use /retry or /exit; the user message is already saved.')
                            continue
                        try:
                            result=runner.respond(session,None if text.strip()=='/retry' else text,args.show_prompt)
                            if result:
                                generation_display(result)
                        except (GenerationError,ValueError,RuntimeError,OSError) as exc:
                            print(f'Turn failed: {exc}\nUser history retained. Use /retry or /exit.')
            except KeyboardInterrupt:
                reason='keyboard_interrupt'
            except Exception:
                reason='error'; raise
            finally:
                session.close(reason)
                print('Session saved: '+str(session.log_path))
            return
        def display(text):
            if args.policy == 'none':
                table(pipeline.infer(text),show_cluster_details=args.show_cluster_details)
                action_ids=range(16)
            else:
                result=pipeline.infer_policy(text)
                policy_table(result,pipeline.metadata,args.top_k,
                             show_cluster_details=args.show_cluster_details)
                action_ids=[result['selected_action_id']]
            if args.show_cluster_details:
                from generator.cluster_prompt_builder import load_representatives
                representatives=load_representatives()
                for action_id in action_ids:
                    cluster_reference_details(action_id,pipeline.metadata,representatives)
        if args.text is not None:
            display(args.text)
            return
        print('Independent single-turn input. /quit to exit. No dialogue history is invented.')
        while True:
            try:
                text = input('user> ')
            except EOFError:
                break
            if text.strip() in ('/quit','/exit'):
                break
            if not text.strip():
                continue
            display(text)
    except (FileNotFoundError,ValueError,RuntimeError,OSError) as exc:
        parser.exit(1,f'Inference setup failed: {exc}\n')


if __name__ == '__main__':
    main()
