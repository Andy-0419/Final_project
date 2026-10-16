"""Participant-disjoint CONVERSE engagement preprocessing (no translation).
Usage: python prepare_engagement.py --turns converse_engagement_turns.jsonl --triples converse_engagement_triples.jsonl --out-dir engagement_prepared
"""
import argparse, collections, json, pathlib, random

def load(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def dump(path, rows):
    with open(path,'w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')

def label(raw): return 0 if raw <= 2 else (1 if raw == 3 else 2)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--turns',type=pathlib.Path,required=True)
    p.add_argument('--triples',type=pathlib.Path,required=True)
    p.add_argument('--out-dir',type=pathlib.Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args();args.out_dir.mkdir(parents=True,exist_ok=True)
    turns=load(args.turns);triples=load(args.triples)
    for r in turns+triples:
        assert r['engagement_y']==label(int(r['engagement_raw'])),r
    subjects=sorted({str(r['subject_id']) for r in turns})
    assert len(subjects)==48, f'Expected 48 subjects, got {len(subjects)}'
    # Group split: 34 train, 7 val, 7 test. Search deterministic seeded permutations for class balance.
    rng=random.Random(args.seed)
    bysub=collections.defaultdict(lambda:[0,0,0])
    for r in turns: bysub[str(r['subject_id'])][r['engagement_y']]+=1
    totals=[sum(x[i] for x in bysub.values()) for i in range(3)]
    best=None
    for _ in range(12000):
        perm=subjects[:];rng.shuffle(perm)
        parts={'train':perm[:34],'val':perm[34:41],'test':perm[41:]}
        score=0
        for name,sub in parts.items():
            count=[sum(bysub[s][i] for s in sub) for i in range(3)]
            n=sum(count)
            # keep each split class distribution close to the full dataset
            score+=sum((count[i]/n-totals[i]/sum(totals))**2 for i in range(3))
            expected={'train':34/48,'val':7/48,'test':7/48}[name]
            score+=0.15*(n/len(turns)-expected)**2
        if best is None or score<best[0]: best=(score,parts)
    parts=best[1];subject_to_split={s:k for k,v in parts.items() for s in v}
    assert len(subject_to_split)==48
    def turn_out(r,i):
        return {'sample_id':f'converse_turn_{i:05d}', 'dataset':'CONVERSE', 'subject_id':str(r['subject_id']), 'conversation_id':r['conversation_id'], 'split':subject_to_split[str(r['subject_id'])], 'text_original':r['text'], 'text_en':None, 'engagement_raw':r['engagement_raw'], 'engagement_label':r['engagement_y'], 'annotation_confidence':int(r['confidence']) if str(r.get('confidence','')).isdigit() else None, 'condition':r['condition'], 'engagement_condition':r['engagement_condition'], 'start_sec':r['start_sec'], 'end_sec':r['end_sec'], 'source_file':r['source_file']}
    outturns=[turn_out(r,i) for i,r in enumerate(turns)]
    outtriples=[]
    for i,r in enumerate(triples):
        outtriples.append({'sample_id':f'converse_triple_{i:05d}', 'dataset':'CONVERSE','subject_id':str(r['subject_id']), 'conversation_id':r['conversation_id'], 'split':subject_to_split[str(r['subject_id'])], 'user_utterance_original':r['user_utterance'], 'agent_response_original':r['agent_response'], 'next_user_utterance_original':r['next_user_utterance'], 'user_utterance_en':None, 'agent_response_en':None, 'next_user_utterance_en':None, 'engagement_raw':r['engagement_raw'], 'engagement_y':r['engagement_y'], 'engagement_confidence':int(r['engagement_confidence']) if str(r.get('engagement_confidence','')).isdigit() else None,'target_start_sec':r['target_start_sec'],'target_end_sec':r['target_end_sec'],'source_file':r['source_file']})
    for split in ('train','val','test'):
        dump(args.out_dir/f'engagement_{split}.jsonl',[r for r in outturns if r['split']==split])
        dump(args.out_dir/f'converse_triples_{split}.jsonl',[r for r in outtriples if r['split']==split])
    dump(args.out_dir/'engagement_all.jsonl',outturns)
    dump(args.out_dir/'converse_triples_all.jsonl',outtriples)
    stats={}
    for split in ('train','val','test'):
        ts=[r for r in outturns if r['split']==split];xs=[r for r in outtriples if r['split']==split]
        stats[split]={'subjects':len(parts[split]),'turns':len(ts),'triples':len(xs),'label_counts':{str(i):sum(r['engagement_label']==i for r in ts) for i in range(3)},'subject_ids':sorted(parts[split])}
    (args.out_dir/'split_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:{x:v for x,v in row.items() if x!='subject_ids'} for k,row in stats.items()},indent=2))
if __name__=='__main__': main()
