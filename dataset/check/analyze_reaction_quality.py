"""Integrated reaction dataset audit. Stdlib only; never edits the source JSONL.

Run: python -m dataset.check.analyze_reaction_quality
Optional: --input PATH --output-dir PATH --raw-empathetic-dir PATH --raw-emowoz-splits PATH
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

# ---- LOCAL PATH CONFIGURATION: edit these on your machine ----
INPUT_JSONL = Path('dataset/data/integration/reaction_dataset.jsonl')
OUTPUT_DIR = Path('dataset/data/analysis/reaction_quality')
RAW_EMPATHETIC_DIR = Path('dataset/data/raw/empathetic_dialogues/empatheticdialogues')
RAW_EMOWOZ_SPLITS = Path('dataset/data/raw/emowoz/data-split.json')
# Raw files are OPTIONAL. The integrated JSONL is sufficient for most checks.
# -------------------------------------------------------------
TARGETS = ('expansion','question','termination','valence','engagement')
SPLITS = {'train','val','dev','test','excluded'}
MAX_EXAMPLES = 80


def norm(s):
    return ' '.join(s.casefold().split()) if isinstance(s, str) else ''


def quantiles(values):
    if not values:
        return {'n':0}
    values = sorted(values)
    def q(p):
        x = (len(values)-1)*p
        lo = int(x); hi = min(lo+1,len(values)-1)
        return round(values[lo]*(1-(x-lo))+values[hi]*(x-lo),5)
    return {'n':len(values),'mean':round(statistics.fmean(values),5),'min':round(values[0],5),
            'p05':q(.05),'p25':q(.25),'median':q(.5),'p75':q(.75),'p95':q(.95),'max':round(values[-1],5)}


def write_csv(path, headers, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=INPUT_JSONL)
    p.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    p.add_argument('--raw-empathetic-dir',type=Path,default=RAW_EMPATHETIC_DIR)
    p.add_argument('--raw-emowoz-splits',type=Path,default=RAW_EMOWOZ_SPLITS)
    p.add_argument('--confidence-threshold',type=float,default=.6)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if not args.input.is_file():p.error(f'Input not found: {args.input}')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    rng=random.Random(args.seed)
    totals=Counter(); splits=Counter(); masks=Counter(); classes=Counter(); sources=Counter()
    numerical=defaultdict(list); confs=defaultdict(list); conf_by_class=defaultdict(list)
    conf_bins=Counter(); low=Counter(); invalid_conf=Counter(); label_joint=Counter()
    context_len=defaultdict(list); current_words=defaultdict(list); next_words=defaultdict(list)
    issues=Counter(); examples=defaultdict(list); keys=set(); conv_splits={}; exact_triples={}; normalized_triples={}
    # Reservoir samples for manual pseudo-label inspection, per dataset/target/class.
    samples=defaultdict(list); sample_seen=Counter()
    emotion_counts=Counter(); dataset_next_hashes=defaultdict(set)
    split_map={}
    if args.raw_emowoz_splits:
        raw=json.loads(args.raw_emowoz_splits.read_text(encoding='utf-8'))
        for sp,by_source in raw.items():
            for source,ids in by_source.items():
                for cid in ids:split_map[(str(source),str(cid))]=sp
    def issue(code,line,key,detail):
        issues[code]+=1
        if len(examples[code])<MAX_EXAMPLES:examples[code].append({'line':line,'key':key,'detail':detail})
    with args.input.open(encoding='utf-8') as f:
        for line_no,line in enumerate(f,1):
            if not line.strip():continue
            try:r=json.loads(line)
            except (json.JSONDecodeError,UnicodeError) as e:
                issue('invalid_json',line_no,'',str(e));continue
            if not isinstance(r,dict):issue('not_object',line_no,'','');continue
            d=str(r.get('dataset','MISSING'));src=str(r.get('source_dataset') or d)
            cid=str(r.get('conv_id'));tid=str(r.get('turn_id'));sp=r.get('split')
            key=(d,src,cid,tid); key_text='/'.join(key)
            totals[d]+=1;splits[(d,str(sp))]+=1
            if key in keys:issue('duplicate_interaction_key',line_no,key_text,'')
            keys.add(key)
            conv=(d,src,cid)
            if conv in conv_splits and conv_splits[conv]!=sp:issue('conversation_cross_split',line_no,key_text,f'{conv_splits[conv]} vs {sp}')
            conv_splits[conv]=sp
            if sp not in SPLITS:issue('invalid_split',line_no,key_text,repr(sp))
            if d=='emowoz' and split_map:
                expected=split_map.get((src,cid))
                if expected is None:issue('emowoz_missing_original_split',line_no,key_text,'')
                elif expected!=sp:issue('emowoz_original_split_mismatch',line_no,key_text,f'{sp} != {expected}')
            cur=r.get('current_user');agent=r.get('agent_response');nxt=r.get('next_user');ctx=r.get('context')
            if not isinstance(cur,str) or not cur.strip():issue('bad_current_user',line_no,key_text,'');continue
            if not isinstance(agent,str) or not agent.strip():issue('bad_agent_response',line_no,key_text,'');continue
            if nxt is not None and (not isinstance(nxt,str) or not nxt.strip()):issue('bad_next_user',line_no,key_text,'');continue
            current_words[d].append(len(cur.split()))
            if nxt is not None:next_words[d].append(len(nxt.split()))
            if not isinstance(ctx,list) or not ctx:issue('bad_context',line_no,key_text,'')
            else:
                context_len[d].append(len(ctx))
                if ctx[-1]!={'role':'user','text':cur}:issue('context_tail_mismatch',line_no,key_text,'')
                if any(not isinstance(t,dict) or t.get('role') not in ('user','agent') or not isinstance(t.get('text'),str) for t in ctx):issue('context_invalid_turn',line_no,key_text,'')
                elif any(ctx[i]['role']==ctx[i-1]['role'] for i in range(1,len(ctx))):issue('context_same_role_adjacent',line_no,key_text,'diagnostic, not necessarily an error')
            if d=='empathetic_dialogues' and nxt is None:issue('empathetic_unexpected_terminal',line_no,key_text,'')
            if isinstance(r.get('metadata'),dict):
                emo=r['metadata'].get('emotion') or r['metadata'].get('emotion_context') or r['metadata'].get('context')
                if d=='empathetic_dialogues' and isinstance(emo,str):emotion_counts[emo]+=1
            # Exact and normalized duplicate triple across splits and datasets (possible templating; not automatic leakage proof).
            triple=(norm(cur),norm(agent),norm(nxt))
            hashed=hashlib.sha256(json.dumps(triple,ensure_ascii=False).encode()).hexdigest()
            if hashed in normalized_triples:
                prev=normalized_triples[hashed]
                if prev[0]!=d:issue('cross_dataset_same_triple',line_no,key_text,f'first={prev}')
                if prev[1]!=sp:issue('cross_split_same_triple',line_no,key_text,f'first={prev}')
            else:normalized_triples[hashed]=(d,sp,key_text)
            if nxt is not None:
                next_hash=hashlib.sha256(norm(nxt).encode()).hexdigest()
                dataset_next_hashes[(d,str(sp))].add(next_hash)
            ts=r.get('targets')
            if not isinstance(ts,list):issue('targets_not_list',line_no,key_text,'');continue
            if [t.get('name') if isinstance(t,dict) else None for t in ts]!=list(TARGETS):
                issue('target_order_mismatch',line_no,key_text,'');continue
            t={v['name']:v for v in ts};terminal=nxt is None
            for name in TARGETS:
                feat=t[name];mask=feat.get('mask');value=feat.get('value');source=feat.get('source');cf=feat.get('confidence')
                if type(mask) is not bool:issue('invalid_mask',line_no,key_text,name);continue
                masks[(d,name,mask)]+=1;sources[(d,name,str(source))]+=1
                if mask:
                    if value is None:issue('masked_value_missing',line_no,key_text,name);continue
                    if name in ('valence','engagement','question','termination'):
                        valid=type(value) is int and value in ((0,1,2) if name in ('valence','engagement') else (0,1))
                        if not valid:issue('invalid_class_value',line_no,key_text,f'{name}={value}');continue
                        classes[(d,name,value)]+=1
                    elif name=='expansion':
                        if type(value) not in (int,float) or not math.isfinite(value):issue('invalid_expansion',line_no,key_text,repr(value));continue
                        numerical[(d,name)].append(float(value))
                    if cf is not None:
                        if not isinstance(cf,(int,float)) or not math.isfinite(cf) or not 0<=cf<=1:
                            issue('invalid_confidence',line_no,key_text,f'{name}={cf}');invalid_conf[(d,name)]+=1
                        else:
                            confs[(d,name,str(source))].append(float(cf))
                            if name in ('valence','engagement'):
                                conf_by_class[(d,name,value)].append(float(cf))
                                bucket=min(9,int(cf*10));conf_bins[(d,name,str(source),f'{bucket/10:.1f}-{(bucket+1)/10:.1f}')]+=1
                                if cf<args.confidence_threshold:low[(d,name,str(source))]+=1
                    if name in ('valence','engagement'):
                        sk=(d,name,value);sample_seen[sk]+=1
                        item={'line':line_no,'dataset':d,'split':sp,'conv_id':cid,'turn_id':tid,'target':name,'class':value,'source':source,'confidence':cf,'current_user':cur,'agent_response':agent,'next_user':nxt}
                        reservoir=samples[sk];n=sample_seen[sk]
                        if len(reservoir)<15:reservoir.append(item)
                        else:
                            j=rng.randrange(n)
                            if j<15:reservoir[j]=item
                elif value is not None:issue('masked_out_value_present',line_no,key_text,name)
            if t['termination'].get('mask') is not True or t['termination'].get('value')!=int(terminal):issue('termination_inconsistent',line_no,key_text,'')
            if t['question'].get('mask')!=(not terminal) or t['question'].get('value')!=(None if terminal else int('?' in nxt)):issue('question_inconsistent',line_no,key_text,'')
            expected=None if terminal else math.log1p(len(nxt.split()))-math.log1p(len(cur.split()))
            observed=t['expansion'].get('value')
            if t['expansion'].get('mask')!=(not terminal) or (terminal and observed is not None) or (not terminal and (type(observed) not in (int,float) or not math.isclose(observed,expected,abs_tol=1e-7))):issue('expansion_inconsistent',line_no,key_text,'')
            if terminal and any(t[n].get('mask') is not False or t[n].get('value') is not None for n in ('valence','engagement')):issue('terminal_inferred_target_present',line_no,key_text,'')
            if d=='emowoz' and t['valence'].get('source')!='human_annotation':issue('emowoz_valence_not_human',line_no,key_text,'')
            if t['valence'].get('mask') and t['engagement'].get('mask'):
                v=t['valence']['value'];e=t['engagement']['value']
                if type(v) is int and type(e) is int:label_joint[(d,v,e)]+=1
    # Optional raw EmpatheticDialogues count/split inspection (no dependence on original for core audit).
    raw_empathetic={}
    if args.raw_empathetic_dir:
        for file,split in [('train.csv','train'),('valid.csv','val'),('test.csv','test')]:
            path=args.raw_empathetic_dir/file
            if not path.is_file():raw_empathetic[split]={'error':'file not found'};continue
            conversations=set();rows=0;extra=0;indices=Counter()
            with path.open(encoding='utf-8',newline='') as f:
                for r in csv.DictReader(f,restkey='_extra'):
                    rows+=1;conversations.add(r.get('conv_id'));extra+=int(bool(r.get('_extra')))
                    if r.get('utterance_idx'):indices[r['utterance_idx']]+=1
            raw_empathetic[split]={'rows':rows,'conversations':len(conversations),'extra_field_rows':extra,'utterance_idx_1_rows':indices['1']}
    datasets=sorted(totals)
    distribution=[];confidence_rows=[];numeric_rows=[];class_rows=[];joint_rows=[]
    for d in datasets:
        for name in TARGETS:
            valid=masks[(d,name,True)];n=totals[d]
            distribution.append([d,name,n,valid,n-valid,round(valid/n,5) if n else None])
            if name in ('valence','engagement','question','termination'):
                for k in range(3 if name in ('valence','engagement') else 2):
                    count=classes[(d,name,k)];class_rows.append([d,name,k,count,round(count/valid,5) if valid else None])
            if name=='expansion':numeric_rows.append([d,name,*quantiles(numerical[(d,name)]).values()])
            for (dd,nn,source),values in confs.items():
                if dd==d and nn==name:
                    q=quantiles(values)
                    confidence_rows.append([d,name,source,q['n'],q['mean'],q['p05'],q['median'],q['p95'],low[(d,name,source)],round(low[(d,name,source)]/len(values),5)])
        for v in range(3):
            for e in range(3):joint_rows.append([d,v,e,label_joint[(d,v,e)]])
    write_csv(args.output_dir/'dataset_splits.csv',['dataset','split','count'],[[*k,v] for k,v in sorted(splits.items())])
    write_csv(args.output_dir/'target_coverage.csv',['dataset','target','total','available','unavailable','coverage'],distribution)
    write_csv(args.output_dir/'class_distribution.csv',['dataset','target','class','count','ratio_of_available'],class_rows)
    write_csv(args.output_dir/'confidence_summary.csv',['dataset','target','source','n','mean','p05','median','p95','below_threshold','below_threshold_ratio'],confidence_rows)
    write_csv(args.output_dir/'confidence_histogram.csv',['dataset','target','source','bin','count'],[[*k,v] for k,v in sorted(conf_bins.items())])
    write_csv(args.output_dir/'valence_engagement_joint.csv',['dataset','valence','engagement','count'],joint_rows)
    write_csv(args.output_dir/'label_sources.csv',['dataset','target','source','count'],[[*k,v] for k,v in sorted(sources.items())])
    write_csv(args.output_dir/'issue_counts.csv',['issue','count'],sorted(issues.items(),key=lambda x:-x[1]))
    write_csv(args.output_dir/'numeric_distribution.csv',['dataset','target','n','mean','min','p05','p25','median','p75','p95','max'],numeric_rows)
    with (args.output_dir/'sample_inspection.jsonl').open('w',encoding='utf-8') as f:
        for k,rows in sorted(samples.items()):
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (args.output_dir/'issue_examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'input':str(args.input),'total':sum(totals.values()),'datasets':dict(totals),
            'splits':{f'{d}/{s}':n for (d,s),n in sorted(splits.items())},
            'issues':dict(issues),'issue_examples_limit_per_type':MAX_EXAMPLES,
            'unique_interaction_keys':len(keys),'unique_conversations':len(conv_splits),
            'context_lengths':{d:quantiles(context_len[d]) for d in datasets},
            'current_user_word_counts':{d:quantiles(current_words[d]) for d in datasets},
            'next_user_word_counts':{d:quantiles(next_words[d]) for d in datasets},
            'expansion':{d:quantiles(numerical[(d,'expansion')]) for d in datasets},
            'emotion_metadata_counts':dict(emotion_counts),'raw_empathetic':raw_empathetic,
            'confidence_threshold':args.confidence_threshold,
            'warnings':['Softmax max probability is NOT calibrated accuracy.',
                        'Human and pseudo labels must not be treated as equally reliable.',
                        'Termination=1 can reflect source truncation, not user intention.',
                        'Cross-split identical triples are suspicious, not proof of leakage.',
                        'Class distributions and confidence alone cannot measure pseudo-label accuracy.']}
    (args.output_dir/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# Reaction dataset quality audit','',f"Total records: **{report['total']:,}**",'',
           '## Dataset counts','']+[f'- {d}: {n:,}' for d,n in totals.items()]
    lines+=['','## Issue counts','']+[f'- {k}: {v:,}' for k,v in sorted(issues.items(),key=lambda x:-x[1])]
    lines+=['','## Important interpretation notes','']+['- '+w for w in report['warnings']]
    lines+=['','## Outputs','', 'See CSV files for per-dataset/split distributions, confidence and joint-label breakdowns.',
            'Inspect sample_inspection.jsonl manually for low-quality pseudo-labels.']
    (args.output_dir/'README_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'total':report['total'],'datasets':report['datasets'],'issues':report['issues'],'output_dir':str(args.output_dir)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
