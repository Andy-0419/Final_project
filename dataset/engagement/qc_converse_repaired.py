"""QC and selective LLM retranslation of CONVERSE repaired/ in place.

Install: pip install openai python-dotenv
Dry run: python dataset/engagement/qc_converse_repaired.py --dry-run
Repair:  python dataset/engagement/qc_converse_repaired.py --model gpt-4.1-mini
The six data files and translation_cache.jsonl are updated atomically in the SAME directory.
An immutable JSONL audit log records old/new translations; no subdirectories are made.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, os, random, re, time
from collections import Counter
from pathlib import Path

DEFAULT_DIR = Path('dataset/data/reaction/converse/en/repaired')
SPLITS = ('train','val','test')
FILES = [f'engagement_{s}.jsonl' for s in SPLITS] + [f'converse_triples_{s}.jsonl' for s in SPLITS]
PAIRS_TURN = [('text_original','text_en')]
PAIRS_TRIPLE = [('user_utterance_original','user_utterance_en'),('agent_response_original','agent_response_en'),('next_user_utterance_original','next_user_utterance_en')]
SYSTEM = '''Translate Swedish conversational speech into English accurately and completely.
Preserve meaning, sequence, hesitations, genuine repetitions, self-corrections, informal style and unfinished phrases.
Do NOT hallucinate extra repeated words, remove meaningful details, or summarize.
Return ONLY the English translation.'''

def key_for(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def read(path):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(encoding='utf-8') as f: return [json.loads(x) for x in f if x.strip()]
def write(path, rows):
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)
def append(path,row):
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def max_repeat(text):
    tokens=re.findall(r"\b[\w']+\b",text.lower())
    return max((sum(1 for _ in group) for _,group in itertools.groupby(tokens)),default=0)
def load_api():
    from dotenv import load_dotenv
    script=Path(__file__).resolve()
    load_dotenv(script.parents[2]/'.env')
    if not os.getenv('OPENAI_API_KEY'): raise RuntimeError('OPENAI_API_KEY missing')
    from openai import OpenAI
    return OpenAI()
def translate(client,model,src,retries):
    for attempt in range(retries+1):
        try:
            r=client.chat.completions.create(model=model,temperature=0,messages=[
                {'role':'system','content':SYSTEM},{'role':'user','content':src}])
            result=(r.choices[0].message.content or '').strip()
            if not result: raise ValueError('Empty translation')
            return result
        except Exception:
            if attempt==retries: raise
            time.sleep(min(30,2**attempt+random.random()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DEFAULT_DIR)
    p.add_argument('--model',default='gpt-4.1-mini')
    p.add_argument('--min-repeat',type=int,default=5)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--include-llm',action='store_true',help='Also recheck previous LLM translations')
    p.add_argument('--retries',type=int,default=3)
    p.add_argument('--max-items',type=int,default=0)
    args=p.parse_args()
    root=args.data_dir.resolve()
    data={n:read(root/n) for n in FILES}
    cache_rows=read(root/'translation_cache.jsonl')
    cache={r['key']:r for r in cache_rows if r.get('key')}
    # Recover original text by joining fields, rather than relying on the cache containing source.
    sources={};occ=Counter(); examples={}
    for name,rows in data.items():
        for row in rows:
            for original,en in (PAIRS_TURN if name.startswith('engagement_') else PAIRS_TRIPLE):
                src=row.get(original)
                if not isinstance(src,str) or not src.strip(): continue
                k=key_for(src); sources[k]=src;occ[k]+=1
                if isinstance(row.get(en),str) and row[en].strip(): examples.setdefault(k,row[en])
    targets={}
    for k,src in sources.items():
        cached=cache.get(k,{})
        text=cached.get('translation') or examples.get(k,'')
        if not isinstance(text,str): continue
        if not args.include_llm and cached.get('model')=='llm_repair': continue
        repeat=max_repeat(text)
        if repeat>=args.min_repeat:
            targets[k]={'source':src,'old':text,'repeat':repeat,'occurrences':occ[k]}
    targets=dict(sorted(targets.items(),key=lambda x:(-x[1]['repeat'],x[0])))
    log=root/'qc_repair_log.jsonl'
    done={}
    if log.exists():
        for r in read(log):
            if r.get('status')=='ok' and r.get('key') in sources and r.get('source')==sources[r['key']]: done[r['key']]=r['translation']
    pending=[(k,v) for k,v in targets.items() if k not in done]
    if args.max_items: pending=pending[:args.max_items]
    print(f'Unique sources: {len(sources)}; repeat-flagged: {len(targets)}; previously QC-repaired: {len(done)}; pending: {len(pending)}')
    for i,(k,v) in enumerate(pending,1): print(f' {i:02d} {k[:12]} repeats={v["repeat"]} occurrences={v["occurrences"]} old={v["old"][:95]!r}')
    if args.dry_run:return
    client=load_api() if pending else None
    for i,(k,v) in enumerate(pending,1):
        print(f'[{i}/{len(pending)}] {k[:12]}')
        try: en=translate(client,args.model,v['source'],args.retries)
        except Exception as e: print(f'  FAILED: {e}');continue
        # Prevent obvious LLM repetition failure from replacing existing translation.
        if max_repeat(en)>=max(args.min_repeat+3,9):
            print('  REJECTED: excessive repetition in new translation');continue
        record={'key':k,'source':v['source'],'old_translation':v['old'],'translation':en,
                'old_repeat':v['repeat'],'new_repeat':max_repeat(en),'model':args.model,'status':'ok'}
        append(log,record);done[k]=en
    # Only replace targets which were successfully QC repaired; previous log allows resumption.
    changes={k:en for k,en in done.items() if k in sources}
    updates=0
    for name,rows in data.items():
        pairs=PAIRS_TURN if name.startswith('engagement_') else PAIRS_TRIPLE
        for row in rows:
            for original,en_field in pairs:
                src=row.get(original)
                if isinstance(src,str) and key_for(src) in changes:
                    new=changes[key_for(src)]
                    if row.get(en_field)!=new:updates+=1;row[en_field]=new
    for k,en in changes.items():
        cache[k]={'key':k,'translation':en,'status':'ok','model':'llm_qc_repair'}
    # Log is already durable. Re-running after interruption re-applies all completed translations.
    for name,rows in data.items():write(root/name,rows)
    write(root/'translation_cache.jsonl',list(cache.values()))
    # Consistency and missing checks.
    mismatch=missing=0
    for name,rows in data.items():
        pairs=PAIRS_TURN if name.startswith('engagement_') else PAIRS_TRIPLE
        for row in rows:
            for original,en_field in pairs:
                src=row.get(original)
                if not isinstance(src,str) or not src.strip():continue
                translated=row.get(en_field)
                if not isinstance(translated,str) or not translated.strip():missing+=1
                elif cache.get(key_for(src),{}).get('translation')!=translated:mismatch+=1
    summary={'flagged_unique':len(targets),'qc_repaired_unique':len(set(targets)&set(done)),
             'pending_unique':len(set(targets)-set(done)),'updated_fields_this_run':updates,
             'untranslated_fields':missing,'cache_mismatch_fields':mismatch,
             'ready_for_training':missing==0 and mismatch==0 and len(set(targets)-set(done))==0}
    (root/'qc_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
