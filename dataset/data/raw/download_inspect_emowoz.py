"""Download official EmoWOZ JSON files and inspect original dialogue-level splits.
Run from project root: python dataset/data/raw/download_inspect_emowoz.py
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.request import urlopen, Request

BASE = 'https://zenodo.org/records/6506504/files/'
FILES = ('emowoz-multiwoz.json', 'emowoz-dialmage.json', 'data-split.json')
EMOTIONS = {0:'neutral',1:'fearful',2:'dissatisfied',3:'apologetic',4:'abusive',5:'excited',6:'satisfied'}
VALENCE = {0:'neutral',1:'negative',2:'negative',3:'negative',4:'negative',5:'positive',6:'positive'}

def download(directory: Path, filename: str):
    path = directory / filename
    if path.is_file():
        print(f'[cached] {path}')
        return path
    url = BASE + filename + '?download=1'
    print(f'[download] {url}')
    req = Request(url, headers={'User-Agent':'Mozilla/5.0 EmoWOZ-research/1.0'})
    tmp = path.with_suffix(path.suffix + '.part')
    try:
        with urlopen(req, timeout=120) as src, tmp.open('wb') as out:
            while True:
                block = src.read(1024 * 1024)
                if not block: break
                out.write(block)
        with tmp.open('r', encoding='utf-8') as f:
            json.load(f)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', type=Path, default=Path('dataset/data/raw/emowoz'))
    p.add_argument('--skip-download', action='store_true')
    args = p.parse_args()
    root = args.dir
    root.mkdir(parents=True, exist_ok=True)
    if not args.skip_download:
        for filename in FILES:
            download(root, filename)
    for filename in FILES:
        if not (root / filename).exists():
            raise FileNotFoundError(f'Missing {root / filename}; download manually from {BASE}')
    multi = json.loads((root / FILES[0]).read_text(encoding='utf-8'))
    dialmage = json.loads((root / FILES[1]).read_text(encoding='utf-8'))
    splits = json.loads((root / FILES[2]).read_text(encoding='utf-8'))
    overlapping = set(multi) & set(dialmage)
    if overlapping:
        raise ValueError(f'Overlapping IDs between subsets: {list(overlapping)[:5]}')
    dialogues = {**multi, **dialmage}
    print('Source dialogues:', len(multi), 'MultiWOZ +', len(dialmage), 'DialMAGE')
    report = {'source_files': list(FILES), 'splits': {}}
    seen = {}
    for split in ('train','dev','test'):
        ids = splits[split]['multiwoz'] + splits[split]['dialmage']
        unique_ids = list(dict.fromkeys(ids))
        dup = len(ids) - len(unique_ids)
        emotion = Counter()
        valence = Counter()
        turns = 0
        for did in unique_ids:
            if did not in dialogues:
                raise KeyError(f'{split}: unknown dialogue {did}')
            if did in seen:
                raise ValueError(f'Cross-split leakage: {did} in {seen[did]} and {split}')
            seen[did] = split
            log = dialogues[did]['log']
            turns += len(log)
            for i, turn in enumerate(log):
                if i % 2 != 0:
                    continue  # Official HF script: user turns at even indices
                raw = turn.get('emotion')
                if not isinstance(raw, list) or len(raw) < 4:
                    raise ValueError(f'Unexpected emotion structure: {did} turn={i}: {raw!r}')
                label = raw[3]['emotion']
                if isinstance(label, bool) or not isinstance(label, int) or label not in EMOTIONS:
                    raise ValueError(f'Unexpected final emotion label: {did} turn={i}: {label!r}')
                emotion[EMOTIONS[label]] += 1
                valence[VALENCE[label]] += 1
        n = sum(emotion.values())
        report['splits'][split] = {'dialogues':len(unique_ids),'duplicate_ids_in_split':dup,'turns':turns,'user_annotations':n,'emotion':dict(emotion),'valence':dict(valence)}
        print(f'\n[{split}] dialogues={len(unique_ids)} turns={turns} annotations={n} duplicate_split_ids={dup}')
        print('  emotion:', dict(emotion))
        print('  valence:', {k: {'count':valence[k], 'percent':round(100*valence[k]/n,2) if n else 0} for k in ('negative','neutral','positive')})
    report['total_unique_dialogues'] = len(seen)
    out = root / 'distribution.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved: {out}')

if __name__ == '__main__':
    main()
