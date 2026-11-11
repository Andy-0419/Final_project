"""Copy the audited MiniLM revision as ordinary, portable local files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from end_to_end.config import CONTEXT_ENCODER_REVISION,DEFAULT_CONTEXT_ENCODER,resolve

REPO='sentence-transformers/all-MiniLM-L6-v2'
FILES=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json',
       'special_tokens_map.json','vocab.txt','sentence_bert_config.json','modules.json',
       'config_sentence_transformers.json','1_Pooling/config.json']


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true',help='Allow downloading this exact revision if not cached')
    p.add_argument('--output-dir',default=DEFAULT_CONTEXT_ENCODER)
    args=p.parse_args()
    from huggingface_hub import snapshot_download
    source=Path(snapshot_download(REPO,revision=CONTEXT_ENCODER_REVISION,
                                  local_files_only=not args.download,allow_patterns=FILES))
    destination=resolve(args.output_dir)
    info={}
    for name in FILES:
        src=source/name
        if not src.is_file(): raise FileNotFoundError(f'Incomplete original encoder snapshot: {name}')
        dst=destination/name
        if dst.exists() and digest(dst)!=digest(src):
            raise ValueError(f'Existing encoder file differs; refusing to overwrite {dst}')
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists(): shutil.copyfile(src,dst)  # Read symlink targets; no cache symlink dependencies.
        info[name]={'sha256':digest(dst),'bytes':dst.stat().st_size}
    document=dict(repo_id=REPO,revision=CONTEXT_ENCODER_REVISION,files=info,
                  total_bytes=sum(v['bytes'] for v in info.values()),symlinks_required=False)
    (destination/'encoder_manifest.json').write_text(json.dumps(document,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(destination),revision=CONTEXT_ENCODER_REVISION,
                          file_count=len(info),total_bytes=document['total_bytes']),ensure_ascii=True))


if __name__=='__main__': main()
