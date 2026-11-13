"""Build an explicit minimal demo copy, without datasets, credentials or training artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from end_to_end.config import ROOT,DEFAULT_CHECKPOINT,resolve

CODE={
    'end_to_end':['__init__.py','config.py','action_vectors.py','pipeline.py','cli.py','conversation_runner.py'],
    'predictor':['embedding_extractor.py','data.py','model.py','model_c.py'],
    'reward':['__init__.py','config.py','scorer.py'],
    'policy':['__init__.py','selector.py'],
    'generator':['__init__.py','config.py','cluster_prompt_builder.py','openai_generator.py'],
    'conversation':['__init__.py','history.py','session.py'],
    'demo':['__init__.py','prepare_encoder.py','audit_environment.py','smoke_test.py','build_bundle.py'],
}
ASSETS=[DEFAULT_CHECKPOINT,'end_to_end/assets/action_bank_k16_vectors.npy',
        'end_to_end/assets/action_bank_k16_medoid_vectors.npy','end_to_end/assets/action_bank_k16_medoid_manifest.json',
        'end_to_end/metadata/action_bank_k16_v02.json','clustering/cluster_samples/kmeans_k16_centroids.npy',
        'clustering/cluster_samples/full_train384_k16_center_boundary.csv',
        'requirements-demo.txt','DEMO_SETUP.md','.gitignore']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='demo_bundle')
    parser.add_argument('--dashboard',action='store_true',help='Also include the Gradio UI and its standalone runtime lock')
    args=parser.parse_args()
    destination=resolve(args.output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Refusing to overwrite an existing demo directory; choose a new --output-dir')
    paths=[Path(folder)/name for folder,names in CODE.items() for name in names]+[Path(p) for p in ASSETS]
    if args.dashboard:
        paths += [Path('dashboard')/name for name in ('__init__.py','app.py','service.py','views.py','style.css','requirements.txt','README.md')]
        paths += [Path('requirements-dashboard.txt')]
    encoder=ROOT/'end_to_end/assets/context_encoder'
    if not (encoder/'encoder_manifest.json').is_file():
        raise FileNotFoundError('Run demo/prepare_encoder.py first')
    paths += [p.relative_to(ROOT) for p in encoder.rglob('*') if p.is_file()]
    manifest=[]
    for relative in paths:
        source=ROOT/relative
        if not source.is_file(): raise FileNotFoundError(source)
        target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        with target.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        manifest.append(dict(path=relative.as_posix(),bytes=target.stat().st_size,sha256=digest))
    data=dict(files=manifest,total_bytes=sum(row['bytes'] for row in manifest),
              contains_credentials=False,contains_original_datasets=False,contains_training_r3_r4_checkpoints=False)
    (destination/'demo/manifest.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    (ROOT/'demo/copy_manifest.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(destination),files=len(manifest),total_bytes=data['total_bytes']),ensure_ascii=True))


if __name__=='__main__': main()
