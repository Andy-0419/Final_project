"""API-free CPU model loading, history embedding, all Action modes and policy check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
# Must be set before importing Transformers. OpenAI is never instantiated here.
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''

from end_to_end.config import ROOT,resolve
from end_to_end.pipeline import ReactionPipeline,sha256
from conversation.history import build_predictor_context,predictor_turns
from generator.cluster_prompt_builder import load_representatives,build_prompt
from reward import score_actions
from policy import select_action
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context-encoder',default=None)
    parser.add_argument('--output',default=None,help='Optional JSON report, relative to project root')
    args=parser.parse_args()
    pipeline=ReactionPipeline(device='cpu',context_encoder=args.context_encoder)
    if pipeline.epoch!=9 or sha256(pipeline.checkpoint_path)!='3dae77f2e017822a86886888c79ca4d0a8d1b487092e9622461c00f5641d3fed':
        raise ValueError('Expected the original seed42 epoch9 checkpoint')
    reference=resolve('end_to_end/assets/context_encoder/encoder_manifest.json')
    if args.context_encoder is not None: reference=resolve(args.context_encoder)/'encoder_manifest.json'
    if reference.exists():
        doc=json.loads(reference.read_text(encoding='utf-8'))
        for name,details in doc['files'].items():
            if sha256(reference.parent/name)!=details['sha256']: raise ValueError('Encoder hash mismatch: '+name)
    reps=load_representatives()
    if any(len(reps[i])<3 for i in range(16)):
        raise ValueError('Missing real representative CSV; hybrid demo requires 3 responses per Cluster')
    outputs={}
    for mode in ('raw','normalized','medoid'):
        rows=pipeline.infer('I feel lonely.',mode)
        assert [r['action_id'] for r in rows]==list(range(16))
        result=select_action(score_actions(rows))
        assert result==pipeline.infer_policy('I feel lonely.',mode)
        outputs[mode]=dict(selected_action_id=result['selected_action_id'],reward=result['selected_reward'],
                           vector_shape=list(pipeline.action_vectors(mode).shape),exact_repeat=True)
    history=[dict(role='user',content='I feel lonely.'),dict(role='assistant',content='I am listening.'),
             dict(role='user',content='I miss my friends.')]
    turns=predictor_turns(history)
    embedding=pipeline.encode_turns(turns)
    assert embedding.shape==(1,384) and embedding.dtype==np.float32 and np.isfinite(embedding).all()
    assert np.allclose(np.linalg.norm(embedding,axis=1),1,atol=1e-6)
    result=pipeline.infer_policy(turns)
    prompt=build_prompt(history,result['selected_action_id'],pipeline.metadata,reps)
    assert prompt['messages'][1:]==history
    report=dict(status='passed',device=str(pipeline.device),cuda_used=False,api_calls=0,
                checkpoint_sha256=sha256(pipeline.checkpoint_path),epoch=pipeline.epoch,
                bank_sha256=sha256(pipeline.vector_path),context_encoder_source=pipeline.context_encoder_source,
                current_working_directory=str(Path.cwd()),project_root=str(ROOT),modes=outputs,
                predictor_context=build_predictor_context(history),context_shape=list(embedding.shape),
                representatives_per_cluster={str(i):len(v) for i,v in reps.items()},
                datasets_loaded=False,r3_r4_training_checkpoints_loaded=False,
                raw_prediction_sha256=hashlib.sha256(json.dumps(pipeline.infer('I feel lonely.'),sort_keys=True,ensure_ascii=False).encode()).hexdigest())
    if args.output:
        target=resolve(args.output); target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__': main()
