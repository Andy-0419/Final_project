"""Reuse the trained Phase C model and original frozen context extraction."""
import hashlib
import json
import logging
from dataclasses import fields

import keras
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from predictor.embedding_extractor import DEFAULT_MODEL, context_text, encode
from predictor.data import sample_key
from predictor.model import TASK_DIMS
from predictor.model_c import PredictorConfig, build_predictor
from .config import (CONTEXT_MAX_LENGTH, DEFAULT_CHECKPOINT, DEFAULT_METADATA,
                     DEFAULT_VECTORS, DEFAULT_CONTEXT_ENCODER, CONTEXT_ENCODER_REVISION,
                     ENGAGEMENT_CLASSES, VALENCE_CLASSES, resolve)
from .action_vectors import select_vectors

LOG = logging.getLogger(__name__)


def sha256(path):
    digest = hashlib.sha256()
    with resolve(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def saved_vectors(path, keys):
    """Read keyed frozen embeddings; selected keys are supplied by Train rows."""
    with np.load(resolve(path), allow_pickle=False) as source:
        index = {str(k): i for i, k in enumerate(source['keys'])}
        if any(k not in index for k in keys):
            raise ValueError(f'Missing saved sample key in {path}')
        vectors = source['embeddings'][[index[k] for k in keys]].astype(np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError('Non-finite frozen reference embedding')
    return vectors


def first_train_row(path):
    with resolve(path).open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row.get('split') == 'train':
                return row
    raise ValueError('No Train reference row found')


def postprocess(logits):
    """Exact formulas from predictor.trainer.predict_test, without label evaluation."""
    result = {}
    for task, values in logits.items():
        if task == 'expansion':
            result[task] = values.reshape(-1)
        elif task in ('question', 'termination'):
            result[task] = 1.0 / (1.0 + np.exp(-np.clip(values.reshape(-1), -50, 50)))
        else:
            z = values - np.max(values, axis=1, keepdims=True)
            exp = np.exp(z)
            result[task] = exp / exp.sum(axis=1, keepdims=True)
    return result


class ReactionPipeline:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, vectors=DEFAULT_VECTORS,
                 metadata=DEFAULT_METADATA, device='cpu', threads=4, action_mode='raw', context_encoder=None):
        if action_mode not in ('raw','normalized','medoid'):
            raise ValueError('action_mode must be raw, normalized, or medoid')
        self.action_mode = action_mode
        if keras.backend.backend() != 'torch':
            raise RuntimeError('The saved predictor requires the Keras torch backend')
        if threads < 1:
            raise ValueError('threads must be positive')
        torch.set_num_threads(threads)
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True)
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA is unavailable; use --device cpu')
        self.checkpoint_path = resolve(checkpoint)
        self.vector_path = resolve(vectors)
        self.metadata_path = resolve(metadata)
        self.vectors = np.load(self.vector_path, allow_pickle=False)
        if self.vectors.shape != (16,384) or self.vectors.dtype != np.float32 or not np.isfinite(self.vectors).all():
            raise ValueError('Action Bank must contain finite float32 vectors with shape (16,384)')
        self.vectors.setflags(write=False)  # No reordering or renormalization.
        self._action_vector_cache = {'raw':self.vectors}
        document = json.loads(self.metadata_path.read_text(encoding='utf-8'))
        expected_hash = document.get('vector_file_sha256')
        actual_hash = sha256(self.vector_path)
        self.asset_verification = {'actual_sha256':actual_hash,'declared_vector_sha256':expected_hash,
                                   'declared_vector_hash_matches':expected_hash==actual_hash}
        if expected_hash and expected_hash != actual_hash:
            original_path = resolve('clustering/cluster_samples/kmeans_k16_centroids.npy')
            if (not original_path.exists() or sha256(original_path) != document.get('source_centroids_sha256')
                    or not np.array_equal(self.vectors,np.load(original_path,allow_pickle=False))):
                raise ValueError('Metadata Bank hash mismatch and original centroid provenance cannot be verified')
            self.asset_verification['original_centroid_hash_verified'] = True
            self.asset_verification['original_centroid_array_order_verified'] = True
            LOG.warning('Metadata vector_file_sha256 is stale. Actual Bank matches the independently verified original centroids byte/row values; metadata is unchanged.')
        if document.get('representation') != 'R4-C-h':
            raise ValueError('Expected R4-C-h metadata')
        self.metadata = {}
        for action in document['actions']:
            i = action['action_id']
            if type(i) is not int or not 0 <= i < 16 or i in self.metadata:
                raise ValueError('Metadata Action IDs must uniquely cover 0..15')
            if action['vector_index'] != i or action['cluster_id'] != i:
                raise ValueError('Action ID, vector index and cluster ID must coincide')
            self.metadata[i] = action
        if set(self.metadata) != set(range(16)):
            raise ValueError('Metadata is missing Action IDs')
        checkpoint_data = torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)
        if 'model_state' not in checkpoint_data or 'config' not in checkpoint_data:
            raise ValueError('Missing predictor model_state/config; no substitute model is created')
        self.training_config = checkpoint_data['config']
        self.epoch = checkpoint_data.get('epoch')
        cfg = self.training_config
        missing = {'model','action_npz','context_npz','dataset'} - set(cfg)
        if missing:
            raise ValueError(f'Missing training/preprocessing provenance fields: {sorted(missing)}')
        if resolve(cfg['action_npz']).name != 'r4_c_h_action_all.npz':
            raise ValueError('Checkpoint was not trained on the verified R4-C-h action NPZ')
        if resolve(cfg['context_npz']).name != 'context_all.npz':
            raise ValueError('Unverified context embedding source; preprocessing must be audited before use')
        required = {f.name for f in fields(PredictorConfig)}
        if 'model' not in cfg or set(cfg['model']) != required:
            raise ValueError('Complete Phase C model config required; architecture defaults are not guessed')
        if cfg['model']['context_dim'] != 384 or cfg['model']['action_dim'] != 384:
            raise ValueError('Checkpoint dimensions do not match the verified context/Action Bank')
        self.model = build_predictor(PredictorConfig(**cfg['model']), context_only=False)
        self.model.load_state_dict(checkpoint_data['model_state'], strict=True)
        self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        # Same encoder identifier, pooling, role serialization and L2 as extractor.
        # Offline-only: a missing original encoder is reported, never substituted.
        local_encoder = resolve(context_encoder or DEFAULT_CONTEXT_ENCODER)
        if context_encoder is not None and not local_encoder.is_dir():
            raise FileNotFoundError(f'Local Context Encoder directory not found: {local_encoder}')
        self.context_encoder_source = str(local_encoder) if local_encoder.is_dir() else DEFAULT_MODEL
        encoder_kwargs = {'local_files_only':True}
        if not local_encoder.is_dir():
            encoder_kwargs['revision'] = CONTEXT_ENCODER_REVISION
        self.encoder = AutoModel.from_pretrained(self.context_encoder_source, **encoder_kwargs).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.context_encoder_source, **encoder_kwargs)
        self.encoder.requires_grad_(False)
        LOG.info('Checkpoint=%s epoch=%s; context/action inputs=(16,384) float32', self.checkpoint_path, self.epoch)
        LOG.info('Raw centroid norms (IDs 0..15)=%s', np.linalg.norm(self.vectors,axis=1).round(6).tolist())

    def encode_turns(self, turns):
        if not turns or turns[-1].get('role') != 'user':
            raise ValueError('Context must end with the current user turn')
        for turn in turns:
            if set(turn) != {'role','text'} or turn['role'] not in ('user','agent'):
                raise ValueError('Context uses exactly role=user/agent and text')
            if not isinstance(turn['text'],str) or not turn['text'].strip():
                raise ValueError('Context text must be nonempty')
        return encode([context_text({'context':turns})], 'r0', self.encoder,
                      self.tokenizer, self.device, 1, CONTEXT_MAX_LENGTH, 'h')

    def encode_context(self, text):
        return self.encode_turns([{'role':'user','text':text}])

    @torch.inference_mode()
    def predict_vectors(self, contexts, actions):
        contexts, actions = np.asarray(contexts), np.asarray(actions)
        if contexts.ndim != 2 or contexts.shape != actions.shape or contexts.shape[1] != 384 or len(contexts)==0:
            raise ValueError('Expected paired context/action matrices with shape (N,384)')
        if contexts.dtype != np.float32 or actions.dtype != np.float32:
            raise ValueError('Predictor inputs must be float32')
        if not np.isfinite(contexts).all() or not np.isfinite(actions).all():
            raise ValueError('NaN/Inf input')
        inputs = {k:torch.as_tensor(v.copy(),dtype=torch.float32,device=self.device)
                  for k,v in [('context',contexts),('action',actions)]}
        self.model.eval()
        out = self.model(inputs, training=False)
        if set(out) != set(TASK_DIMS):
            raise ValueError('Unexpected output Head names')
        raw = {}
        for task, width in TASK_DIMS.items():
            value = out[task].detach().cpu().numpy()
            if value.shape != (len(contexts),width) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f'Invalid {task} output shape/dtype/value')
            raw[task] = value
        predictions = postprocess(raw)
        for task, value in predictions.items():
            if not np.isfinite(value).all():
                raise ValueError(f'NaN/Inf in processed {task}')
            if task != 'expansion' and (np.any(value < 0) or np.any(value > 1)):
                raise ValueError(f'Probability out of range: {task}')
            if task in ('engagement','valence') and not np.allclose(value.sum(axis=1),1,atol=1e-6):
                raise ValueError(f'Invalid softmax normalization: {task}')
        return raw, predictions

    def action_vectors(self, mode=None):
        mode = self.action_mode if mode is None else mode
        if mode not in self._action_vector_cache:
            self._action_vector_cache[mode] = select_vectors(self.vectors,mode,self.vector_path)
        return self._action_vector_cache[mode]

    def infer(self, text, action_mode=None):
        mode = self.action_mode if action_mode is None else action_mode
        vectors = self.action_vectors(mode)
        # A string retains the original single-user contract. Structured turns
        # are already windowed; serialize exactly once via encode_turns().
        context = self.encode_context(text) if isinstance(text,str) else self.encode_turns(text)
        _, predictions = self.predict_vectors(np.repeat(context,16,axis=0),vectors)
        norms = np.linalg.norm(vectors,axis=1)
        LOG.info('Action mode=%s; vector norms (IDs 0..15)=%s',mode,norms.round(6).tolist())
        LOG.info('Context norm=%.8f; single Predictor batch size=16',np.linalg.norm(context[0]))
        rows = []
        for i in range(16):
            engagement = int(predictions['engagement'][i].argmax())
            valence = int(predictions['valence'][i].argmax())
            # Human metadata is read only after numeric predictions are complete.
            rows.append({'action_id':i,'action_mode':mode,'action_vector_norm':float(norms[i]),
                         'label_for_humans_only':self.metadata[i].get('label_for_humans_only',''),
                         'expansion':float(predictions['expansion'][i]),
                         'question_probability':float(predictions['question'][i]),
                         'question_class':int(predictions['question'][i]>=.5),
                         'termination_probability':float(predictions['termination'][i]),
                         'termination_class':int(predictions['termination'][i]>=.5),
                         'engagement_class':engagement,'engagement_label':ENGAGEMENT_CLASSES[engagement],
                         'engagement_probabilities':predictions['engagement'][i].tolist(),
                         'valence_class':valence,'valence_label':VALENCE_CLASSES[valence],
                         'valence_probabilities':predictions['valence'][i].tolist()})
        return rows

    def infer_policy(self, text, action_mode=None, reward_config=None):
        """Add heuristic selection above the unchanged public inference path."""
        from reward import score_actions
        from policy import select_action
        return select_action(score_actions(self.infer(text, action_mode), reward_config))

    def log_reference_norms(self):
        row = first_train_row(self.training_config['dataset'])
        vector = saved_vectors(self.training_config['action_npz'],[sample_key(row)])[0]
        reference_norm = float(np.linalg.norm(vector))
        differences = np.linalg.norm(self.vectors,axis=1)-reference_norm
        LOG.info('Actual Train response norm=%.8f key=%s',reference_norm,sample_key(row))
        LOG.info('Centroid minus actual-response norm (IDs 0..15)=%s',differences.round(6).tolist())
        LOG.info('Selected Action mode=%s; norms=%s',self.action_mode,
                 np.linalg.norm(self.action_vectors(),axis=1).round(6).tolist())
        return {'reference_key':sample_key(row),'actual_response_norm':reference_norm,
                'centroid_norms':np.linalg.norm(self.vectors,axis=1).tolist(),
                'centroid_minus_response_norm':differences.tolist()}
