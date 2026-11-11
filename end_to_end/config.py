from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = 'predictor/outputs/phaseC/C_baseline_r4_c_h_action_all_seed42_64243e56e4/best_model.pt'
DEFAULT_VECTORS = 'end_to_end/assets/action_bank_k16_vectors.npy'
DEFAULT_METADATA = 'end_to_end/metadata/action_bank_k16_v02.json'
DEFAULT_CONTEXT_ENCODER = 'end_to_end/assets/context_encoder'
CONTEXT_ENCODER_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
DEFAULT_MEDOID_VECTORS = 'end_to_end/assets/action_bank_k16_medoid_vectors.npy'
DEFAULT_MEDOID_MANIFEST = 'end_to_end/assets/action_bank_k16_medoid_manifest.json'
# predictor.embedding_extractor CLI default; also checked against archived long contexts.
CONTEXT_MAX_LENGTH = 256
ENGAGEMENT_CLASSES = ('disengaged', 'managing', 'engaged')
VALENCE_CLASSES = ('negative', 'neutral', 'positive')
# Class IDs: dataset/reaction/reaction_predictors.py, EngagementPredictor/ValencePredictor.


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path
