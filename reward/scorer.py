"""Convert the existing public infer() row schema to transparent rewards."""
import math
from numbers import Real
from .config import RewardConfig


def expansion_score(value):
    return math.tanh(value)


def question_score(value):
    return value


def termination_score(value):
    return 1-value


def engagement_score(probabilities):
    return probabilities[2]-probabilities[0]


def valence_score(probabilities):
    return probabilities[2]-probabilities[0]


def number(value, probability=False):
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value):
        raise ValueError('Prediction must be a finite numeric value')
    value = float(value)
    if probability and not 0<=value<=1:
        raise ValueError('Probability must be in [0,1]')
    return value


def distribution(values):
    if not hasattr(values,'__len__') or len(values)!=3:
        raise ValueError('Expected a three-class probability distribution')
    result = [number(v,True) for v in values]
    if not math.isclose(sum(result),1,abs_tol=1e-6,rel_tol=0):
        raise ValueError('Class probabilities must sum to one')
    return result


def score_actions(predictions, config=None):
    """Score infer() rows, preserving numeric predictions separately from scores.

    Metadata is deliberately excluded from numeric prediction snapshots.
    """
    config = RewardConfig() if config is None else config
    if not isinstance(config,RewardConfig):
        raise ValueError('config must be a validated RewardConfig')
    result, seen, modes = [],set(),set()
    for row in predictions:
        try:
            action_id, mode = row['action_id'],row['action_mode']
            if type(action_id) is not int or not 0<=action_id<16 or action_id in seen:
                raise ValueError('Action IDs must be distinct integers in 0..15')
            if mode not in ('raw','normalized','medoid'):
                raise ValueError('Invalid action mode')
            raw = dict(expansion=number(row['expansion']),
                       question_probability=number(row['question_probability'],True),
                       termination_probability=number(row['termination_probability'],True),
                       engagement_probabilities=distribution(row['engagement_probabilities']),
                       valence_probabilities=distribution(row['valence_probabilities']))
        except (KeyError,TypeError) as exc:
            raise ValueError(f'Missing or malformed reaction prediction: {exc}') from exc
        scores = dict(valence=valence_score(raw['valence_probabilities']),
                      expansion=expansion_score(raw['expansion']),
                      termination=termination_score(raw['termination_probability']),
                      engagement=engagement_score(raw['engagement_probabilities']),
                      question=question_score(raw['question_probability']))
        contributions = {t:config.weights[t]*v for t,v in scores.items()}
        result.append(dict(action_id=action_id,action_mode=mode,reaction_prediction=raw,
                           scores=scores,contributions=contributions,reward=sum(contributions.values())))
        seen.add(action_id)
        modes.add(mode)
    if len(modes)!=1 or not result:
        raise ValueError('Expected nonempty predictions from one action mode')
    return result
