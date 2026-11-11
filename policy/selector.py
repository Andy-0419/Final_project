"""Greedy K16 baseline. Exact reward ties prefer the smaller Action ID."""
import math


def select_action(scored_actions):
    actions = list(scored_actions)
    ids = [a['action_id'] for a in actions]
    if len(ids)!=16 or any(type(i) is not int for i in ids) or set(ids)!=set(range(16)):
        raise ValueError('Policy requires all 16 distinct Action IDs 0..15')
    if len({a['action_mode'] for a in actions})!=1 or any(not math.isfinite(a['reward']) for a in actions):
        raise ValueError('Rewards must be finite and share one action mode')
    ranked = [dict(a,rank=i+1) for i,a in enumerate(sorted(actions,key=lambda a:(-a['reward'],a['action_id'])))]
    best = ranked[0]
    return dict(selected_action_id=best['action_id'],selected_reward=best['reward'],
                action_mode=best['action_mode'],ranked_actions=ranked,
                selected_reaction_prediction=best['reaction_prediction'],
                selected_reward_components=dict(scores=best['scores'],contributions=best['contributions']))
