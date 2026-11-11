"""Pure computation tests; integration checks run in the sensitivity experiment."""
import copy
import math
import unittest
from reward import RewardConfig, score_actions
from policy import select_action


def rows():
    return [dict(action_id=i,action_mode='raw',expansion=.5,
                 question_probability=.2,termination_probability=.1,
                 engagement_probabilities=[.2,.3,.5],valence_probabilities=[.1,.3,.6]) for i in range(16)]


class RewardPolicyTests(unittest.TestCase):
    def test_formula_and_no_mutation(self):
        original = rows()
        before = copy.deepcopy(original)
        result = score_actions(original)
        expected = .35*.5+.30*math.tanh(.5)+.20*.9+.10*.3+.05*.2
        self.assertAlmostEqual(result[0]['reward'],expected)
        self.assertEqual(original,before)
        self.assertAlmostEqual(sum(result[0]['contributions'].values()),expected)
        self.assertEqual(result[0]['reaction_prediction']['expansion'],.5)

    def test_invalid_weights(self):
        for weights in ({},dict(valence=.4,expansion=.3,termination=.2,engagement=.1,question=.05),
                        dict(valence=-.35,expansion=1.,termination=.2,engagement=.1,question=.05),
                        dict(valence=float('nan'),expansion=.3,termination=.2,engagement=.1,question=.05)):
            with self.subTest(weights=weights),self.assertRaises(ValueError):
                RewardConfig(weights)

    def test_bad_head_values(self):
        for key,value in [('expansion',float('nan')),('expansion',float('inf')),
                          ('question_probability',1.1),('termination_probability',-.1),
                          ('engagement_probabilities',[.5,.5]),('valence_probabilities',[.1,.1,.1]),
                          ('valence_probabilities',[0,float('nan'),1])]:
            x=rows(); x[0][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                score_actions(x)
        x=rows(); del x[0]['expansion']
        with self.assertRaises(ValueError):
            score_actions(x)

    def test_rank_and_tie_break(self):
        scored=score_actions(rows())
        result=select_action(reversed(scored))
        self.assertEqual(result['selected_action_id'],0)
        self.assertEqual([a['action_id'] for a in result['ranked_actions']],list(range(16)))
        scored[7]['reward']=2
        self.assertEqual(select_action(scored)['selected_action_id'],7)
        self.assertEqual([a['rank'] for a in select_action(scored)['ranked_actions']],list(range(1,17)))

    def test_all_action_ids_and_mode_required(self):
        for change in ('missing','duplicate','mode'):
            x=rows()
            if change=='missing': x.pop()
            if change=='duplicate': x[1]['action_id']=0
            if change=='mode': x[1]['action_mode']='medoid'
            with self.subTest(change=change),self.assertRaises(ValueError):
                select_action(score_actions(x))

    def test_metadata_does_not_affect_reward(self):
        original=rows(); altered=copy.deepcopy(original)
        for r in altered:
            r['label_for_humans_only']='arbitrary interpretation'
        self.assertEqual(score_actions(original),score_actions(altered))


if __name__=='__main__':
    unittest.main()
