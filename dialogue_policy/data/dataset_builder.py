import numpy as np
from dialogue_policy.env.user_simulator import UserSimulator
from dialogue_policy.config.actions import ACTIONS
from dialogue_policy.agent.bandit import ContextualBandit

def softmax(x):
    x = np.array(x)
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def action_to_onehot(action):
    onehot = np.zeros(len(ACTIONS))
    idx = ACTIONS.index(action)
    onehot[idx] = 1
    return onehot

def get_state_vector(env):
    valence = env.mood_score

    if env.emotion == "anxiety":
        arousal = 0.3
    elif env.emotion == "sadness":
        arousal = 0.8
    else:
        arousal = 0.5

    engagement = 1.0 if env.engagement == "high" else 0.0

    return np.array([valence, arousal, engagement])

def build_dataset(num_episodes=500, steps_per_episode=10):
    env = UserSimulator()
    agent = ContextualBandit(ACTIONS, epsilon=0.2)

    X = []
    y_valence = []
    y_arousal = []
    y_engagement = []
    y_policy = []

    for _ in range(num_episodes):
        env.reset()

        prev_state = get_state_vector(env)

        for _ in range(steps_per_episode):
            context = env.get_context()
            agent._init_context(context)

            q_vals = agent.q_values[context]
            probs = softmax(list(q_vals.values()))
            action = np.random.choice(ACTIONS, p=probs)

            action_onehot = action_to_onehot(action)

            reward, smile_prob = env.step(action)

            agent.update(context, action, reward)
            next_state = get_state_vector(env)

            features = np.concatenate([
                [smile_prob],
                prev_state,
                action_onehot
            ])

            if reward > 0.1:

                X.append(features)

                y_valence.append(next_state[0])
                y_arousal.append(next_state[1])
                y_engagement.append(next_state[2])

                y_policy.append(action_onehot)

            prev_state = next_state
    
    X = np.array(X)

    y = {
        "valence": np.array(y_valence),
        "arousal": np.array(y_arousal),
        "engagement": np.array(y_engagement),
        "policy": np.array(y_policy) 
    }

    return X, y