
from dialogue_policy.env.user_simulator import UserSimulator
from dialogue_policy.agent.bandit import EpsilonGreedyBandit, ContextualBandit
from dialogue_policy.config.actions import ACTIONS

def train(num_episodes=200):

    env = UserSimulator()
    agent = ContextualBandit(ACTIONS)

    for episode in range(num_episodes):
        env.reset()
        total_reward = 0

        for step in range(10):
            context = env.get_context()
            
            action = agent.select_action(context)

            reward, prob = env.step(action)

            agent.update(context, action, reward)

            total_reward += reward

        if episode % 10 == 0:
            print(f"[Episode {episode}] total_reward={total_reward:.3f}")
            for ctx, values in agent.q_values.items():
                print(ctx, values)
            print("_" * 50)

if __name__ == "__main__":
    train()