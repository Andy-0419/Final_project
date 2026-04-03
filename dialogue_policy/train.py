
from dialogue_policy.env.user_simulator import UserSimulator
from dialogue_policy.agent.bandit import EpsilonGreedyBandit
from dialogue_policy.config.actions import ACTIONS

def train(num_episodes=200):

    env = UserSimulator()
    agent = EpsilonGreedyBandit(ACTIONS)

    for episode in range(num_episodes):
        env.reset()
        total_reward = 0

        for step in range(10):
            action = agent.select_action()

            reward, prob = env.step(action)

            agent.update(action, reward)

            total_reward += reward

        if episode % 10 == 0:
            print(f"[Episode {episode}] total_reward={total_reward}")
            print("Q-values:", agent.q_values)

if __name__ == "__main__":
    train()