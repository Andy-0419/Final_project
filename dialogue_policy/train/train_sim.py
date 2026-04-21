
from dialogue_policy.env.user_simulator import UserSimulator
from dialogue_policy.agent.bandit import EpsilonGreedyBandit, ContextualBandit
from dialogue_policy.config.actions import ACTIONS
from llm_client import generate_response

def train(num_episodes=200):

    env = UserSimulator()
    agent = ContextualBandit(ACTIONS)

    for episode in range(num_episodes):
        env.reset()
        total_reward = 0

        for step in range(10):
            context = env.get_context()
            
            action = agent.select_action(context)

            #response = generate_response(action, context)
            #print(f"[BOT]: {response}")

            reward, prob = env.step(action)

            agent.update(context, action, reward)

            total_reward += reward

        if episode % 10 == 0:
            print(f"[Episode {episode}] total_reward={total_reward:.3f}")
            for ctx, values in agent.q_values.items():
                print(ctx, values)
            print("_" * 50)


# 자연어 생성 테스트
def run_test():
    env = UserSimulator()
    agent = ContextualBandit(ACTIONS)

    env.reset()

    for step in range(5):
        context = env.get_context()
        action = agent.select_action(context)
        
        response = generate_response(action, context)

        print(f"\n[STATE] {context}")
        print(f"[ACTION] {action}")
        print(f"[BOT] {response}")

        reward, prob = env.step(action)
        agent.update(context, action, reward)

        print(f"[REWARD] {reward:.3f} | smile_prob={prob:.3f}")

if __name__ == "__main__":
    #train()
    run_test()