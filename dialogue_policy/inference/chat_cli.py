import numpy as np
from dialogue_policy.models.full_model import build_full_model
from dialogue_policy.config.actions import ACTIONS
from dialogue_policy.config.prompt import build_generation_prompt
from openai import OpenAI
from dialogue_policy.models.emotion_model import EmotionModel, adjust_state

client = OpenAI(api_key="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")

def select_action(policy_output):
    probs = policy_output / np.sum(policy_output)
    return np.random.choice(ACTIONS, p=probs)

def build_features(state, action_onehot):
    return np.concatenate([
        state,
        action_onehot
    ]).reshape(1, -1)

def generate_response(prompt):

    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.5
    )

    return response.choices[0].message.content

def main():
    print(" Chat started (type 'exit' to quit)\n")

    # model load
    model = build_full_model(input_dim=10, num_actions=len(ACTIONS))
    model.load_weights("model_weights.weights.h5")

    emotion_model = EmotionModel()

    # 초기상태
    prev_state = np.array([0.0, 0.5, 0.5])
    prev_action = np.zeros(len(ACTIONS))
    smile_prob = 0.5

    while True:
        user_input = input("YOU: ")
        if user_input == "exit":
            break
        
        valence, arousal, engagement, emotion = emotion_model.predict(user_input)

        valence, arousal, engagement = adjust_state(user_input, valence, arousal, engagement)

        state = [valence, arousal, engagement]

        features = np.concatenate([
            state,
            prev_action,
            np.zeros(10 - len(state) - len(prev_action))
        ]).reshape(1, -1)

        outputs = model.predict(features, verbose=0)

        policy = outputs["policy"][0]
        #valence = outputs["valence"][0][0]
        #arousal = outputs["arousal"][0][0]
        #engagement = outputs["engagement"][0][0]

        action = select_action(policy)

        action_onehot = np.zeros(len(ACTIONS))
        action_onehot[ACTIONS.index(action)] = 1

        prompt = build_generation_prompt(action, state, user_input)

        response = generate_response(prompt)

        print(f"\n[ACTION] {action}")
        print(f"[STATE] v={valence:.2f}, a={arousal:.2f}, e={engagement:.2f}")
        print(f"BOT: {response}\n")

        prev_state = np.array(state)
        prev_action = action_onehot

        smile_prob = 0.5        # 고정. 추후 업데이트

if __name__ == "__main__":
    main()