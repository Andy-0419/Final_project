import numpy as np
from dialogue_policy.models.full_model import build_full_model
from dialogue_policy.config.actions import ACTIONS
from dialogue_policy.config.prompt import build_generation_prompt
from openai import OpenAI
from dialogue_policy.models.emotion_model import EmotionModel, adjust_state
from dialogue_policy.data.text_encoder import TextEncoder
import pickle
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def select_cluster(policy_output):
    probs = policy_output / np.sum(policy_output)
    return np.random.choice(len(probs), p=probs)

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

def cluster_to_prompt(cluster_id):                      # cluster id -> action label -> prompt 형태로 수정
    return f"cluster {cluster_id} 스타일로 답변해라"

def main():
    print(" Chat started (type 'exit' to quit)\n")

    # model load
    NUM_CLUSTERS = 20
    model = build_full_model(input_dim=410, num_actions=NUM_CLUSTERS)
    model.load_weights("model_weights.weights.h5")

    with open("kmeans.pkl", "rb") as f:
        kmeans = pickle.load(f)                    # cluster 추후 불러와야 함.

    emotion_model = EmotionModel()
    encoder = TextEncoder()

    # 초기상태
    prev_state = np.array([0.0, 0.5, 0.5])
    prev_action = np.zeros(NUM_CLUSTERS)
    smile_prob = 0.5

    while True:
        user_input = input("YOU: ")
        if user_input == "exit":
            break
        
        valence, arousal, engagement, emotion = emotion_model.predict(user_input)
        text_emb = encoder.encode(user_input)

        valence, arousal, engagement = adjust_state(user_input, valence, arousal, engagement)

        state = [valence, arousal, engagement]

        features = np.concatenate([
            text_emb,
            state,
            prev_state,
            prev_action
        ]).reshape(1, -1)

        outputs = model.predict(features, verbose=0)

        policy = outputs["policy"][0]
        #valence = outputs["valence"][0][0]
        #arousal = outputs["arousal"][0][0]
        #engagement = outputs["engagement"][0][0]

        cluster_id = select_cluster(policy)

        action_onehot = np.zeros(NUM_CLUSTERS)
        action_onehot[cluster_id] = 1

        prompt = f"""
        사용자 입력:
        {user_input}

        응답 스타일:
        {cluster_to_prompt(cluster_id)}

        짧고 자연스럽게 답변해라.
        """  

        response = generate_response(prompt)

        print(f"\n[ACTION] {cluster_id}")
        print(f"[STATE] v={valence:.2f}, a={arousal:.2f}, e={engagement:.2f}")
        print(f"BOT: {response}\n")

        prev_state = np.array(state)
        prev_action = action_onehot

        smile_prob = 0.5        # 고정. 추후 업데이트

if __name__ == "__main__":
    main()