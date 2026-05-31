import numpy as np
from dialogue_policy.models.full_model import build_full_model
from dialogue_policy.config.actions import ACTIONS
from dialogue_policy.config.prompt import build_generation_prompt
from openai import OpenAI
from dialogue_policy.models.emotion_model import EmotionModel
from dialogue_policy.data.text_encoder import TextEncoder
import pickle
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def select_cluster(policy_output):
    #probs = policy_output / np.sum(policy_output)
    #return np.random.choice(len(probs), p=probs)
    return np.argmax(policy_output)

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

    cluster_prompt_map = {
        
        # 0
        

        # 1 "clarification"
        1: """
        Clarify important details.
        Seek understanding before moving forward.
        """,

        # 2
        

        # 3 (매우 좋음)
        

        # 4 "narrative_elicitation"
        4: """
        Encourage the user to tell the story in more detail.
        Ask at most one focused follow-up question.
        Stay inside the current narrative.
        """,

        # 5 "shared_experience"
        5: """
        Build connection through relatable experiences.
        Encourage mutual sharing.
        """,

        # 6
        

        # 7 (위험)
        

        # 8
        

        # 9
        

        # 10 "active_exploration"
        10: """
        Investigate unclear details.
        Ask targeted questions to fill missing information.
        Actively explore the situation.
        """,

        # 11 (매우 좋음)
        

        # 12 "self_disclosure_elicitation"
        12: """
        Invite the user to talk about their own experiences.
        Encourage detailed personal stories.
        Avoid giving advice too quickly.
        """,

        # 13
        

        # 14 "casual_stabilization"
        14: """
        Keep the conversation comfortable.
        Avoid excessive questions.
        Focus on natural continuation.
        """,

        # 15 (핵심)
       

        # 16 "light_guidance"
        16: """
        Offer simple suggestions or encouragement.
        Keep responses concise.
        """,

        # 17 (위험)
        

        # 18 "emotional_exploration"
        18: """
        Explore the user's perspective naturally.
        Encourage them to elaborate without forcing emotional analysis.
        Focus on understanding rather than diagnosing feelings.
        """,

        # 19 "deep_reflective_continuation"
        19: """
        Stay immersed in the user's perspective.
        Reflect and expand their thoughts naturally.
        Do not rush to solutions.
        """
    }

    return cluster_prompt_map.get(
        cluster_id, "자연스럽고 따뜻하게 대화하라."
    )

def main():
    print(" Chat started (type 'exit' to quit)\n")

    # model load
    NUM_CLUSTERS = 20
    model = build_full_model(input_dim=788, num_actions=NUM_CLUSTERS)
    model.load_weights("model_weights.weights.h5")

    with open("kmeans.pkl", "rb") as f:
        kmeans = pickle.load(f)                    # cluster 추후 불러와야 함.

    emotion_model = EmotionModel()
    encoder = TextEncoder()

    # 초기상태
    prev_state = np.array([0.0, 0.5, 0.5])
    prev_action = np.zeros(NUM_CLUSTERS)
    prev_user_emb = np.zeros(384)
    smile_prob = 0.5
    conversation_history = []
    state_history = []

    while True:
        user_input = input("YOU: ")
        if user_input == "exit":
            break
        
        valence, arousal, engagement, emotion = emotion_model.predict(user_input)
        text_emb = encoder.encode(user_input)

        state = [valence, arousal, engagement]

        state_history.append(state)
        state_history = state_history[-20:]

        recent_states = np.array(state_history[-5:])

        avg_valence = np.mean(recent_states[:, 0])
        avg_arousal = np.mean(recent_states[:, 1])
        avg_engagement = np.mean(recent_states[:, 2])

        valence_trend = recent_states[-1][0] - recent_states[0][0]
        engagement_trend = recent_states[-1][2] - recent_states[0][2]

        trajectory_summary = []

        if avg_engagement < 0.4:
            trajectory_summary.append(
                "사용자의 engagement가 전반적으로 낮은 상태"
            )
        
        if engagement_trend < -0.2:
            trajectory_summary.append(
                "최근 engagement가 감소하는 추세"
            )

        if avg_valence < -0.3:
            trajectory_summary.append(
                "사용자가 지속적으로 부정적인 감정 상태"
            )
        
        if valence_trend < -0.2:
            trajectory_summary.append(
                "최근 감정 상태가 악화되는 추세"
            )

        trajectory_text = "\n".join(trajectory_summary)

        features = np.concatenate([
            text_emb,
            prev_user_emb,
            prev_action
        ]).reshape(1, -1)

        outputs = model.predict(features, verbose=0)

        policy = outputs["policy"][0]
        #valence = outputs["valence"][0][0]
        #arousal = outputs["arousal"][0][0]
        #engagement = outputs["engagement"][0][0]

        cluster_id = select_cluster(policy)
        top3 = np.argsort(policy)[-3:][::-1]

        action_onehot = np.zeros(NUM_CLUSTERS)
        action_onehot[cluster_id] = 1

        recent_context = "\n".join(
            conversation_history[-6:]
        )

        prompt = f"""
        최근 대화:
        {recent_context}

        대화 흐름 참고:
        {trajectory_text}

        현재 사용자 입력:
        {user_input}

        응답 스타일:
        {cluster_to_prompt(cluster_id)}

        규칙:
        - 이전 대화 흐름을 자연스럽게 이어라.
        - 이미 말한 내용을 반복하지 마라.
        - 사용자의 현재 질문이나 의도를 우선적으로 해결해라.
        - 짧고 자연스럽게 답변해라.
        """  

        response = generate_response(prompt)

        print(f"\n[ACTION] {cluster_id}")
        print(f"[STATE] v={valence:.2f}, a={arousal:.2f}, e={engagement:.2f}")
        print(f"[TRAJECTORY] {trajectory_text}")
        print(
            "[TOP ACTIONS]",
            [(i, round(policy[i],3)) for i in top3]
        )
        print(f"BOT: {response}\n")

        conversation_history.append(
            f"USER: {user_input}"
        )
        conversation_history.append(
            f"BOT: {response}"
        )

        prev_state = np.array(state)
        prev_action = action_onehot
        prev_user_emb = text_emb

        smile_prob = 0.5        # 고정. 추후 업데이트

if __name__ == "__main__":
    main()