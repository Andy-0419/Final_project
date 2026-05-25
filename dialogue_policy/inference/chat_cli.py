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
    probs = policy_output / np.sum(policy_output)
    return np.random.choice(len(probs), p=probs)

def build_features(state, action_onehot):
    return np.concatenate([
        state,
        action_onehot
    ]).reshape(1, -1)

# 임시 rule based 감정 추정
def estimate_dialogue_state(user_input, raw_state, prev_state):
    valence, arousal, engagement, emotion = raw_state

    text = user_input.lower()

    # 1. 강한 부정/무기력 표현 보정
    negative_keywords = [
        "힘들", "아무것도 하기 싫", "왜 사는지도", "모르겠어",
        "귀찮", "지쳤", "우울", "외롭"
    ]

    if any(k in text for k in negative_keywords):
        valence = min(valence, -0.5)

    # 2. 관계 불만족 신호 보정
    dissatisfaction_keywords = [
        "같은 말", "ai 같", "공감 안", "기계 같", "너는 항상"
    ]

    if any(k in text for k in dissatisfaction_keywords):
        valence = min(valence, -0.3)
        arousal = max(arousal, 0.6)
        engagement = max(engagement, 0.7)

    # 3. engagement 추정
    if len(user_input.strip()) <= 3:
        engagement = min(engagement, 0.3)
    elif any(k in text for k in ["몰라", "그냥", "딱히", "음"]):
        engagement = min(engagement, 0.4)
    elif len(user_input.strip()) >= 25:
        engagement = max(engagement, 0.7)

    return valence, arousal, engagement, emotion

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
        0: """
        상대의 상황에 관심을 보이며
        자연스럽게 추가 질문을 하는 말투.
        너무 차갑지 않게 대화 이어가기.
        """,

        # 1
        1: """
        상대의 감정에 공감하고
        긍정적으로 반응하며 격려하는 말투.
        """,

        # 2
        2: """
        상대 경험에 반응하지만
        약간 개인 경험이나 의견을 섞는 말투.
        자연스럽고 캐주얼하게 답변.
        """,

        # 3 (매우 좋음)
        3: """
        상대를 안심시키고 지지하는 말투.
        따뜻하고 안정감을 주며
        상대가 편안함을 느끼게 답변.
        """,

        # 4
        4: """
        상대 이야기를 가볍게 받아주며
        부담 없이 추가 질문하는 말투.
        """,

        # 5 (좋음)
        5: """
        상대 감정을 이해하고
        진지하게 공감하며 대화를 이어가는 말투.
        상대가 더 이야기하고 싶게 반응.
        """,

        # 6
        6: """
        담백하고 현실적으로 반응하며
        자연스럽게 대화를 이어가는 말투.
        """,

        # 7 (위험)
        7: """
        짧고 안전하게 반응.
        공격적이거나 이상한 표현 없이
        무난하게 대화 이어가기.
        """,

        # 8
        8: """
        상대 경험에 호응하고
        편안하게 리액션하는 말투.
        """,

        # 9
        9: """
        상대 상황에 관심을 보이며
        놀람이나 걱정을 표현하는 말투.
        """,

        # 10
        10: """
        상대 이야기에 몰입하며
        자신의 경험이나 생각도 조금 섞어
        친근하게 대화하는 말투.
        """,

        # 11 (매우 좋음)
        11: """
        따뜻하게 감정을 인정하고
        상대를 위로하고 응원하는 말투.
        """,

        # 12
        12: """
        짧지만 친절하게 반응하며
        자연스럽게 대화를 이어가는 말투.
        """,

        # 13
        13: """
        감정적으로 적극 반응하며
        상대 기분을 북돋아주는 말투.
        다정하고 인간적으로 답변.
        """,

        # 14
        14: """
        호기심을 가지고 질문하며
        상대 이야기를 더 깊게 듣는 말투.
        """,

        # 15 (핵심)
        15: """
        깊게 공감하고
        상대 감정을 이해하려 노력하며
        상담하듯 대화를 이어가는 말투.
        """,

        # 16
        16: """
        부드럽게 공감하고
        상대 경험을 자연스럽게 받아주는 말투.
        """,

        # 17 (위험)
        17: """
        지나친 반응 없이
        차분하고 안전하게 대화 이어가기.
        """,

        # 18
        18: """
        상대 이야기를 편안하게 받아주고
        공감하며 자연스럽게 이어가는 말투.
        """,

        # 19 (좋음)
        19: """
        친구처럼 편안하게
        일상 대화를 이어가는 캐주얼한 말투.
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
        
        #valence, arousal, engagement, emotion = emotion_model.predict(user_input)
        raw_state = emotion_model.predict(user_input)
        valence, arousal, engagement, emotion = estimate_dialogue_state(user_input, raw_state, prev_state)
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

        action_onehot = np.zeros(NUM_CLUSTERS)
        action_onehot[cluster_id] = 1

        recent_context = "\n".join(
            conversation_history[-6:]
        )

        prompt = f"""
        최근 대화:
        {recent_context}

        사용자의 상태 변화:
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