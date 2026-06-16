import numpy as np
from dialogue_policy.models.full_model import build_full_model
from dialogue_policy.config.actions import ACTIONS
from dialogue_policy.config.prompt import build_generation_prompt
from openai import OpenAI
from dialogue_policy.models.emotion_model import EmotionModel
from dialogue_policy.data.text_encoder import TextEncoder
import pickle
import os
from collections import Counter

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

TEMPERATURE = 0.7
def select_cluster(policy_output):
    
    logits = np.log(
        policy_output + 1e-8
    )

    scaled = logits / TEMPERATURE

    probs = np.exp(
        scaled - np.max(scaled)
    )

    probs /= probs.sum()

    return np.random.choice(
        len(probs),
        p = probs
    )
    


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
        0: """
        Clarify unclear details.
        Ask one concise question.
        Focus on understanding.
        """,

        # 1 "clarification"
        1: """
        Clarify important details.
        Seek understanding before moving forward.
        """,

        # 2
        

        # 3  optimistic engagement
        

        # 4 "narrative_elicitation"
        4: """
        Encourage the user to tell the story in more detail.
        Ask at most one focused follow-up question.
        Stay inside the current narrative.
        """,

        # 5 "shared_experience"
        5: """
        Encourage the user to tell more of the story.
        Expand the narrative naturally.
        """,

        # 6
        

        # 7 (위험)
        7: """
        Offer encouragement and positive support.
        Keep the tone uplifting.
        """,

        # 8
        
        # 9 personal_disclosure
        9: """
        Share a personal perspective,
        experience, thought, or reaction.

        Use appropriate self-disclosure
        to build trust and connection.

        The goal is to encourage
        mutual personal sharing.

        Do not dominate the conversation.

        Keep the self-disclosure brief
        and relevant to the user's topic.
        """,
        

        # 10 "active_exploration"
        10: """
        Investigate unclear details.
        Ask targeted questions to fill missing information.
        Actively explore the situation.
        """,

        # 11 (매우 좋음)
        

        # 12 "self_disclosure_elicitation"
        12: """
        Encourage personal self-disclosure.

        Ask questions that help the user talk
        about their own experiences, preferences,
        memories, interests, and personal stories.

        The goal is not to solve a problem immediately,
        but to help the user reveal more about themselves.
        """,

        # 13
        13: """
        Show interest and keep the conversation moving.
        Use light follow-up questions.
        """,
        

        # 14 "casual_stabilization"
        14: """
        Relate through shared experience.

        Respond as if the user's feelings or situation
        are understandable and relatable.

        Use gentle empathy and occasional references
        to similar experiences or common human feelings.

        The goal is to make the user feel understood
        and less alone.
        """,

        # 15 (핵심)
        15: """
        Acknowledge and affirm the user's experience.
        Do not over-analyze.
        Keep the response warm and concise.
        """,

        # 16 "light_guidance"
        16: """
        Offer simple suggestions or encouragement.
        Keep responses concise.
        """,

        # 17 (위험)
        

        # 18 "emotional_exploration"
        18: """
        Explore the context of the situation.

        Clarify missing details and understand
        what actually happened.

        Ask focused follow-up questions about
        people, events, actions, circumstances,
        and relationships involved.

        Do not focus primarily on emotions.
        Focus on understanding the situation itself.
        """,

        # 19 "deep_reflective_continuation"
        19: """
        Align with the user's perspective.

        Acknowledge their viewpoint and continue
        the conversation from within their frame
        of reference.

        Do not challenge or redirect immediately.

        Show that you understand how they see things
        and gently build on their perspective.

        The goal is perspective alignment and
        reflective continuation.
        """,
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
    action_history = []
    entropy_history = []
    action_confidence_history = []
    top3_history = []

    while True:
        user_input = input("YOU: ")
        if user_input == "exit":

            print("\n===== ACTION DISTRIBUTION =====")

            counts = Counter(action_history)
            total = len(action_history)

            for cid, count in sorted(
                counts.items(),
                key=lambda x: x[1],
                reverse=True
            ):
                ratio = count / total * 100

                print(
                    f"CLUSTER {cid:2d} : "
                    f"{count:3d} "
                    f"({ratio:5.2f}%)"
                )
            
            print("\n===== TOP3 FREQUENCY =====")

            top3_counts = Counter(
                top3_history
            )

            total_top3 = len(top3_history)

            for cid, count in sorted(
                top3_counts.items(),
                key=lambda x: x[1],
                reverse=True
            ):
                ratio = count / total_top3 * 100

                print(
                    f"CLUSTER {cid:2d} : "
                    f"{count:3d} "
                    f"({ratio:5.2f}%)"
                )

            if len(entropy_history) > 0:

                print("\n===== ENTROPY =====")
                print(
                    "mean:",
                    round(np.mean(entropy_history), 3)
                )
                print(
                    "min :",
                    round(np.min(entropy_history), 3)
                )
                print(
                    "max :",
                    round(np.max(entropy_history), 3)
                )
            print(
                "\nmean confidence:",
                round(np.mean(action_confidence_history), 3)
            )
            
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
        top3_history.extend(top3.tolist())

        p = policy / policy.sum()
        entropy = -np.sum(
            p * np.log(p + 1e-8)
        )

        action_history.append(cluster_id)
        entropy_history.append(entropy)
        action_confidence_history.append(float(np.max(policy)))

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
        print("[ENTROPY]", entropy)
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