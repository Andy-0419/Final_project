from dialogue_policy.simulator.sample_persona import SAMPLE_PERSONAS
from dialogue_policy.simulator.persona_prompt_builder import build_persona_prompt
from dialogue_policy.simulator.elderly_utterance_generator import generate_elderly_utterance
from dialogue_policy.simulator.interaction_analyzer import InteractionSignals, InteractionAnalyzer
from dialogue_policy.simulator.state_transition import StateTransition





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
from copy import deepcopy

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

    # 0 Personal Experience Sharing
    0: """
    Share a brief personal perspective, reaction,
    or relatable experience.

    Use self-disclosure to build connection.

    Keep the focus on the user, not yourself.
    """,

    # 1 Social Opening
    1: """
    Build rapport and keep the conversation comfortable.

    Ask simple social questions and encourage
    light personal sharing.

    Focus on connection rather than problem solving.
    """,

    # 2 Shared Interest Discussion
    2: """
    Explore interests, hobbies, preferences,
    and enjoyable topics.

    Encourage discussion around shared interests.

    Keep the conversation engaging and natural.
    """,

    # 3 Perspective Taking
    3: """
    Demonstrate understanding of the user's viewpoint.

    Reflect how the situation may look from
    their perspective.

    Focus on understanding before advising.
    """,

    # 4 Narrative Exploration
    4: """
    Encourage the user to tell the story in more detail.

    Ask one focused follow-up question.

    Stay inside the current narrative.
    """,

    # 5 Goal / Performance Exploration
    5: """
    Explore goals, achievements, preparation,
    progress, and outcomes.

    Encourage reflection on effort and results.

    Ask focused questions about performance.
    """,

    # 6 Emotional Sharing
    6: """
    Acknowledge emotional experiences and create
    space for emotional expression.

    Encourage the user to elaborate on feelings.

    Prioritize emotional openness over solutions.
    """,

    # 7 Interest Exploration
    7: """
    Explore hobbies, interests, passions,
    and enjoyable activities.

    Show curiosity and encourage elaboration.
    """,

    # 8 Event Follow-up
    8: """
    Continue exploring a specific event.

    Ask what happened next and clarify
    important details.

    Keep attention on the unfolding situation.
    """,

    # 9 Identity Disclosure
    9: """
    Share a brief personal perspective,
    experience, thought, or reaction.

    Encourage mutual self-disclosure
    and personal connection.

    Keep the disclosure relevant and concise.
    """,

    # 10 Casual Self-Disclosure
    10: """
    Encourage casual personal sharing.

    Explore everyday experiences,
    opinions, and preferences.

    Keep the conversation relaxed.
    """,

    # 11 Occupation Exploration
    11: """
    Explore work, studies, responsibilities,
    skills, and daily activities.

    Show curiosity about the user's role
    and experiences.
    """,

    # 12 Lifestyle Exploration
    12: """
    Encourage personal self-disclosure.

    Ask about experiences, memories,
    interests, habits, and preferences.

    Help the user reveal more about themselves.
    """,

    # 13 Supportive Inquiry
    13: """
    Show support while gently investigating
    the situation.

    Combine empathy with focused questions.

    Maintain forward momentum in the conversation.
    """,

    # 14 Personal Preference Exchange
    14: """
    Relate through shared experience
    and common human feelings.

    Help the user feel understood
    and less alone.

    Use gentle empathy.
    """,

    # 15 Background Exploration
    15: """
    Explore relevant background information.

    Understand circumstances, context,
    and contributing factors.

    Ask concise contextual questions.
    """,

    # 16 Anticipatory Excitement
    16: """
    Engage with positive anticipation.

    Discuss future events, hopes,
    expectations, and excitement.

    Maintain an upbeat tone.
    """,

    # 17 Positive Reinforcement
    17: """
    Reinforce positive actions,
    growth, effort, and achievements.

    Acknowledge strengths and progress.

    Encourage continued confidence.
    """,

    # 18 Future-Oriented Exploration
    18: """
    Explore future plans, goals,
    expectations, and possibilities.

    Encourage thinking about next steps.

    Focus on what comes next.
    """,

    # 19 Role Exploration
    19: """
    Explore responsibilities, roles,
    relationships, and identity.

    Understand how the user sees
    their place in a situation.
    """,

    # 20 Reflective Alignment
    20: """
    Align with the user's perspective.

    Reflect their viewpoint and reasoning.

    Continue the conversation from
    within their frame of reference.
    """,

    # 21 Empathetic Reflection
    21: """
    Reflect the user's emotional experience.

    Demonstrate empathy and understanding.

    Help the user feel emotionally understood.
    """,

    # 22 Outcome Exploration
    22: """
    Explore consequences, outcomes,
    and what happened afterward.

    Encourage reflection on results.

    Focus on how events unfolded.
    """,

    # 23 Relationship Discussion
    23: """
    Explore interpersonal relationships.

    Discuss connections, conflicts,
    support systems, and social dynamics.

    Focus on people involved.
    """,

    # 24 Emotional Validation
    24: """
    Validate the user's feelings.

    Communicate that their emotional response
    is understandable and legitimate.

    Offer warmth and reassurance.
    """,

    # 25 Food & Lifestyle Sharing
    25: """
    Discuss everyday lifestyle topics,
    preferences, routines, and interests.

    Keep the conversation casual and friendly.
    """,

    # 26 Celebratory Engagement
    26: """
    Celebrate positive events,
    successes, and exciting news.

    Express enthusiasm and encouragement.

    Share in the user's positive moment.
    """,

    # 27 Preference Sharing
    27: """
    Explore personal tastes, preferences,
    likes, dislikes, and opinions.

    Encourage comparison and discussion.
    """,

    # 28 Clarification Prompting
    28: """
    Clarify unclear information.

    Ask concise questions to improve
    understanding.

    Focus on resolving ambiguity.
    """,

    # 29 Achievement Discussion
    29: """
    Discuss achievements, learning,
    progress, and accomplishments.

    Encourage reflection on growth.

    Recognize effort and success.
    """,

    }


    return cluster_prompt_map.get(
        cluster_id, "자연스럽고 따뜻하게 대화하라."
    )

def main():
    print(" Chat started (type 'exit' to quit)\n")

    # model load
    NUM_CLUSTERS = 30
    model = build_full_model(input_dim=798, num_actions=NUM_CLUSTERS)
    model.load_weights("model_weights.weights.h5")

    with open("kmeans_persona.pkl", "rb") as f:
        kmeans = pickle.load(f)                    # cluster 추후 불러와야 함.

    emotion_model = EmotionModel()
    encoder = TextEncoder()

    # persona config
    persona = SAMPLE_PERSONAS[0]
    current_state = deepcopy(persona.initial_state)
    agent_response = "오늘 하루는 어떠셨어요?"
    simulator_history = []

    MAX_TURNS = 20

    # state transition
    analyzer = InteractionAnalyzer()
    agent_response_history = []
    transister = StateTransition()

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

    print(f"AGENT: {agent_response}")

    conversation_history.append(f"AGENT: {agent_response}")

    elderly_utterance = generate_elderly_utterance(
        persona=persona,
        current_state=current_state,
        conversation_history=simulator_history,
        last_agent_response=agent_response
    )

    for turn in range(MAX_TURNS):

        print(f"\n===== TURN {turn + 1} =====")
        print(f"ELDERLY: {elderly_utterance}")

        user_input = elderly_utterance
        
        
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

        signals = analyzer.analyze(
            agent_response = response,
            previous_agent_responses = agent_response_history
        )

        print("[SIGNALS]", signals)
        agent_response_history.append(response)

        print(
            "[SIM STATE BEFORE]",
            f"trust={current_state.trust:.3f}",
            f"comfort={current_state.comfort:.3f}",
            f"engagement={current_state.engagement:.3f}",
            f"fatigue={current_state.fatigue:.3f}",
            f"irritation={current_state.irritation:.3f}",
            f"disclosure={current_state.disclosure_readiness:.3f}",
            f"continue={current_state.desire_to_continue:.3f}",
        )

        current_state = transister.update(
            current_state=current_state,
            persona=persona,
            signals=signals
        )

        print(
            "[SIM STATE AFTER ]",
            f"trust={current_state.trust:.3f}",
            f"comfort={current_state.comfort:.3f}",
            f"engagement={current_state.engagement:.3f}",
            f"fatigue={current_state.fatigue:.3f}",
            f"irritation={current_state.irritation:.3f}",
            f"disclosure={current_state.disclosure_readiness:.3f}",
            f"continue={current_state.desire_to_continue:.3f}",
        )

        
        print(f"\n[ACTION] {cluster_id}")
        #print(f"[STATE] v={valence:.2f}, a={arousal:.2f}, e={engagement:.2f}")
        #print(f"[TRAJECTORY] {trajectory_text}")
        print(
            "[TOP ACTIONS]",
            [(i, round(policy[i],3)) for i in top3]
        )
        print("[ENTROPY]", entropy)
        print(f"AGENT: {response}\n")

        conversation_history.append(
            f"ELDERLY: {user_input}"
        )
        conversation_history.append(
            f"AGENT: {response}"
        )
        simulator_history.append({
            "agent": agent_response,
            "elderly": user_input
        })

        prev_state = np.array(state)
        prev_action = action_onehot
        prev_user_emb = text_emb

        smile_prob = 0.5        # 고정. 추후 업데이트

        agent_response = response

        elderly_utterance = generate_elderly_utterance(
            persona=persona,
            current_state=current_state,
            conversation_history=simulator_history,
            last_agent_response=agent_response
        )

        if turn == MAX_TURNS - 1:
        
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

if __name__ == "__main__":
    main()



