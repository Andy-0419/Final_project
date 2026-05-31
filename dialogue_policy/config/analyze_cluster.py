import pickle
import numpy as np
from collections import defaultdict

from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs
from dialogue_policy.data.text_encoder import TextEncoder
from dialogue_policy.models.emotion_model import EmotionModel

def word_length(text):
    return len(text.split())

def has_question(text):
    return "?" in text

def disclosure_score(text):

    text = text.lower()

    keywords = [
        "i feel",
        "i think",
        "i've",
        "i am",
        "my",
        "personally",
        "honestly",
        "for me"
    ]

    return sum(k in text for k in keywords)

def disengagement_score(text):

    text = text.lower()

    keywords = [
        "idk",
        "i don't know",
        "maybe",
        "nothing",
        "whatever",
        "hmm",
        "uh",
        "..."
    ]

    return sum(k in text for k in keywords)

def positive_score(text):

    text = text.lower()

    keywords = [
        "good",
        "better",
        "happy",
        "relaxed",
        "fun",
        "comfortable",
        "smile",
        "laugh",
        "peaceful"
    ]

    return sum(k in text for k in keywords)


print("loading kmeans...")
with open("kmeans.pkl", "rb") as f:
    kmeans = pickle.load(f)

encoder = TextEncoder()

triples = load_dialogue_pairs()

triples = triples[:2000]

dialogue_texts = [
    f"USER: {u} [SEP] BOT: {r}"
    for u, r, _, _ in triples
]

user_inputs = [u for u, _, _, _ in triples]
responses = [r for _, r, _, _ in triples]
next_users = [n for _, _, n, _ in triples]

print("embedding user inputs...")
user_embeddings = encoder.model.encode(
    user_inputs,
    batch_size=64,
    show_progress_bar=True
).astype(np.float32)

print("embedding next users...")
next_user_embeddings = encoder.model.encode(
    next_users,
    batch_size=64,
    show_progress_bar=True
).astype(np.float32)

transition_embeddings = (
        next_user_embeddings - user_embeddings
    )

response_embeddings = encoder.model.encode(
        responses,
        batch_size=64,
        show_progress_bar=True
    ).astype(np.float32)

cluster_features = np.concatenate([
        response_embeddings,
        user_embeddings,
        next_user_embeddings,
        transition_embeddings
    ], axis=1)

print("predicting clusters...")

cluster_ids = kmeans.predict(cluster_features)

cluster_responses = defaultdict(list)

for i, (cid, (user_input, response, next_user, conv_ids)) in enumerate(
    zip(cluster_ids, triples)
    ):

    cluster_responses[cid].append({
        "user": user_input,
        "response": response,
        "next_user": next_user,

        "response_len": word_length(response),
        "next_len": word_length(next_user),

        "question": has_question(response),

        "disclosure": disclosure_score(next_user),

        "disengagement": disengagement_score(next_user),

        "positive": positive_score(next_user)
    })

print("\n===== CLUSTER ANALYSIS =====")

for cid in sorted(cluster_responses.keys()):

    samples = cluster_responses[cid]

    avg_response_len = np.mean([
        s["response_len"] for s in samples
    ])

    avg_next_len = np.mean([
        s["next_len"] for s in samples
    ])

    question_rate = np.mean([
        s["question"] for s in samples
    ])

    avg_disclosure = np.mean([
        s["disclosure"] for s in samples
    ])

    avg_disengagement = np.mean([
        s["disengagement"] for s in samples
    ])

    avg_positive = np.mean([
        s["positive"] for s in samples
    ])

    print(f"\n--- CLUSTER {cid} ---")

    print(f"response length : {avg_response_len:.2f}")
    print(f"next-user length: {avg_next_len:.2f}")

    print(f"question rate   : {question_rate:.2f}")

    print(f"disclosure      : {avg_disclosure:.2f}")

    print(f"disengagement   : {avg_disengagement:.2f}")

    print(f"positive score  : {avg_positive:.2f}")

    for s in cluster_responses[cid][:10]:

        print(f"\nUSER: {s['user']}")
        print(f"BOT : {s['response']}")
        print(f"NEXT USER : {s['next_user']}")
