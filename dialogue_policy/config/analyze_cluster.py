import pickle
import numpy as np
import sys
from collections import defaultdict, Counter

from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs
from dialogue_policy.data.text_encoder import TextEncoder
from dialogue_policy.models.emotion_model import EmotionModel

print("saving...")
log_file = open(
    "cluster_analysis.txt",
    "w",
    encoding="utf-8"
)

sys.stdout = log_file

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

def has_question(text):
    question_words = [
        "what", "why", "how", "when", "where", "who",
        "?", "궁금", "어떻게", "왜", "뭐", "무엇", "어떤"
    ]
    return any(w.lower() in text.lower() for w in question_words)


def has_advice(text):
    advice_words = [
        "should", "try", "maybe", "could", "need to",
        "해보", "하면 좋", "필요", "추천", "방법", "시도"
    ]
    return any(w.lower() in text.lower() for w in advice_words)


def has_reflection(text):
    reflection_words = [
        "sounds like", "seems like", "feel", "felt",
        "그랬구나", "느꼈", "마음", "생각", "힘들", "답답", "공감"
    ]
    return any(w.lower() in text.lower() for w in reflection_words)


def has_validation(text):
    validation_words = [
        "understand", "valid", "natural", "괜찮", "당연", "이해", "그럴 수"
    ]
    return any(w.lower() in text.lower() for w in validation_words)


def has_self_disclosure(text):
    self_words = [
        "I ", "my ", "me ", "나도", "내가", "나는", "저도", "제 생각"
    ]
    return any(w.lower() in text.lower() for w in self_words)


def has_direct_answer(text):
    answer_words = [
        "because", "therefore", "first", "second",
        "왜냐", "결국", "즉", "첫째", "둘째", "정리하면"
    ]
    return any(w.lower() in text.lower() for w in answer_words)


print("loading kmeans...")
with open("kmeans_persona.pkl", "rb") as f:
    kmeans = pickle.load(f)

with open("/content/triples.pkl", "rb") as f:
    triples = pickle.load(f)
'''
encoder = TextEncoder()

with open("/content/triples.pkl", "rb") as f:
    triples = pickle.load(f)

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
'''
print("predicting clusters...")

cluster_features = np.load("cluster_features.npy")
cluster_ids = np.load("cluster_ids.npy")
#cluster_ids = kmeans.predict(cluster_features)

centers = kmeans.cluster_centers_

distances = np.zeros(len(cluster_features))

cluster_counts = Counter(cluster_ids)

total = len(cluster_ids)

for i in range(len(cluster_features)):

    cid = cluster_ids[i]

    distances[i] = np.linalg.norm(
        cluster_features[i] - centers[cid]
    )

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

        "positive": positive_score(next_user),

        "advice": has_advice(response),
        "reflection": has_reflection(response),
        "validation": has_validation(response),
        "self_disclosure": has_self_disclosure(response),
        "direct_answer": has_direct_answer(response),

        "next_question": has_question(next_user),
        "next_self_disclosure": has_self_disclosure(next_user),

        "distance": distances[i],
    })

print("\n===== CLUSTER ANALYSIS =====")

TARGET_CLUSTERS = [3, 10, 17, 21, 23, 28]

for cid in sorted(cluster_responses.keys()):                   #      for cid in TARGET_CLUSTERS: 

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

    advice_rate = np.mean([
    s["advice"] for s in samples
    ])

    reflection_rate = np.mean([
        s["reflection"] for s in samples
    ])

    validation_rate = np.mean([
        s["validation"] for s in samples
    ])

    self_disclosure_rate = np.mean([
        s["self_disclosure"] for s in samples
    ])

    direct_answer_rate = np.mean([
        s["direct_answer"] for s in samples
    ])

    next_question_rate = np.mean([
        s["next_question"] for s in samples
    ])

    next_self_disclosure_rate = np.mean([
        s["next_self_disclosure"] for s in samples
    ])

    print(f"\n--- CLUSTER {cid} ---")

    print(f"response length : {avg_response_len:.2f}")
    print(f"next-user length: {avg_next_len:.2f}")

    print(f"question rate   : {question_rate:.2f}")

    print(f"disclosure      : {avg_disclosure:.2f}")

    print(f"disengagement   : {avg_disengagement:.2f}")

    print(f"positive score  : {avg_positive:.2f}")

    print(f"advice rate      : {advice_rate:.2f}")
    print(f"reflection rate  : {reflection_rate:.2f}")
    print(f"validation rate  : {validation_rate:.2f}")
    print(f"self disclosure  : {self_disclosure_rate:.2f}")
    print(f"direct answer    : {direct_answer_rate:.2f}")

    print(f"next question    : {next_question_rate:.2f}")
    print(f"next disclosure  : {next_self_disclosure_rate:.2f}")

    sorted_samples = sorted(
    cluster_responses[cid],
    key=lambda x: x["distance"]
    )

    print("\n=== MOST CENTRAL ===")

    for s in sorted_samples[:5]:

        print(f"\nDIST : {s['distance']:.3f}")
        print(f"USER: {s['user']}")
        print(f"BOT : {s['response']}")
        print(f"NEXT USER : {s['next_user']}")

    print("\n=== MOST PERIPHERAL ===")

    for s in sorted_samples[-5:]:

        print(f"\nDIST : {s['distance']:.3f}")
        print(f"USER: {s['user']}")
        print(f"BOT : {s['response']}")
        print(f"NEXT USER : {s['next_user']}")

# ==============================
print("\n===== CLUSTER DISTRIBUTION =====")

for cid, count in sorted(cluster_counts.items()):

    ratio = count / total * 100

    print(
        f"CLUSTER {cid:2d} : "
        f"{count:5d} "
        f"({ratio:5.2f}%)"
    )

'''
print("\n===== CLUSTER COUNTS =====")

for cid, count in sorted(cluster_counts.items()):
    print(f"CLUSTER {cid:2d} : {count}")

print("\n===== CLUSTER RANKING =====")

for cid, count in sorted(
    cluster_counts.items(),
    key=lambda x: x[1],
    reverse=True
):

    ratio = count / total * 100

    print(
        f"CLUSTER {cid:2d} : "
        f"{count:5d} "
        f"({ratio:5.2f}%)"
    )
    '''

log_file.close()