import numpy as np
from dialogue_policy.data.text_encoder import TextEncoder
from dialogue_policy.data.action_clustering import ActionCluster
from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs
from dialogue_policy.models.emotion_model import EmotionModel
import pickle
from tqdm import tqdm

NUM_CLUSTERS = 30

def build_dataset_v2():
    encoder = TextEncoder()

    print("loading dialogue pairs...")
    with open("/content/triples.pkl", "rb") as f:
        triples = pickle.load(f)

    print("total pairs: ", len(triples))

    print("loading kmeans.pkl...")
    with open("kmeans_persona.pkl", "rb") as f:
        kmeans = pickle.load(f)
    
    X = []
    y_policy = []

    prev_action = np.zeros(NUM_CLUSTERS)
    prev_user_emb = np.zeros(384)
    last_conv_id = None

    user_inputs = [u for u, _, _, _ in triples]
    responses = [r for _, r, _, _ in triples]
    next_users = [n for _, _, n, _ in triples]
    conv_ids = [c for _, _, _, c in triples]

    dialogue_texts = [
        f"USER: {u} [SEP] BOT: {r}"
        for u, r, _, _ in triples
    ]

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

    print("predicting with cluster...")
    cluster_ids = kmeans.predict(cluster_features)
    
    for i, (user_input, response, next_user, conv_id) in enumerate(tqdm(triples)):

        if last_conv_id is None or conv_id != last_conv_id:
            prev_user_emb = np.zeros(384)
            prev_action = np.zeros(NUM_CLUSTERS)

        if i % 500 == 0:
            print(f"progress: {i}/{len(triples)}")

        # text embedding
        text_emb = user_embeddings[i]

        # cluster prediction
        cluster_id = cluster_ids[i]

        action_onehot = np.zeros(NUM_CLUSTERS)
        action_onehot[cluster_id] = 1

        # feature
        features = np.concatenate([
            text_emb,
            prev_user_emb,
            prev_action
        ])

        X.append(features)
        y_policy.append(action_onehot)

        prev_user_emb = text_emb
        prev_action = action_onehot
        last_conv_id = conv_id

    
    print("converting to numpy...")

    X = np.array(X, dtype=np.float32)
    y_policy = np.array(y_policy, dtype=np.float32)

    print("dataset done")
    print("X shape: ", X.shape)
    print("y shape: ", y_policy.shape)

    # cache
    np.save("X.npy", X)
    np.save("y_policy.npy", y_policy)

    print("saved cache dataset")

    return X, y_policy