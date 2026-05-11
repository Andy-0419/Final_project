import numpy as np
from dialogue_policy.data.text_encoder import TextEncoder
from dialogue_policy.data.action_clustering import ActionCluster
from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs
from dialogue_policy.models.emotion_model import EmotionModel
import pickle
from tqdm import tqdm

def build_dataset_v2():
    encoder = TextEncoder()
    emotion_model = EmotionModel()

    print("loading dialogue pairs...")
    triples = load_dialogue_pairs()

    triples = triples[:2000]
    print("total pairs: ", len(triples))

    print("loading kmeans.pkl...")
    with open("kmeans.pkl", "rb") as f:
        kmeans = pickle.load(f)
    
    X = []
    y_policy = []

    prev_action = np.zeros(20)
    prev_state = np.zeros(3)

    user_inputs = [u for u, _, _ in triples]
    responses = [r for _, r, _ in triples]
    next_users = [n for _, _, n in triples]

    dialogue_texts = [
        f"USER: {u} [SEP] BOT: {r}"
        for u, r, _ in triples
    ]

    print("predicting emotions...")
    user_states = emotion_model.batch_predict(user_inputs)
    next_states = emotion_model.batch_predict(next_users)
    delta_states = next_states - user_states

    print("embedding dialogue texts...")
    dialogue_embeddings = encoder.model.encode(
        dialogue_texts,
        batch_size=64,
        show_progress_bar=True
    ).astype(np.float32)

    print("embedding user inputs...")
    user_embeddings = encoder.model.encode(
        user_inputs,
        batch_size=64,
        show_progress_bar=True
    ).astype(np.float32)

    cluster_features = np.concatenate([
        dialogue_embeddings,
        delta_states
    ], axis=1)

    print("predicting with cluster...")
    cluster_ids = kmeans.predict(cluster_features)

    for i, (user_input, response, next_user) in enumerate(tqdm(triples)):

        if i % 500 == 0:
            print(f"progress: {i}/{len(triples)}")
        
        # emotion
        state = user_states[i]

        # text embedding
        text_emb = user_embeddings[i]

        # cluster prediction
        cluster_id = cluster_ids[i]

        action_onehot = np.zeros(20)
        action_onehot[cluster_id] = 1

        # feature
        features = np.concatenate([
            text_emb,
            state,
            prev_state,
            prev_action
        ])

        X.append(features)
        y_policy.append(action_onehot)

        prev_action = action_onehot
        prev_state = state
    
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