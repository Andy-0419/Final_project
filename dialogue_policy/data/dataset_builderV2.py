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
    pairs = load_dialogue_pairs()

    pairs = pairs[:10000]
    print("total pairs: ", len(pairs))

    print("loading kmeans.pkl...")
    with open("kmeans.pkl", "rb") as f:
        kmeans = pickle.load(f)
    
    X = []
    y_policy = []

    prev_action = np.zeros(20)
    prev_state = np.zeros(3)

    user_inputs = [u for u, _ in pairs]
    responses = [r for _, r in pairs]

    print("embedding user inputs...")
    user_embeddings = encoder.model.encode(
        user_inputs,
        batch_size=64,
        show_progress_bar=True
    ).astype(np.float32)

    print("embedding responses...")
    response_embeddings = encoder.model.encode(
        responses,
        batch_size=64,
        show_progress_bar=True
    ).astype(np.float64)

    print(response_embeddings.shape)
    print(response_embeddings.dtype)
    
    print("predicting with cluster...")
    cluster_ids = kmeans.predict(response_embeddings)

    for i, (user_input, response) in enumerate(tqdm(pairs)):

        if i % 500 == 0:
            print(f"progress: {i}/{len(pairs)}")
        
        # emotion
        v, a, e, _ = emotion_model.predict(user_input)
        state = np.array([v, a, e])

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