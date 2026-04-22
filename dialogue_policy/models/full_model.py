from tensorflow.keras import layers, models

def build_full_model(input_dim, num_actions):
    inputs = layers.Input(shape=(input_dim,), name="input_features")

    # shared backbone
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.Dense(128, activation="relu")(x)

    # emotion heads
    valence = layers.Dense(1, activation="tanh", name="valence")(x)
    arousal = layers.Dense(1, activation="sigmoid", name="arousal")(x)
    engagement = layers.Dense(1, activation="sigmoid", name="engagement")(x)

    # policy heads
    policy = layers.Dense(num_actions, activation="softmax", name="policy")(x)

    model = models.Model(
        inputs=inputs,
        outputs={
            "valence": valence,
            "arousal": arousal,
            "engagement": engagement,
            "policy": policy
        }
    )

    return model