import numpy as np
from dialogue_policy.models.full_model import build_full_model
from dialogue_policy.config.actions import ACTIONS
from dialogue_policy.data.dataset_builder import build_dataset

num_actions = len(ACTIONS)
input_dim = 10

model = build_full_model(input_dim, num_actions)

model.compile(
    optimizer="adam",
    loss={
        "valence": "mse",
        "arousal": "mse",
        "engagement": "mse",
        "policy": "categorical_crossentropy"
    },
    loss_weights={
        "valence": 1.0,
        "arousal": 1.0,
        "engagement": 1.0,
        "policy": 1.0
    }
)

X, y = build_dataset(num_episodes=500, steps_per_episode=10)


model.fit(X, y, epochs=5, batch_size=32)
model.save_weights("model_weights.weights.h5")
print("model_weihts saved")