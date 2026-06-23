import numpy as np
from dialogue_policy.models.full_model import build_full_model
from dialogue_policy.config.actions import ACTIONS
from dialogue_policy.data.dataset_builderV2 import build_dataset_v2
import os
from tensorflow.keras.callbacks import ModelCheckpoint

num_actions = 30
input_dim = 798

model = build_full_model(input_dim, num_actions)

model.compile(
    optimizer="adam",
    loss={
        #"valence": "mse",
        #"arousal": "mse",
        #"engagement": "mse",
        "policy": "categorical_crossentropy"
    },
    loss_weights={
        #"valence": 1.0,
        #"arousal": 1.0,
        #"engagement": 1.0,
        "policy": 1.0
    }
)

if os.path.exists("X.npy") and os.path.exists("y_policy.npy"):

    print("loading cached dataset...")

    X = np.load("X.npy")
    y_policy = np.load("y_policy.npy")
else:
    X, y_policy = build_dataset_v2()

print("X shape: ", X.shape)
print("y_policy shape", y_policy.shape)

checkpoint = ModelCheckpoint(
    "best.weights.h5",
    monitor="loss",
    save_best_only=True,
    save_weights_only=True
)

model.fit(
    X, 
    {"policy": y_policy}, 
    epochs=5, 
    batch_size=64, 
    verbose=1,
    callbacks=[checkpoint]
)

model.save_weights("model_weights.weights.h5")
print("model_weihts saved")