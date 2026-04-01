import os
import pandas as pd
import numpy as np

from tensorflow.keras.utils import Sequence
from tensorflow.keras.preprocessing.image import load_img, img_to_array

class CelebAGenerator(Sequence):
    def __init__(self, img_dir, attr_path, partition_path, mode="train",  batch_size=32):
        self.img_dir = img_dir
        self.batch_size = batch_size

        attr_df = pd.read_csv(attr_path)
        part_df = pd.read_csv(partition_path)

        df = pd.merge(attr_df, part_df, on="image_id")
        
        if mode == "train":
            df = df[df["partition"] == 0]
        elif mode == "val":
            df = df[df["partition"] == 1]
        elif mode == "test":
            df = df[df["partition"] == 2]

        self.images = df["image_id"].values
        self.labels = df["Smiling"].values

    def __len__(self):
        return len(self.images) // self.batch_size
    
    def __getitem__(self, idx):
        batch_imgs = self.images[idx*self.batch_size:(idx+1)*self.batch_size]
        batch_labels = self.labels[idx*self.batch_size:(idx+1)*self.batch_size]

        X, y = [], []

        for img_name, label in zip(batch_imgs, batch_labels):
            path = os.path.join(self.img_dir, img_name)

            img = load_img(path, target_size=(224, 224))
            img = img_to_array(img) / 255.0

            X.append(img)
            y.append(1 if label == 1 else 0)
        
        return np.array(X), np.array(y)