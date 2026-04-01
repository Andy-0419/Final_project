import sys
sys.path.append("/content/laughter_ai/src")

from dataset import CelebAGenerator
from model import build_model

def train():
    train_gen = CelebAGenerator(
        img_dir="/content/img_align_celeba/img_align_celeba",
        attr_path="/content/list_attr_celeba.csv",
        batch_size=64
    )

    model = build_model()

    model.fit(
        train_gen,
        epochs=3
    )

    model.save("/content/smile_model.h5")

if __name__ == "__main__":
    train()