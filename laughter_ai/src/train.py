from dataset import CelebAGenerator
from model import build_model

def train():
    train_gen = CelebAGenerator(
        img_dir="data/celeba/img_align_celeba",
        attr_path="data/celeba/list_attr_celeba.txt",
        batch_size=64
    )

    model = build_model()

    model.fit(
        train_gen,
        epochs=3
    )

    model.save("models/smile_model.h5")

if __name__ == "__main__":
    train()