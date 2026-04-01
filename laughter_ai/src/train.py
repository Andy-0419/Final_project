import sys
sys.path.append("/content/laughter_ai/src")

from dataset import CelebAGenerator
from model import build_model

def train():
    img_dir="/content/img_align_celeba/img_align_celeba",
    attr_path="/content/list_attr_celeba.csv",
    partition_path="/content/list_eval_partition.csv"

    train_gen = CelebAGenerator(
        img_dir, attr_path, partition_path,
        mode="train",
        batch_size=128
    )

    val_gen = CelebAGenerator(
        img_dir, attr_path, partition_path,
        mode="val",
        batch_size=128
    )

    test_gen = CelebAGenerator(
        img_dir, attr_path, partition_path,
        mode="test",
        batch_size=128
    )

    model = build_model()

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=5,
        workers=4,
        use_multiprocessing=True
    )

    loss, acc = model.evaluate(test_gen)
    print(f"Test Accuracy: {acc:.4f}")

    model.save("/content/smile_model.h5")

if __name__ == "__main__":
    train()