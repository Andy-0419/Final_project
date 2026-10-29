import json
from collections import Counter
from pathlib import Path


OLD_PATH = Path("dialogue_policy/data/processed/esconv_interactions.jsonl")
NEW_PATH = Path("dataset/data/integration/reaction_dataset.jsonl")

split_map = {}

with OLD_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)

        conv_id = str(row["conv_id"])
        split = row["split"]

        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {conv_id} -> {split}")

        if conv_id in split_map and split_map[conv_id] != split:
            raise ValueError(f"Conflicting split: {conv_id}")

        split_map[conv_id] = split

updated_rows = []
missing_ids = set()
split_counts = Counter()

with NEW_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)

        if row["dataset"] == "esconv":
            conv_id = str(row["conv_id"])

            if conv_id not in split_map:
                missing_ids.add(conv_id)
                row["split"] = "excluded"
            else:
                row["split"] = split_map[conv_id]
                split_counts[row["split"]] += 1

        updated_rows.append(row)


if missing_ids:
    print(
        f"Excluded conversations: "
        f"{len(missing_ids)} → {sorted(missing_ids)}"
    )

temp_path = NEW_PATH.with_suffix(".jsonl.tmp")

with temp_path.open("w", encoding="utf-8") as f:
    for row in updated_rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

temp_path.replace(NEW_PATH)

print("Split restoration completed")
print("Conversations:", len(split_map))
print("Interactions:", dict(split_counts))