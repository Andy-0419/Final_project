from datasets import load_dataset
from collections import defaultdict

def load_dialogue_pairs():
    dataset = load_dataset("empathetic_dialogues")

    pairs = []

    for split in ["train", "validation"]:
        data = dataset[split]

        conv_dict = defaultdict(list)

        for d in data:
            conv_dict[d["conv_id"]].append(d)

        for conv in conv_dict.values():
            conv = sorted(conv, key=lambda x: int(x["utterance_idx"]))

            for i in range(len(conv) - 1):
                user_input = conv[i]["utterance"]
                response = conv[i + 1]["utterance"]

                if user_input.strip() and response.strip():
                    pairs.append((user_input, response))

    print("pairs length:", len(pairs))
    print("sample:", pairs[:3])
    
    return pairs