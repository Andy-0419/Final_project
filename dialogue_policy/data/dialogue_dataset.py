from datasets import load_dataset
from collections import defaultdict
from itertools import count
import pickle

def build_triples_from_conversation(
    utterances,
    conv_id
):
    triples = []

    for t in range(len(utterances)-2):

        triples.append(
            (
                utterances[t],
                utterances[t+1],
                utterances[t+2],
                conv_id
            )
        )

    return triples

def load_personachat(max_conversation=None):

    dataset = load_dataset("AlekseyKorshuk/persona-chat")

    triples = []

    conv_counter = 0

    for split in ["train", "validation"]:

        if (
        max_conversation is not None
        and conv_counter >= max_conversation
        ):
            break

        for row in dataset[split]:
            if (
                max_conversation is not None
                and conv_counter >= max_conversation
            ):
                break

            conv_id = f"persona_{conv_counter}"

            history = row["utterances"][-1]["history"]
            
            if len(history) >= 3:
                triples.extend(
                    build_triples_from_conversation(
                        history,
                        conv_id
                    )
                )

            conv_counter += 1
    
    print(
        "persona triples:",
        len(triples)
    )

    return triples

def load_empathethic_dialogues():
    dataset = load_dataset("empathetic_dialogues")

    triples = []

    for split in ["train", "validation"]:
        conv = []

        prev_conv_id = None

        for d in dataset[split]:
            conv_id = d["conv_id"]

            utterance = d["utterance"]

            if prev_conv_id is None:
                prev_conv_id = conv_id

            if conv_id != prev_conv_id:

                if len(conv) >= 3:
                    triples.extend(
                        build_triples_from_conversation(
                            conv,
                            prev_conv_id
                        )
                    )
                    
                conv = []
            
            conv.append(utterance)

            prev_conv_id = conv_id

    if len(conv) >= 3:

        triples.extend(
            build_triples_from_conversation(
                conv,
                prev_conv_id
            )
        )

    print("pairs length:", len(triples))
    print("sample:", triples[:3])
    
    return triples
            

def load_dialogue_pairs():
    triples = []

    empathethic_triples = load_empathethic_dialogues()
    persona_triples = load_personachat(max_conversation=3000)

    triples.extend(empathethic_triples)
    triples.extend(persona_triples)

    print(
        "empathethic:",
        len(empathethic_triples)
    )

    print(
        "persona:",
        len(persona_triples)
    )

    print(
        "total:",
        len(triples)
    )

    return triples

if __name__ == "__main__":
    triples = load_dialogue_pairs()

    with open("triples.pkl", "wb") as f:
        pickle.dump(triples, f)
    
    print("saved triples:", len(triples))