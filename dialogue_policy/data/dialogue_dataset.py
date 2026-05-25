from datasets import load_dataset
from collections import defaultdict

def load_dialogue_pairs():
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
                    for t in range(len(conv)-2):

                        user_t = conv[t]
                        bot_t = conv[t+1]
                        user_t1 = conv[t+2]

                        triples.append((
                            user_t,
                            bot_t,
                            user_t1,
                            prev_conv_id
                        ))
                    
                conv = []
            
            conv.append(utterance)

            prev_conv_id = conv_id

    if len(conv) >= 3:

        for t in range(len(conv)-2):

            user_t = conv[t]
            bot_t = conv[t+1]
            user_t1 = conv[t+2]

            triples.append((
                user_t,
                bot_t,
                user_t1,
                prev_conv_id
            ))

    print("pairs length:", len(triples))
    print("sample:", triples[:3])
    
    return triples