import json
from pathlib import Path

DATA_DIR = Path("data/raw/transformers")

dataset = json.loads(
    (DATA_DIR / "generated_pilot.json").read_text(
        encoding="utf-8"
    )
)

dialogues = {
    dialogue["dialogue_id"]: dialogue
    for dialogue in dataset
}

corrections = []


def fix(dialogue_id, message_index, new_content, action=None):

    message = dialogues[dialogue_id]["messages"][message_index]

    corrections.append({
        "dialogue_id": dialogue_id,
        "message_index": message_index,
        "old_content": message["content"],
        "new_content": new_content
    })

    message["content"] = new_content

    if action is not None:
        message["action"] = action

# D0003: Correct the subword decomposition

fix(
    "D0003",
    5,
    "Maybe it could be split into 'un', 'believ' and 'able'?"
)

fix(
    "D0003",
    6,
    "Yes. A hypothetical tokenizer could split the word "
    "into those pieces if they exist in its vocabulary. "
    "Punctuation may also be represented as separate tokens, "
    "depending on the tokenizer."
)

# D0023: Correct the positional encoding explanation

fix(
    "D0023",
    4,
    "Without positional information or position-dependent "
    "masking, self-attention can distinguish token content "
    "but does not inherently distinguish sequence order."
)

fix(
    "D0023",
    6,
    "Some Transformers add positional vectors to embeddings. "
    "Others, such as those using rotary positional embeddings, "
    "apply position-dependent rotations to query and key vectors."
)

# D0001: Verify understanding in a new scenario

fix("D0001", 4,
    "In a causal Transformer, could a token attend to "
    "another token that appeared four positions earlier?")

fix("D0001", 5,
    "Yes, provided that the attention mask allows it. "
    "Attention is not restricted to adjacent tokens.")


# D0004: Avoid claiming different languages require
# different tokenization algorithms

fix("D0004", 9,
    "They could have different vocabularies or tokenization "
    "algorithms, but they could also share a multilingual tokenizer.")


# D0005: Avoid unsupported tokenizer-specific decompositions

fix("D0005", 6,
    "Could two tokenizers with different vocabularies "
    "produce different numbers of tokens for the same word? Why?")

fix("D0005", 7,
    "Yes. One vocabulary might contain the entire word, "
    "while another might require several subword tokens.")


# D0008: Account for unknown-token fallback

fix("D0008", 6,
    "Subword tokenizers can often represent unfamiliar words "
    "using smaller vocabulary units. If that is impossible, "
    "some tokenizers use an unknown token or byte-level fallback.")

fix("D0008", 8,
    "If a word is absent from the vocabulary but can be "
    "constructed from known subwords, must it be discarded?")

fix("D0008", 9,
    "No. It can be represented using those known subwords. "
    "The entire word does not need to be in the vocabulary.")


# D0009: Token IDs do not inherently indicate frequency

fix("D0009", 4,
    "Consider token IDs as indices into a vocabulary. "
    "Does the numerical distance between two indices "
    "necessarily tell us anything about meaning?")

fix("D0009", 5,
    "No, the indices could be assigned in different ways.")

fix("D0009", 6,
    "Exactly. Token IDs identify vocabulary entries. "
    "Their values do not inherently encode meaning or frequency.")

fix("D0009", 8,
    "If two tokens have IDs 42 and 133, can you determine "
    "their semantic similarity or frequency from those IDs alone?",
    action="VERIFY")

fix("D0009", 9,
    "No. Both are simply vocabulary indices.")


# D0010: Embedding similarity is not guaranteed

fix("D0010", 9,
    "Their embeddings might be similar if the model learned "
    "related representations, but their token IDs do not "
    "guarantee this.")


# D0055: Correct numerical and normalization examples

fix("D0055", 7,
    "For logits [2, 1, 0], softmax produces approximately "
    "[0.665, 0.245, 0.090]. Layer normalization instead "
    "centers and scales the features.")

fix("D0055", 9,
    "Softmax produces approximately [0.245, 0.665, 0.090]. "
    "Layer normalization produces approximately "
    "[0, 1.225, -1.225] before its learned scale and shift, "
    "ignoring the small numerical stabilization constant.")


# D0065: Distinguish tokens from individual characters

fix("D0065", 4,
    "Imagine a sequence consisting of three tokens: A, B and C. "
    "How could the prediction of C depend on previously "
    "generated tokens?")

fix("D0065", 5,
    "The model would need to use A and B as context.")

fix("D0065", 6,
    "Exactly. Autoregressive generation predicts one token "
    "at a time, conditioning on the available prefix.")


# D0067: Distinguish parallel processing of a known
# sequence from sequential autoregressive generation

fix("D0067", 10,
    "Can a Transformer process positions in a known input "
    "sequence in parallel while still generating new tokens "
    "sequentially?",
    action="VERIFY")

fix("D0067", 11,
    "Yes. Processing a known sequence can be parallelized, "
    "but autoregressive generation predicts new tokens sequentially.")


(DATA_DIR / "cleaned_pilot.json").write_text(
    json.dumps(dataset, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

(DATA_DIR / "correction_log.json").write_text(
    json.dumps(corrections, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Total dialogues:", len(dataset))
print("Total corrections:", len(corrections))