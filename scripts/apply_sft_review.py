import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data/processed"
OUTPUT_DIR = ROOT / "data/processed_sft_reviewed"

CORRECTIONS = [{'split': 'train',
  'dialogue_id': 'D0012',
  'message_index': 4,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Embedding dimensions are distributed, not individual semantic properties.',
  'old_content': 'The token ID is only an index into a lookup table. The actual embedding is a '
                 'vector—say, 300 numbers—that the model trains. Each number in that vector '
                 'captures some property of the word. Think of it like a coordinate in a '
                 'high‑dimensional space. Do you see how this differs from just a single '
                 'index?',
  'new_content': 'The token ID is only an index into a lookup table. The actual embedding is a '
                 'learned numerical vector, perhaps with 300 components, whose dimensions '
                 'collectively represent information about the token. Think of it as a '
                 'coordinate in a high-dimensional space. How does that differ from a single '
                 'index?'},
 {'split': 'train',
  'dialogue_id': 'D0013',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Avoid a lookup for an unspecified out-of-vocabulary token.',
  'old_content': 'Great! Suppose we have a new word token, "giraffe", that the model hasn’t '
                 'seen before. If we look up its embedding, what do you think the model will '
                 'do with that vector when predicting the next word?',
  'new_content': 'Suppose the vocabulary contains the token "giraffe" with a learned embedding '
                 'vector. How would the model use that vector when processing a new sentence?'},
 {'split': 'train',
  'dialogue_id': 'D0013',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Keep the resolved demonstration technically consistent.',
  'old_content': 'It would treat the vector like any other word’s vector, using it to compute '
                 'similarities and probabilities for the next word. The fact that it’s new '
                 'just means the model doesn’t know its context yet, but its vector still '
                 'influences predictions.',
  'new_content': 'It would look up the learned vector using the token ID, then use that vector '
                 'in the Transformer to build contextual representations and help predict the '
                 'next token.'},
 {'split': 'train',
  'dialogue_id': 'D0018',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Avoid absolute claims about interpretability.',
  'old_content': 'In practice, embeddings are learned so that dimensions are distributed '
                 'signals; no single dimension is dedicated to a single human-readable '
                 'attribute. Similar words often end up close because many dimensions shift '
                 'together. Does that make sense?',
  'new_content': 'In practice, embedding dimensions generally form distributed representations '
                 'rather than fixed human-readable attributes. Some individual dimensions may '
                 'correlate with interpretable features, but information is usually '
                 'represented across many dimensions. Does that make sense?'},
 {'split': 'train',
  'dialogue_id': 'D0018',
  'message_index': 8,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Avoid ruling out interpretable individual features.',
  'old_content': 'Exactly. Think of each dimension as a bit of the overall picture; many bits '
                 "together encode the semantics. You can't isolate a single dimension and say "
                 'it\'s "mammal". The model learns patterns across all dimensions. Do you see '
                 'how that changes your earlier claim?',
  'new_content': 'Think of each dimension as part of the overall picture. Many dimensions '
                 'together encode information about tokens. A dimension may correlate with a '
                 'feature, but there is generally no fixed mapping from dimensions to labels '
                 'like "mammal". Do you see how that changes your earlier claim?'},
 {'split': 'train',
  'dialogue_id': 'D0018',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': "Keep the student's resolved summary consistent.",
  'old_content': "Yes, I understand that a dimension can't be interpreted on its own; they "
                 'work together.',
  'new_content': 'Yes. Dimensions work together, and we should not assume that each dimension '
                 'has a fixed human-readable interpretation.'},
 {'split': 'train',
  'dialogue_id': 'D0018',
  'message_index': 11,
  'role': 'user',
  'action': None,
  'reason': 'Similarity is not guaranteed.',
  'old_content': 'They should be close to each other, because they share many features, even '
                 "though the embeddings themselves aren't interpretable one dimension at a "
                 'time.',
  'new_content': 'They might be close in the learned vector space because both are fruits, but '
                 'that is not guaranteed. Their dimensions need not correspond to separately '
                 'labelled features.'},
 {'split': 'train',
  'dialogue_id': 'D0019',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Qualify the distributed-representation claim.',
  'old_content': 'Exactly. In most learned embeddings, each dimension is part of a distributed '
                 'representation. They capture statistical regularities, but no single '
                 'dimension has a fixed human-readable meaning. The meaning emerges only when '
                 'you look at patterns across many dimensions.',
  'new_content': 'Exactly. In most learned embeddings, dimensions form a distributed '
                 'representation. They capture statistical regularities, but individual '
                 'dimensions generally do not have fixed human-readable meanings. Information '
                 'can be represented across many dimensions.'},
 {'split': 'train',
  'dialogue_id': 'D0019',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Word-vector analogies depend on the embedding model and are not universal.',
  'old_content': 'Suppose we have an embedding vector for “king” and one for “queen.” If we '
                 'subtract the vector for “man” from “king” and add “woman,” what kind of '
                 'result might we expect?',
  'new_content': 'Suppose two embeddings for "king" and "queen" share many properties. Does '
                 'that guarantee that one specific dimension represents gender?'},
 {'split': 'train',
  'dialogue_id': 'D0019',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Align verification answer with the target misconception.',
  'old_content': 'It would give us a vector close to the embedding of “queen,” because the '
                 'operation captures the gender transformation across the distributed '
                 'dimensions.',
  'new_content': 'No. A relationship may be represented across many dimensions, and a single '
                 'dimension does not have to correspond to gender.'},
 {'split': 'train',
  'dialogue_id': 'D0020',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Avoid guaranteeing embedding distances or invented usage patterns.',
  'old_content': 'Exactly. Embeddings capture usage patterns. Similarity indicates '
                 'relatedness—"cat" and "feline" will be close, but not identical, because '
                 '"cat" might appear with "pet" while "feline" appears with "wild" or '
                 '"predator". Thus, similarity signals a relationship but not perfect '
                 'equivalence.',
  'new_content': 'Exactly. Embeddings reflect learned usage patterns. Similar vectors may '
                 'indicate related meanings or contexts, but they do not guarantee that the '
                 'tokens are interchangeable or have identical meanings.'},
 {'split': 'train',
  'dialogue_id': 'D0020',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Distinguish token embeddings from contextual representations.',
  'old_content': 'If we had embeddings for "apple" (the fruit) and "apple" (the company), '
                 'would you say their similarity guarantees they share the same meaning?',
  'new_content': 'Suppose the same token "apple" occurs in a sentence about fruit and a '
                 'sentence about a company. Could its initial token embedding be identical '
                 'even though its contextual meanings differ?'},
 {'split': 'train',
  'dialogue_id': 'D0020',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'A fixed token ID has the same initial lookup vector.',
  'old_content': 'No, they would likely be close because of shared words like "apple", but '
                 'they wouldn’t be identical because their contexts differ.',
  'new_content': 'Yes. The same token ID can have the same initial embedding in both '
                 'sentences, but its contextual representations may differ as the Transformer '
                 'processes each context.'},
 {'split': 'train',
  'dialogue_id': 'D0021',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Avoid asserting shared contexts for distinct senses.',
  'old_content': 'Consider the words "apple" (the fruit) and "Apple" (the company). They often '
                 'appear in similar contexts like "technology" or "product." What might their '
                 'embedding similarity suggest, and would you consider them semantically '
                 'identical?',
  'new_content': 'Suppose two contextual representations of "apple", one referring to fruit '
                 'and the other to a company, have high cosine similarity. Would that '
                 'guarantee identical meanings?'},
 {'split': 'train',
  'dialogue_id': 'D0021',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Do not treat similarity as a guarantee.',
  'old_content': 'Their vectors would probably be close because of shared contexts, but they '
                 'definitely aren’t the same meaning—one is a fruit, the other a brand.',
  'new_content': 'No. High cosine similarity could reflect shared learned features, but it '
                 'would not establish that the two contextual meanings are identical.'},
 {'split': 'train',
  'dialogue_id': 'D0024',
  'message_index': 4,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Position affects contextual meaning without explicitly encoding lexical meaning.',
  'old_content': 'The positional encoding doesn’t change a word’s semantic meaning; it only '
                 'tells the model where that word sits in the sequence. Think of it as adding '
                 'a position tag like “first” or “tenth” to each word, without altering what '
                 'the word itself means.',
  'new_content': 'Positional information represents where a token occurs or how it relates to '
                 'other positions, rather than directly assigning its lexical meaning. It '
                 'helps the model interpret the same tokens in different orders.'},
 {'split': 'train',
  'dialogue_id': 'D0024',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Distinguish one implementation from all position mechanisms.',
  'old_content': 'Exactly. In practice, we might use a sine‑cosine function to generate a '
                 'vector that uniquely identifies each position. When the model processes the '
                 'sequence, it adds this vector to the word embedding so that the attention '
                 'mechanism knows the relative positions.',
  'new_content': 'In one common approach, sine and cosine functions generate a '
                 'position-dependent vector that is added to each token embedding. Other '
                 'approaches supply positional information directly in attention. Both help '
                 'the model use sequence order.'},
 {'split': 'train',
  'dialogue_id': 'D0025',
  'message_index': 2,
  'role': 'assistant',
  'action': 'PROBE',
  'reason': 'Do not assume all positional mechanisms add vectors.',
  'old_content': "That's an interesting thought. How might a positional encoding encode "
                 'meaning if it’s just a vector added to each word?',
  'new_content': "That's an interesting thought. If the same token occurs at two different "
                 'positions, what information changes even though its token ID stays the '
                 'same?'},
 {'split': 'train',
  'dialogue_id': 'D0025',
  'message_index': 4,
  'role': 'assistant',
  'action': 'HINT',
  'reason': 'Word order can change sentence meaning.',
  'old_content': 'Think about what changes when you reorder words in a sentence. What would '
                 'stay the same if the meaning stayed constant but the order changed?',
  'new_content': 'Think about reordering the same words in a sentence. The token identities '
                 'may stay the same, but what changes about their positions?'},
 {'split': 'train',
  'dialogue_id': 'D0025',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Position information can influence contextual meaning.',
  'old_content': 'Exactly. Positional encoding doesn’t add semantic meaning; it injects '
                 'information about each token’s position or its relative order, so the model '
                 'can distinguish “cat sat on the mat” from “mat on the sat cat.”',
  'new_content': 'Exactly. Positional information identifies positions or relative order '
                 "rather than explicitly encoding a token's lexical meaning. It helps the "
                 'model distinguish different orders of the same tokens, which can change the '
                 'meaning of a sentence.'},
 {'split': 'train',
  'dialogue_id': 'D0026',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Sinusoidal vectors depend on scheme and dimension.',
  'old_content': 'For sinusoidal, position 3 would get a deterministic vector calculated with '
                 'sine and cosine at different frequencies, so every model gets the same '
                 'vector for position 3. In a learned embedding, position 3 would have a '
                 'trainable vector that could change during training, so its value might be '
                 'different depending on the data and training dynamics. The learned one is '
                 'not fixed across models.',
  'new_content': 'With a fixed sinusoidal scheme and embedding dimension, position 3 gets a '
                 'deterministic vector. With a learned position embedding, it gets a trainable '
                 'vector that can change during training and differ between models.'},
 {'split': 'train',
  'dialogue_id': 'D0027',
  'message_index': 8,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Relative mechanisms can augment rather than replace absolute ones.',
  'old_content': 'Right. Learned embeddings let the model discover useful patterns, while '
                 'rotary encodes relative shifts efficiently. Relative positional encodings '
                 'replace absolute positions with pairwise distances. So, Transformers can use '
                 'any of these. Can you think of a scenario where learned might outperform '
                 'sinusoidal?',
  'new_content': 'Right. Learned positional embeddings are trainable. Rotary positional '
                 'embeddings rotate queries and keys so their dot products depend on relative '
                 'positions. Other relative-position methods supply pairwise position '
                 'information through attention scores or representations. Can you think of a '
                 'scenario where learned embeddings might be useful?'},
 {'split': 'train',
  'dialogue_id': 'D0028',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Do not generalize additive position embeddings to RoPE and other schemes.',
  'old_content': 'In transformers, tokenization happens first—each word or subword becomes an '
                 'ID. Then, once we have a sequence of token IDs, we embed them into vectors. '
                 'Positional encoding is added to those token embeddings, not to raw text. The '
                 'model then uses these enriched vectors in attention calculations. So '
                 'positions are attached after tokenization, during embedding, not before. '
                 'This ensures every token knows its place in the sequence. Does that clarify '
                 'the order?',
  'new_content': 'Tokenization happens first, producing token IDs. The model looks up token '
                 'embeddings. Positional information is then incorporated into the model, '
                 'either by adding position vectors to embeddings or through attention '
                 'computations, as with rotary embeddings. It is not applied to raw text '
                 'before tokenization.'},
 {'split': 'train',
  'dialogue_id': 'D0028',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': "Specify token count rather than assuming a tokenizer's segmentation.",
  'old_content': 'Great! Let’s test this understanding. Suppose we have the sentence “The '
                 'quick brown fox.” If we tokenized it into subwords and then added positional '
                 'encoding, what would be the shape of the resulting tensor before it enters '
                 'the transformer layers?',
  'new_content': 'Suppose tokenization produces exactly four tokens and we add positional '
                 'vectors to their embeddings. Ignoring the batch dimension, what is the shape '
                 'of the resulting tensor before the Transformer layers?'},
 {'split': 'train',
  'dialogue_id': 'D0028',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Keep shape answer conditional.',
  'old_content': 'It would be a 2‑D tensor: the first dimension would be the sequence length, '
                 'and the second would be the embedding dimension—so something like (4, '
                 'd_model).',
  'new_content': 'It is a two-dimensional tensor of shape (4, d_model): one row per token and '
                 'one column per embedding dimension.'},
 {'split': 'train',
  'dialogue_id': 'D0032',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Clarify the mask and avoid implying all models are bidirectional.',
  'old_content': 'In self-attention, every token’s query vector attends to all other token '
                 'keys in the same sequence, not just the one before it. The attention mask '
                 'can restrict which tokens are considered, but by default all tokens can '
                 'influence each other. So "fox" can attend to any word in the sentence.',
  'new_content': "A token's query is compared with keys at permitted positions in the same "
                 'sequence, not just the immediately previous position. In unmasked '
                 'bidirectional attention, "fox" can attend to every position. In standard '
                 'causal attention it can attend to itself and earlier positions, but not '
                 'later ones.'},
 {'split': 'train',
  'dialogue_id': 'D0032',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Clarify query position and avoid confusing causal and masked-language-model '
            'objectives.',
  'old_content': 'Suppose we have a masked language model where the mask blocks tokens after '
                 'the current one. If we are predicting the word at position 4 in the '
                 'sequence, which positions can it attend to?',
  'new_content': 'Suppose a standard causal self-attention layer processes the token at '
                 'position 4 in a known sequence. Which positions can that query attend to?'},
 {'split': 'train',
  'dialogue_id': 'D0032',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Include own position in the resolved verification answer.',
  'old_content': 'It could attend to positions 1, 2, and 3, but not 5 or later ones.',
  'new_content': 'Positions 1, 2, 3 and 4 are accessible; positions 5 and later are masked.'},
 {'split': 'train',
  'dialogue_id': 'D0033',
  'message_index': 8,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Repair malformed notation and distinguish scores, normalization, and aggregation.',
  'old_content': 'Right. We usually have (W_Q), (W_K), and (W_V) matrices that map the input '
                 'embedding (x) into (q=W_Qx), (k=W_Kx), and (v=W_Vx). The attention weights '
                 'come from (\text{softmax}(qk^T/sqrt{d})), then we multiply by (v).',
  'new_content': 'We learn separate projection matrices W_Q, W_K and W_V. With token '
                 'representations stored as rows of X, we compute Q = X W_Q, K = X W_K and V = '
                 'X W_V. Scaled dot-product attention is softmax(Q K^T / sqrt(d_k) + mask) V, '
                 'where softmax acts across key positions and d_k is the key dimension.'},
 {'split': 'train',
  'dialogue_id': 'D0035',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Softmax uses scaled scores across keys, with masking where applicable.',
  'old_content': 'Exactly. For each token, we compute a query vector and a set of key vectors '
                 '(one per token). The attention weight for token i attending to token j is '
                 'the softmax of the dot product of query_i with key_j. Because the key and '
                 'query depend on the current input representations, the weights vary with '
                 'each input.',
  'new_content': 'Exactly. For each query, scaled dot products with the keys produce attention '
                 'scores. After applying any mask, softmax normalizes the scores across key '
                 'positions into weights. Because the queries and keys depend on the current '
                 'input, the attention weights can change with the input even when the learned '
                 'projection matrices stay fixed.'},
 {'split': 'train',
  'dialogue_id': 'D0043',
  'message_index': 2,
  'role': 'assistant',
  'action': 'PROBE',
  'reason': 'Avoid suggesting that parallel execution necessarily yields linear speedup.',
  'old_content': 'What do you think would happen to the overall computation time if you had, '
                 'say, 8 heads and they ran sequentially instead of together?',
  'new_content': 'If eight independent heads run one after another rather than in parallel, '
                 'what might happen to the elapsed computation time?'},
 {'split': 'train',
  'dialogue_id': 'D0043',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Batched computation changes scheduling, not necessarily arithmetic count.',
  'old_content': 'Great! Now, suppose we have a transformer with 4 heads, and the input '
                 'sequence length is 10. If we were to process the heads sequentially, how '
                 'many matrix multiplications would you perform in total, compared to the '
                 'parallel approach?',
  'new_content': 'Suppose four independent heads process a sequence. Does batching their '
                 'computation into a parallel operation eliminate the per-head arithmetic, or '
                 'mainly change how the operations are scheduled and executed?'},
 {'split': 'train',
  'dialogue_id': 'D0043',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Correct misleading resolved verification claim.',
  'old_content': "Sequentially I'd do 4 sets of multiplications—one for each head—so 4 times "
                 "as many. In the parallel approach, it's just one big multiplication that "
                 'covers all heads, so only one set of multiplications.',
  'new_content': 'The per-head arithmetic is still needed. Batching can execute computations '
                 'together and improve hardware utilization, but it does not automatically '
                 'reduce the arithmetic by a factor of four.'},
 {'split': 'train',
  'dialogue_id': 'D0044',
  'message_index': 4,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Correct the missing scaled softmax and distinct projected head representations.',
  'old_content': 'In a transformer layer, each head independently computes Q·Kᵀ·V using the '
                 'same input embeddings. All heads receive the same query, key, and value '
                 'matrices, and they perform their dot‑products and softmax in parallel. Only '
                 'after all heads produce their outputs do we concatenate and project them '
                 'together.',
  'new_content': 'Each head independently computes scaled dot-product attention using its own '
                 'projected queries, keys and values from the shared input. The operation is '
                 'softmax(Q K^T / sqrt(d_k) + mask) V. Heads can be computed in parallel '
                 "because they do not require one another's outputs. Their outputs are then "
                 'concatenated and projected together.'},
 {'split': 'train',
  'dialogue_id': 'D0044',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Parallel speedup depends on available resources.',
  'old_content': 'If we run them sequentially, the time would be roughly three times the time '
                 'of a single head. Running them in parallel would keep the time similar to '
                 'one head.',
  'new_content': 'With sufficient parallel hardware, executing the heads together might reduce '
                 'elapsed time compared with sequential execution. The actual speedup depends '
                 'on the implementation and hardware.'},
 {'split': 'train',
  'dialogue_id': 'D0045',
  'message_index': 4,
  'role': 'assistant',
  'action': 'HINT',
  'reason': 'Reduce full-answer leakage during HINT.',
  'old_content': 'Remember that each head operates on the same token representations but with '
                 'different linear projections. They all look at the whole sequence, not split '
                 'it. What would happen if each head focused on a different word?',
  'new_content': 'Imagine the same sequence of token vectors entering several branches of the '
                 'network. If each branch applies a different projection, how might its view '
                 'of the token relationships differ?'},
 {'split': 'train',
  'dialogue_id': 'D0045',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Qualify accessible positions and distinguish projections.',
  'old_content': 'Exactly. In practice, each head projects the same query, key, and value '
                 'matrices into a sub‑space, then computes attention over the entire sequence. '
                 'This allows heads to specialize on different patterns—like syntax or '
                 'semantics—while all still see the whole sentence.',
  'new_content': 'Each head uses projected queries, keys and values derived from the same '
                 'input sequence. The heads can emphasize different relationships over '
                 'positions permitted by the attention mask; they are not assigned separate '
                 'sentences or fixed chunks of words.'},
 {'split': 'train',
  'dialogue_id': 'D0045',
  'message_index': 7,
  'role': 'user',
  'action': None,
  'reason': "Preserve the mask qualification in the student's follow-up.",
  'old_content': 'So all heads see all words, but they highlight different aspects?',
  'new_content': 'So the heads use the same input sequence and can emphasize different '
                 'relationships among the positions they are allowed to attend to?'},
 {'split': 'train',
  'dialogue_id': 'D0045',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Preserve the mask qualification in the resolved example.',
  'old_content': 'Head one might focus on the verb and its argument, like "eats" and "apple", '
                 'while head two might focus on the subject "She" and the object "apple". Both '
                 'heads still consider all words, but each extracts a different relationship.',
  'new_content': 'With bidirectional attention, one head might emphasize a verb and its '
                 'argument, while another might emphasize a subject-verb relationship. Both '
                 'heads process the same sequence, with access governed by the attention '
                 'mask.'},
 {'split': 'train',
  'dialogue_id': 'D0056',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Correct numerical verification for softmax and layer normalization.',
  'old_content': 'Layer norm would centre and scale the numbers, maybe giving something like '
                 '[−1, 1, 0] after normalising, but still real numbers. Softmax would take '
                 'exponentials, so maybe [0.09, 0.90, 0.01] which add up to 1.',
  'new_content': 'Ignoring epsilon and learned scale and shift, layer normalization of [2, 8, '
                 '4] gives approximately [-1.069, 1.336, -0.267]. Softmax gives approximately '
                 '[0.0024, 0.9796, 0.0179], which sum to one up to rounding.'},
 {'split': 'train',
  'dialogue_id': 'D0057',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Weight sharing does not force identical representations.',
  'old_content': 'No, the shared group would learn similar features because they use the same '
                 'weights, while layers 7–12 could learn different features because they have '
                 'their own weights.',
  'new_content': 'Not necessarily. Layers 1-6 reuse the same parameters but can process '
                 'different hidden representations at each depth. Layers 7-12 have separate '
                 'parameters, giving them additional flexibility.'},
 {'split': 'train',
  'dialogue_id': 'D0058',
  'message_index': 4,
  'role': 'assistant',
  'action': 'HINT',
  'reason': 'Provide a clue without stating the entire answer.',
  'old_content': 'Think about how the model is trained: each layer has its own set of matrices '
                 'that are updated separately during back‑propagation.',
  'new_content': 'Imagine two layers with the same structure but independently initialized '
                 'matrices. What could happen to their matrices as gradients update them '
                 'during training?'},
 {'split': 'train',
  'dialogue_id': 'D0061',
  'message_index': 4,
  'role': 'assistant',
  'action': 'HINT',
  'reason': 'Use an unambiguous encoder-only task instead of generative summarization.',
  'old_content': 'Imagine a model that only needs to read a passage and produce a summary. '
                 'Does it need a decoder to do that?',
  'new_content': 'Imagine a model that reads a passage and predicts whether its sentiment is '
                 'positive or negative. Would it necessarily need an autoregressive decoder to '
                 'produce that label?'},
 {'split': 'train',
  'dialogue_id': 'D0061',
  'message_index': 5,
  'role': 'user',
  'action': None,
  'reason': 'Align the student answer with the revised hint.',
  'old_content': 'No, it can just read the passage and output the summary directly, so maybe '
                 'it doesn’t need a decoder.',
  'new_content': 'No, it could process the passage and use a classification head to produce '
                 "the label, so maybe it doesn't need a decoder."},
 {'split': 'train',
  'dialogue_id': 'D0063',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Bidirectional encoders can still use padding or other masks.',
  'old_content': 'Exactly. In a standard encoder, we use *bidirectional* attention—no masking '
                 'at all, because the encoder needs full context of the input sentence. The '
                 'decoder, however, is autoregressive: it must predict the next token based '
                 'only on previously generated tokens, so it uses a causal mask to block '
                 'future positions.',
  'new_content': 'A standard encoder uses bidirectional self-attention over permitted source '
                 'tokens, which does not require a causal mask. It may still use a padding '
                 'mask or other restrictions. An autoregressive decoder uses causal '
                 'self-attention over its target sequence to block future target positions.'},
 {'split': 'train',
  'dialogue_id': 'D0063',
  'message_index': 7,
  'role': 'user',
  'action': None,
  'reason': 'Keep student follow-up consistent with encoder masking.',
  'old_content': "So the decoder masks future tokens, but the encoder doesn't use a mask?",
  'new_content': 'So the decoder masks future target tokens, but the encoder normally does not '
                 'need a causal mask?'},
 {'split': 'train',
  'dialogue_id': 'D0063',
  'message_index': 8,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Clarify directional masking without denying possible padding masks.',
  'old_content': 'Right. Think of the encoder as a teacher reading a paragraph in full, while '
                 'the decoder is like a student writing a continuation one word at a time, '
                 "never peeking ahead. The encoder's self‑attention is bi‑directional; the "
                 "decoder's self‑attention is uni‑directional because of the mask.",
  'new_content': 'Right. Think of the encoder as reading the source paragraph in full and the '
                 'decoder as writing a continuation one token at a time without peeking ahead. '
                 "The encoder's self-attention is bidirectional over permitted source "
                 "positions; the decoder's target self-attention is causal."},
 {'split': 'train',
  'dialogue_id': 'D0063',
  'message_index': 11,
  'role': 'user',
  'action': None,
  'reason': 'Avoid asserting encoders use no mask.',
  'old_content': 'During translation, the decoder that generates French words would use the '
                 'causal mask so it only relies on previously generated French words and the '
                 'encoder’s representations. The encoder that reads the English sentence would '
                 'use no mask, looking at all English tokens.',
  'new_content': 'The decoder uses a causal mask over the target French sequence and may '
                 'access encoder outputs through cross-attention. The encoder can use '
                 'bidirectional self-attention over valid English source tokens, though it may '
                 'still mask padding.'},
 {'split': 'train',
  'dialogue_id': 'D0064',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': "Correct the student's reversed reasoning and qualify encoder masks.",
  'old_content': 'Exactly. Encoders are bidirectional—they can attend to all positions, past '
                 'and future, because the entire input is available during training. Decoders, '
                 'however, generate tokens step‑by‑step and must not peek ahead. That’s why '
                 'they use a causal (masked) self‑attention that blocks future positions.',
  'new_content': 'The encoder and decoder have different requirements. A standard encoder can '
                 'use both earlier and later source context because the source sequence is '
                 'available, subject to any masks such as padding. An autoregressive decoder '
                 'must not use future target tokens, so its self-attention uses a causal '
                 'mask.'},
 {'split': 'train',
  'dialogue_id': 'D0064',
  'message_index': 7,
  'role': 'user',
  'action': None,
  'reason': 'Keep the distinction between causal and other masks.',
  'old_content': 'So the masks are different: encoder has no mask, decoder has a causal mask.',
  'new_content': 'So the encoder normally does not need a causal mask, whereas the '
                 'autoregressive decoder does?'},
 {'split': 'train',
  'dialogue_id': 'D0064',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'A decoder often has a start token as well as encoder context.',
  'old_content': 'The encoder can attend to all English words in the source sentence. The '
                 'decoder, when predicting the first French word, can only attend to '
                 'previously generated French tokens—none yet—plus the encoder outputs via '
                 'cross‑attention. It can’t look at any future French words because that would '
                 'violate causality.',
  'new_content': 'The encoder can attend bidirectionally to valid English source tokens. To '
                 'predict the first French token, the decoder uses the available target '
                 'prefix, typically a start token, and encoder outputs through '
                 'cross-attention. It cannot attend to future French target tokens.'},
 {'split': 'train',
  'dialogue_id': 'D0073',
  'message_index': 4,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Embedding vectors may be initialized and trained rather than necessarily '
            'pretrained.',
  'old_content': 'Actually, tokenization’s job is to split the text into manageable '
                 'pieces—words, subwords, or characters—and then assign each piece a unique '
                 'ID. Those IDs are just numbers. The transformation from numbers to vectors '
                 'is done by a separate component called an embedding layer, which looks up a '
                 'pre‑trained vector for each ID. Think of tokenization as labeling the '
                 'pieces, and embedding as assigning meaning to those labels.',
  'new_content': 'Tokenization splits text into units and maps them to vocabulary IDs. Those '
                 'IDs are integers, not semantic vectors. A separate embedding layer uses each '
                 'ID to look up a vector in its learned embedding table.'},
 {'split': 'train',
  'dialogue_id': 'D0074',
  'message_index': 2,
  'role': 'assistant',
  'action': 'PROBE',
  'reason': "Do not affirm the student's misconception while probing.",
  'old_content': 'Interesting! So in tokenization you end up directly with vectors that '
                 'represent meaning, right?',
  'new_content': 'Are you saying that tokenization itself produces a learned vector before an '
                 'embedding layer processes the input?'},
 {'split': 'train',
  'dialogue_id': 'D0081',
  'message_index': 4,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Remove unnecessary uncertainty about a specific architecture and keep the general '
            'concept.',
  'old_content': "That paper did introduce sinusoidal encoding, but it wasn't the only option. "
                 'Modern models can learn position embeddings, use rotary or relative '
                 'encodings, or even combine methods. For example, GPT-2 learns a positional '
                 'embedding table, while RoBERTa sometimes adds learned positions. Does that '
                 'help clarify?',
  'new_content': 'The original Transformer paper used sinusoidal positional encodings, but '
                 'that is only one design choice. Modern Transformers can use learned position '
                 'embeddings, rotary embeddings or other relative-position methods. Does that '
                 'help clarify?'},
 {'split': 'train',
  'dialogue_id': 'D0083',
  'message_index': 4,
  'role': 'assistant',
  'action': 'HINT',
  'reason': 'Avoid giving away the whole answer in the HINT.',
  'old_content': 'Consider how the attention mask works. If we use a causal mask, the model is '
                 'allowed to attend to any token that comes before the current position, not '
                 'just the immediate one. Think about the position of "dog" relative to the '
                 'beginning of the sentence.',
  'new_content': 'Picture a mask as a set of allowed and blocked connections. If the word '
                 '"dog" needs context about "fox", what would have to be true of the '
                 'connection between their positions?'},
 {'split': 'train',
  'dialogue_id': 'D0083',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'State full standard causal mask rule while preserving partial outcome.',
  'old_content': 'Exactly, self-attention can attend to all previous tokens, as long as the '
                 'mask allows it. The mask prevents attention to future tokens, but there’s no '
                 'restriction on how far back it can look.',
  'new_content': 'In standard full causal self-attention, each token can attend to itself and '
                 'all earlier positions, not future positions. Other attention masks can '
                 'restrict access further. Attention weights are computed from the '
                 'input-dependent queries and keys, rather than determined simply by '
                 'distance.'},
 {'split': 'validation',
  'dialogue_id': 'D0016',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Distinguish the transformations and residuals of separate sublayers.',
  'old_content': 'Exactly, the linear projections (Wq, Wk, Wv) map the original embedding into '
                 'query, key, and value spaces. The attention scores weight the value vectors, '
                 'producing a new vector for the token. After that, a feed‑forward network and '
                 'a residual connection add the transformed vector back to the original '
                 'embedding, but the result is a *different* vector because of the nonlinear '
                 'transformations.',
  'new_content': 'The attention sublayer projects the current hidden representations into '
                 'queries, keys and values, then combines permitted value vectors using '
                 'attention weights. Residual connections add sublayer outputs to their '
                 'inputs, and feed-forward networks further transform the representations. '
                 'Normalization is also applied according to the architecture. The result is '
                 'generally different from the initial embedding.'},
 {'split': 'validation',
  'dialogue_id': 'D0017',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Self-attention may also attend to the current token.',
  'old_content': 'Exactly. The attention weights combine information from other tokens and '
                 'produce a new vector for “cat.” That new vector is the token’s contextual '
                 'representation for that layer. Subsequent layers repeat this process, '
                 'refining the vector further.',
  'new_content': 'Exactly. Attention combines information from permitted positions, '
                 'potentially including the current token itself, and produces a contextual '
                 'update. Subsequent Transformer layers further transform that '
                 'representation.'},
 {'split': 'validation',
  'dialogue_id': 'D0022',
  'message_index': 4,
  'role': 'assistant',
  'action': 'HINT',
  'reason': 'Without position signals, content-only attention is permutation equivariant.',
  'old_content': 'Right, the context changes, but notice that attention alone doesn’t '
                 'inherently encode the fact that "cat" is before "sat". Imagine two tokens '
                 'that are identical except for their positions—how could the model tell them '
                 'apart?',
  'new_content': 'Consider unmasked self-attention with no positional information. If '
                 'identical token representations are reordered, what signal in the attention '
                 'calculation would tell the model their original order?'},
 {'split': 'validation',
  'dialogue_id': 'D0022',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Clarify permutation equivariance and scope; positional masks also supply '
            'structure.',
  'old_content': 'Exactly. Transformers need an extra mechanism to inject position '
                 'information—either positional embeddings added to token embeddings or rotary '
                 'embeddings that rotate the queries and keys. These give each token a unique '
                 'positional identity. Without them, self‑attention would treat permutations '
                 'of the sequence as indistinguishable.',
  'new_content': 'Transformers use positional information to distinguish order, for example '
                 'through position embeddings or rotary queries and keys. Content-only '
                 'self-attention with no position-dependent mask is permutation equivariant: '
                 'reordering input tokens reorders their outputs, without independently '
                 'encoding their sequence positions.'},
 {'split': 'validation',
  'dialogue_id': 'D0022',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Do not imply higher position values determine attention weights.',
  'old_content': 'Great! Suppose we have the sequence "a b c". If we apply a positional '
                 'encoding that adds [0,1,2] to the embeddings, can you predict which token '
                 'the model would consider first when computing attention for token "c"?',
  'new_content': 'Suppose unmasked self-attention receives the same token vectors in two '
                 'different orders without any positional information. Does the attention '
                 'formula itself know which token came first? What would positional '
                 'information add?'},
 {'split': 'validation',
  'dialogue_id': 'D0022',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Correct resolved verification answer.',
  'old_content': 'Since "c" has the highest positional value, the model would see it as coming '
                 'last, so it would attend more strongly to tokens with lower positions like '
                 '"a" and "b".',
  'new_content': 'No. It can compare token content, but has no independent position signal. '
                 'Adding positional information lets the model use sequence order without '
                 'forcing a particular attention weight.'},
 {'split': 'validation',
  'dialogue_id': 'D0023',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Specify the absence of a position-dependent mask.',
  'old_content': "Suppose we have a two‑word sequence \\'dog\\' and \\'runs\\'. If we give "
                 'both words the same positional vector, can the model still tell which word '
                 'comes first?',
  'new_content': 'Suppose unmasked self-attention receives the tokens "dog" and "runs" with '
                 'identical positional vectors and no other position signal. Can attention '
                 'itself tell which token came first?'},
 {'split': 'validation',
  'dialogue_id': 'D0039',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Include the current token in causal attention.',
  'old_content': 'Yes, that’s the idea of a causal or autoregressive mask. In practice we set '
                 'the attention scores for future positions to a very negative number before '
                 'the softmax, effectively zeroing their influence. So the token at position 3 '
                 'only sees tokens 1 and 2. Does that change how you view the attention '
                 'mechanism?',
  'new_content': "Yes, that's the idea of a causal mask. In additive masking, future-position "
                 'attention logits are set to negative infinity before softmax, giving those '
                 'positions zero weight. A query at position 3 can attend to positions 1, 2 '
                 'and 3, but not later ones.'},
 {'split': 'validation',
  'dialogue_id': 'D0039',
  'message_index': 7,
  'role': 'user',
  'action': None,
  'reason': "Keep the student's follow-up consistent with the corrected explanation.",
  'old_content': 'I think so. It means that the token isn’t really looking at all positions, '
                 'just the past ones if we apply the mask.',
  'new_content': 'I think so. A token can look at itself and earlier positions when we apply a '
                 'standard causal mask, but not future positions.'},
 {'split': 'validation',
  'dialogue_id': 'D0039',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Fix incorrect position in three-token example.',
  'old_content': 'Let’s test this. Suppose we have the sequence "I love coding". If we look at '
                 'the word "coding" at position 4, which tokens can it attend to after '
                 'applying a causal mask?',
  'new_content': 'Suppose the three tokens are ["I", "love", "coding"]. If the query is at '
                 'position 3 ("coding"), which tokens can it attend to under a standard causal '
                 'mask?'},
 {'split': 'validation',
  'dialogue_id': 'D0039',
  'message_index': 9,
  'role': 'user',
  'action': None,
  'reason': 'Align the resolved answer with query position 3.',
  'old_content': 'It can attend to "I", "love", and itself, but not to any future tokens '
                 'because there are none beyond position 4.',
  'new_content': 'It can attend to "I", "love", and itself. There are no future tokens in this '
                 'three-token sequence.'},
 {'split': 'validation',
  'dialogue_id': 'D0040',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Remove contradictory wording about attending to all tokens.',
  'old_content': 'Exactly. To enforce that, we use a causal or masking mechanism that blocks '
                 'connections to future tokens during attention. So self‑attention can still '
                 'attend to all tokens, but the mask forces the model to ignore future ones.',
  'new_content': 'Exactly. A causal mask blocks connections from a query to future positions. '
                 'The token can attend to itself and earlier positions, but masked future '
                 'positions cannot contribute to its attention output.'},
 {'split': 'validation',
  'dialogue_id': 'D0040',
  'message_index': 7,
  'role': 'user',
  'action': None,
  'reason': 'Correct confusion between additive mask and resulting attention weights.',
  'old_content': 'Oh, so the attention calculation is the same but we just set the mask to '
                 'zero for future positions.',
  'new_content': 'Oh, so the future positions receive zero attention weight after masking and '
                 'softmax?'},
 {'split': 'validation',
  'dialogue_id': 'D0059',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Describe post-norm Transformer blocks as one common variant.',
  'old_content': 'Exactly! After the attention, a residual connection adds the input back to '
                 'the attention output. Then a layer normalization follows. Finally, a '
                 'feed‑forward network processes the result before another residual and '
                 'normalization. All together, they form a single Transformer block.',
  'new_content': 'Exactly. A typical Transformer block contains an attention sublayer and a '
                 'position-wise feed-forward sublayer, with residual connections and '
                 'normalization. In the original post-norm architecture, normalization follows '
                 'each residual addition. Pre-norm variants place normalization before the '
                 'sublayers.'},
 {'split': 'validation',
  'dialogue_id': 'D0060',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Avoid universal post-norm ordering and dimension expansion.',
  'old_content': 'After the attention sublayer, the block typically applies a residual '
                 'connection, then layer normalization, and finally a position‑wise '
                 'feed‑forward network before another residual and normalization. Each part '
                 'has a role: the residual helps gradients flow, normalization stabilizes '
                 'training, and the feed‑forward expands the representation. So the block '
                 'isn’t just attention.',
  'new_content': 'A typical Transformer block contains attention, a position-wise feed-forward '
                 'network, residual connections and normalization. Residual connections help '
                 'preserve information and support gradient flow, normalization helps '
                 "stabilize training, and the feed-forward network transforms each position's "
                 'features. The exact normalization order depends on the architecture.'},
 {'split': 'validation',
  'dialogue_id': 'D0067',
  'message_index': 4,
  'role': 'assistant',
  'action': 'HINT',
  'reason': 'Separate parallel computation from unrestricted access to future tokens.',
  'old_content': 'Think about how self‑attention allows the model to look at all positions at '
                 'once. What would happen if each token could access every other token without '
                 'waiting for a prior step?',
  'new_content': 'Think about how self-attention computes relationships between positions of '
                 'an already available input sequence. Does each position need to wait for a '
                 'recurrent hidden state from the preceding position?'},
 {'split': 'validation',
  'dialogue_id': 'D0067',
  'message_index': 6,
  'role': 'assistant',
  'action': 'EXPLAIN',
  'reason': 'Clarify that known-sequence processing is parallel with masks.',
  'old_content': 'Exactly. In a Transformer, each token generates queries, keys, and values '
                 'that are compared simultaneously. The attention mechanism aggregates '
                 'information from all tokens in parallel, so the hidden state for every '
                 'position is computed at the same time, not sequentially like an RNN. The '
                 'feed‑forward layers then transform these combined representations '
                 'independently for each token.',
  'new_content': 'Exactly. For an available input sequence, queries, keys and values can be '
                 'computed for its positions in parallel. Attention aggregates information '
                 'from permitted positions, and feed-forward layers transform each position '
                 'independently. Autoregressive generation of new tokens still proceeds '
                 'sequentially.'},
 {'split': 'validation',
  'dialogue_id': 'D0067',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Specify bidirectional context for a query attending to later words.',
  'old_content': 'Imagine we have the sentence "The cat sat on the mat." In a Transformer, can '
                 'you describe which steps would let the word "cat" gather context from "sat" '
                 'and "mat"?',
  'new_content': 'In a bidirectional Transformer encoder processing "The cat sat on the mat", '
                 'how can "cat" gather context from "sat" and "mat" without a recurrent '
                 'hidden-state transition?'},
 {'split': 'validation',
  'dialogue_id': 'D0068',
  'message_index': 4,
  'role': 'assistant',
  'action': 'HINT',
  'reason': 'Clarify known input and attention mask scope.',
  'old_content': 'Think about how transformers can look at all positions in the input at once. '
                 'What mechanism lets them weigh the importance of each word relative to every '
                 'other word?',
  'new_content': 'Think about how a Transformer processes the positions of an available input '
                 'sequence in parallel. What mechanism lets a position weigh information from '
                 'other permitted positions?'},
 {'split': 'validation',
  'dialogue_id': 'D0068',
  'message_index': 6,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Do not imply every token pair is accessible in every architecture.',
  'old_content': 'Exactly. Transformers rely on self‑attention to compute relationships '
                 "between all token pairs, and then use feed‑forward layers. There's no "
                 'recurrent hidden‑state transition that propagates over time steps.',
  'new_content': 'Exactly. Transformers use self-attention to compute relationships between '
                 'positions permitted by an attention mask, followed by feed-forward '
                 'operations. They do not depend on a recurrent hidden-state transition '
                 'between successive positions of a known input.'},
 {'split': 'validation',
  'dialogue_id': 'D0068',
  'message_index': 8,
  'role': 'assistant',
  'action': 'VERIFY',
  'reason': 'Specify bidirectional encoder for access to later tokens.',
  'old_content': 'Imagine we have the sentence “The cat sat on the mat.” How would a '
                 'transformer process this sentence to determine the relationship between '
                 '“cat” and “mat” without using a hidden state?',
  'new_content': 'Imagine a bidirectional Transformer encoder processing "The cat sat on the '
                 'mat." How could it capture a relationship between "cat" and "mat" without a '
                 'recurrent hidden state?'},
 {'split': 'validation',
  'dialogue_id': 'D0078',
  'message_index': 8,
  'role': 'assistant',
  'action': 'CORRECT',
  'reason': 'Qualify contextual representation by available context and mask.',
  'old_content': 'The embedding you get from the embedding matrix is just the starting point. '
                 'As the token moves through each Transformer layer, self‑attention and '
                 'feed‑forward operations modify it. The output after each layer is a '
                 '*contextualized* representation that depends on the entire sequence, not '
                 'just the original embedding. Think of the initial vector as a seed that gets '
                 'watered and shaped by the layers. Do you see how the same token could end up '
                 'with a different vector later?',
  'new_content': 'The embedding lookup gives a starting vector. Self-attention and '
                 'feed-forward operations transform the hidden representation as it moves '
                 'through the layers. Context from positions permitted by the attention mask '
                 'can influence the result. How could the same token end up with different '
                 'representations in different contexts?'}]

def main():
    splits = {
        split: json.loads((INPUT_DIR / f"{split}.json").read_text(encoding="utf-8-sig"))
        for split in ("train", "validation")
    }
    index = {
        (split, d["dialogue_id"]): d
        for split, dialogues in splits.items()
        for d in dialogues
    }
    if len(index) != sum(map(len, splits.values())):
        raise ValueError("Duplicate dialogue IDs within a split.")
    # Validate every patch before writing any output.
    for edit in CORRECTIONS:
        dialogue = index[(edit["split"], edit["dialogue_id"])]
        message = dialogue["messages"][edit["message_index"]]
        if (message["content"] != edit["old_content"]
                or message["role"] != edit["role"]
                or message.get("action") != edit["action"]):
            raise ValueError(
                f"Source mismatch: {edit['dialogue_id']} message {edit['message_index']}. "
                "Check that the original split matches the reviewed version."
            )
    for edit in CORRECTIONS:
        index[(edit["split"], edit["dialogue_id"])]["messages"][edit["message_index"]]["content"] = edit["new_content"]

    groups = {
        split: {d["misconception_id"] for d in dialogues}
        for split, dialogues in splits.items()
    }
    if groups["train"] & groups["validation"]:
        raise ValueError("Misconception overlap between training and validation.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, dialogues in splits.items():
        output = OUTPUT_DIR / f"{split}.json"
        output.write_text(json.dumps(dialogues, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        counts = Counter(e["role"] for e in CORRECTIONS if e["split"] == split)
        print(f"{split.upper()}: {len(dialogues)} dialogues; "
              f"{sum(counts.values())} edited messages "
              f"({counts['assistant']} tutor, {counts['user']} student)")
    log = OUTPUT_DIR / "semantic_correction_log.json"
    log.write_text(json.dumps(CORRECTIONS, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Total edits: {len(CORRECTIONS)}")
    print("Misconception overlap: 0")
    print(f"Saved reviewed splits and correction log to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
