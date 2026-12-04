
# SimpleRNN Architectures with Word2Vec Embeddings

## 1. Objective

Integrate pre-trained Word2Vec embedding matrices into SimpleRNN
architectures to perform four-class news classification.

Two architectures are implemented:

- CBOW + SimpleRNN
- Skip-Gram + SimpleRNN

## 2. CBOW + SimpleRNN

Architecture:

1. Input: padded sequences of word indices.
2. Embedding: pre-trained CBOW embedding matrix.
3. SimpleRNN: 128 recurrent units with tanh activation.
4. Dense: 4 output neurons with softmax activation.

Embedding configuration:

- Vocabulary size: 61478
- Embedding dimension: 100
- Trainable: False
- Mask zero: True

## 3. Skip-Gram + SimpleRNN

Architecture:

1. Input: padded sequences of word indices.
2. Embedding: pre-trained Skip-Gram embedding matrix.
3. SimpleRNN: 128 recurrent units with tanh activation.
4. Dense: 4 output neurons with softmax activation.

Embedding configuration:

- Vocabulary size: 61478
- Embedding dimension: 100
- Trainable: False
- Mask zero: True

## 4. Compilation Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Sparse Categorical Crossentropy |
| Metric | Accuracy |
| Output classes | 4 |

## 5. Architecture Comparison

Both models have identical architectures and hyperparameters.

The only difference is the embedding matrix:

- CBOW predicts a target word using its surrounding context.
- Skip-Gram predicts surrounding context words using a target word.

This allows us to compare the two pre-trained word representations
while keeping the classification architecture identical.

## 6. Model Output

Both models produce an output tensor with shape:

(None, 4)

Each output represents the predicted probabilities for one of
the four news categories.

## 7. Saved Models

- simple_rnn_cbow.keras
- simple_rnn_skipgram.keras
