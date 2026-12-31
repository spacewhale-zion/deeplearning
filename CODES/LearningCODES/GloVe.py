from collections import Counter

import numpy as np


sentences = [
    "machine learning".split(),
    "machine learning".split(),
    "deep learning".split(),
]

vocab = list(dict.fromkeys(word for sentence in sentences for word in sentence))
word_to_id = {word: index for index, word in enumerate(vocab)}

window_size = 1
cooccurrences = Counter()

for sentence in sentences:
    ids = [word_to_id[word] for word in sentence]

    for position, center_id in enumerate(ids):
        start = max(0, position - window_size)
        stop = min(len(ids), position + window_size + 1)

        for neighbor_position in range(start, stop):
            distance = abs(position - neighbor_position)
            if distance > 0:
                context_id = ids[neighbor_position]
                cooccurrences[center_id, context_id] += 1.0 / distance

examples = list(cooccurrences.items())

rng = np.random.default_rng(42)
shape = (len(vocab), 2)
W = rng.normal(0, 0.1, size=shape)
C = rng.normal(0, 0.1, size=shape)
center_bias = np.zeros(len(vocab))
context_bias = np.zeros(len(vocab))

learning_rate = 0.05
x_max = 2.0
alpha = 0.75

for epoch in range(100):
    total_loss = 0.0

    for example_index in rng.permutation(len(examples)):
        (i, j), count = examples[example_index]
        weight = min(1.0, (count / x_max) ** alpha)

        score = W[i] @ C[j] + center_bias[i] + context_bias[j]
        error = score - np.log(count)
        total_loss += weight * error**2

        grad_score = 2.0 * weight * error
        grad_center = grad_score * C[j]
        grad_context = grad_score * W[i]

        W[i] -= learning_rate * grad_center
        C[j] -= learning_rate * grad_context
        center_bias[i] -= learning_rate * grad_score
        context_bias[j] -= learning_rate * grad_score

    if epoch in (0, 9, 49, 99):
        print(f"Epoch {epoch + 1:3d} | mean loss: {total_loss / len(examples):.6f}")

print("\nObserved pairs")
for (i, j), count in examples:
    score = W[i] @ C[j] + center_bias[i] + context_bias[j]
    print(f"{vocab[i]} → {vocab[j]} | target={np.log(count):.3f} | fitted={score:.3f}")

embeddings = W + C
print("\nEmbedding for machine:", embeddings[word_to_id["machine"]])