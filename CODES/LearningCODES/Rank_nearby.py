import numpy as np

embeddings = {
    "laptop": np.array([1.0, 0.2]),
    "notebook": np.array([0.9, 0.3]),
    "banana": np.array([0.1, 1.0]),
}


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


query_word = "laptop"
query_vector = embeddings[query_word]

scores = {
    word: cosine_similarity(query_vector, vector)
    for word, vector in embeddings.items()
    if word != query_word
}

ranked_words = sorted(scores, key=scores.get, reverse=True)

for word in ranked_words:
    print(f"{word}: {scores[word]:.3f}")