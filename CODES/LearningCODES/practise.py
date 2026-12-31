import numpy as np

hidden_states = np.array([
    [1.0,  0.0],  # I
    [2.0,  1.0],  # love
    [3.0,  2.0],  # Python
    [4.0, -3.0],  # padding
    [4.0, -3.0],  # padding
])

attention_mask = np.array([1, 1, 1, 0, 0])

# Shape (5,) becomes (5, 1), so one mask value applies to each row.
mask = attention_mask[:, None]
print(mask)
# Sum down the token axis to get one value per feature.
embedding = (hidden_states * mask).sum(axis=0) / attention_mask.sum()

print(hidden_states.mean(axis=0))  # [ 2.8 -0.6]
print(embedding)                  # [2. 1.]