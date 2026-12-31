import numpy as np


def negative_sampling_step(W_in, W_out, center_id, target_id,
                           negative_ids, learning_rate):
    candidate_ids = np.array([target_id, *negative_ids])

    labels = np.zeros(len(candidate_ids))
    labels[0] = 1.0

    center_vector = W_in[center_id]
    output_vectors = W_out[candidate_ids]

    scores = output_vectors @ center_vector

    # Stable sigmoid and binary cross-entropy from logits
    probabilities = np.exp(-np.logaddexp(0.0, -scores))
    signed_scores = (2.0 * labels - 1.0) * scores
    loss = np.logaddexp(0.0, -signed_scores).sum()

    grad_scores = probabilities - labels
    grad_center = output_vectors.T @ grad_scores
    grad_output = np.outer(grad_scores, center_vector)

    W_in[center_id] -= learning_rate * grad_center

    # Accumulate every contribution if a negative ID appears twice.
    np.add.at(W_out, candidate_ids, -learning_rate * grad_output)

    return float(loss)


# Vocabulary order: students, study, machine, learning, daily
W_in = np.zeros((5, 2))
W_in[2] = [0.0, 1.0]

W_out = np.zeros((5, 2))
W_out[1] = [1.0, 0.0]
W_out[2] = [0.0, 1.0]
W_out[3] = [0.0, 1.0]

loss = negative_sampling_step(
    W_in, W_out,
    center_id=2,        # machine
    target_id=3,        # learning
    negative_ids=[1, 4],  # study, daily
    learning_rate=0.1,
)

print(f"Loss: {loss:.3f}")       # 1.700
print(W_in[2].round(4))          # [-0.05    1.0269]
print(W_out[[3, 1, 4]].round(4))
# [[ 0.      1.0269]
#  [ 1.     -0.05  ]
#  [ 0.     -0.05  ]]