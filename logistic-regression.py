# Logistic regression from scratch
# A tiny, beginner-friendly binary classifier using plain Python
# lists and the math module only (no external libraries).
# How it works: the model turns a weighted sum of the features
# into a probability with the sigmoid function, then learns the
# weights by gradient descent, nudging them a little after each
# example so the predictions get closer to the true labels.

import math


def sigmoid(z):
    # Squashes any number into a probability between 0 and 1.
    return 1 / (1 + math.exp(-z))


def predict_probability(features, weights, bias):
    # Step 1: weighted sum of the features, plus the bias.
    z = bias
    for x, w in zip(features, weights):
        z += x * w
    # Step 2: turn that sum into a probability with the sigmoid.
    return sigmoid(z)


def train(all_features, labels, learning_rate=0.1, epochs=1000):
    # Start with zero weights and zero bias.
    weights = [0.0] * len(all_features[0])
    bias = 0.0

    # Repeat the training loop for a few hundred/thousand iterations.
    for epoch in range(epochs):
        for features, label in zip(all_features, labels):
            # How likely does the model think this example is class 1?
            prediction = predict_probability(features, weights, bias)
            # The error: positive when the prediction is too high.
            error = prediction - label
            # Gradient descent: move each weight a small step
            # in the direction that reduces the error.
            for i in range(len(weights)):
                weights[i] -= learning_rate * error * features[i]
            bias -= learning_rate * error

    return weights, bias


# Small example dataset: hours studied (one feature) and whether
# the student passed the exam (1 = passed, 0 = did not pass).
hours_studied = [[1], [2], [3], [4], [5], [6], [7], [8]]
passed = [0, 0, 0, 0, 1, 1, 1, 1]

# Train the model on the example data.
weights, bias = train(hours_studied, passed)
print("Learned weights:", weights)
print("Learned bias:", bias)

# Predict for two new students: one who studied 2.5 hours,
# and one who studied 6.5 hours.
for hours in [2.5, 6.5]:
    probability = predict_probability([hours], weights, bias)
    prediction = 1 if probability >= 0.5 else 0
    print(f"Hours studied: {hours}, pass probability: {probability:.3f}, "
          f"predicted class: {prediction}")
