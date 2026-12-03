# I am trying logistic regression here, just to see how it works.
# It is for yes or no questions, like did a student pass or not.
# Just plain Python lists and math, nothing else.
# The idea is that it turns a weighted sum into a chance with the sigmoid,
# then it learns the weights by nudging them a little after each example
# so its guesses get closer to the right answers.
import math


def sigmoid(z):
    # This turns any number into a chance between 0 and 1.
    return 1 / (1 + math.exp(-z))


def predict_probability(features, weights, bias):
    # First I add up the features times their weights, plus the bias.
    z = bias
    for x, w in zip(features, weights):
        z += x * w
    # Then I turn that sum into a chance with the sigmoid.
    return sigmoid(z)


def train(all_features, labels, learning_rate=0.1, epochs=1000):
    # I start with zero weights and zero bias.
    weights = [0.0] * len(all_features[0])
    bias = 0.0
    # Then I just repeat the training loop lots of times.
    for epoch in range(epochs):
        for features, label in zip(all_features, labels):
            # How likely does it think this one is class 1?
            prediction = predict_probability(features, weights, bias)
            # This is how wrong I was. Positive means I guessed too high.
            error = prediction - label
            # Now I move each weight a small step
            # in the direction that makes the error smaller.
            for i in range(len(weights)):
                weights[i] -= learning_rate * error * features[i]
            bias -= learning_rate * error
    return weights, bias


# My small example data. Hours studied, and whether the student passed.
# 1 means passed, 0 means did not pass.
hours_studied = [[1], [2], [3], [4], [5], [6], [7], [8]]
passed = [0, 0, 0, 0, 1, 1, 1, 1]

# Now I train it on that data and see what it learned.
weights, bias = train(hours_studied, passed)
print("Learned weights:", weights)
print("Learned bias:", bias)

# Let me try it on two new students, one who studied 2.5 hours
# and one who studied 6.5 hours.
for hours in [2.5, 6.5]:
    probability = predict_probability([hours], weights, bias)
    prediction = 1 if probability >= 0.5 else 0
    print(f"Hours studied: {hours}, pass probability: {probability:.3f}, "
          f"predicted class: {prediction}")
