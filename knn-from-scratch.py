# I wanted to understand k-nearest neighbours, so I built a tiny version myself.
# Just plain Python lists here, no extra libraries needed.
# The idea is simple. To guess a new point, I look at the training points
# closest to it and go with what most of them say.


def euclidean_distance(point_a, point_b):
    # This is the straight-line distance between two points.
    # Both points are lists of numbers, and they have the same length.
    total = 0
    for a, b in zip(point_a, point_b):
        total += (a - b) ** 2
    return total ** 0.5


def predict(train_points, train_labels, new_point, k=3):
    # First I measure how far the new point is from every training point.
    # I keep each point's label with its distance so I don't lose it.
    distances = []
    for point, label in zip(train_points, train_labels):
        distance = euclidean_distance(point, new_point)
        distances.append((distance, label))

    # Then I sort by distance, shortest first, and keep the k nearest.
    distances.sort()
    nearest = distances[:k]

    # Now I count the votes of those nearest neighbours.
    votes = {}
    for distance, label in nearest:
        votes[label] = votes.get(label, 0) + 1

    # The label with the most votes is my guess.
    return max(votes, key=votes.get)


# Small example data. Each point has two numbers, and a label of 0 or 1.
train_points = [
    [1, 2],
    [2, 3],
    [3, 3],
    [6, 5],
    [7, 7],
    [8, 6],
]
train_labels = [0, 0, 0, 1, 1, 1]

# Let me try it on a new point I have not seen before.
new_point = [5, 5]
prediction = predict(train_points, train_labels, new_point, k=3)

print("New point:", new_point)
print("Predicted class:", prediction)
