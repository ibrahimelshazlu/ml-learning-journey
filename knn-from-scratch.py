# k-Nearest Neighbors (KNN) from scratch
# A tiny, beginner-friendly classifier using plain Python lists.
# No external libraries are needed.
# How it works: to classify a new point, look at the k training
# points closest to it and take a majority vote of their labels.


def euclidean_distance(point_a, point_b):
    # Straight-line distance between two points.
    # Both points are lists of numbers with the same length.
    total = 0
    for a, b in zip(point_a, point_b):
        total += (a - b) ** 2
    return total ** 0.5


def predict(train_points, train_labels, new_point, k=3):
    # Step 1: measure the distance from the new point to every
    # training point, keeping each point's label with its distance.
    distances = []
    for point, label in zip(train_points, train_labels):
        distance = euclidean_distance(point, new_point)
        distances.append((distance, label))

    # Step 2: sort by distance, shortest first, and keep the k nearest.
    distances.sort()
    nearest = distances[:k]

    # Step 3: count the votes of the k nearest neighbours.
    votes = {}
    for distance, label in nearest:
        votes[label] = votes.get(label, 0) + 1

    # Step 4: return the label with the most votes.
    return max(votes, key=votes.get)


# Small example dataset: each point has two features,
# and a label of 0 or 1.
train_points = [
    [1, 2],
    [2, 3],
    [3, 3],
    [6, 5],
    [7, 7],
    [8, 6],
]
train_labels = [0, 0, 0, 1, 1, 1]

# Classify a new, unseen point.
new_point = [5, 5]
prediction = predict(train_points, train_labels, new_point, k=3)

print("New point:", new_point)
print("Predicted class:", prediction)
