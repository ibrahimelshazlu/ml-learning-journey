# intro-to-ml.py
# A tiny linear regression from scratch, using plain Python lists.
# No external libraries are needed for this beginner example.

# Step 1: Collect some example data.
# x = hours studied, y = exam score
x = [1, 2, 3, 4, 5]
y = [50, 60, 65, 75, 85]

# Step 2: Find the average (mean) of x and y.
mean_x = sum(x) / len(x)
mean_y = sum(y) / len(y)

# Step 3: Find the slope of the best-fit line.
# slope = sum((x - mean_x) * (y - mean_y)) / sum((x - mean_x) ** 2)
numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
denominator = sum((xi - mean_x) ** 2 for xi in x)
slope = numerator / denominator

# Step 4: Find the intercept, so the line passes through (mean_x, mean_y).
intercept = mean_y - slope * mean_x

# Step 5: Use the line y = slope * x + intercept to make a prediction.
hours_to_predict = 6
predicted_score = slope * hours_to_predict + intercept

print(f"Slope: {slope}")
print(f"Intercept: {intercept}")
print(f"Predicted score after {hours_to_predict} hours of study: {predicted_score}")
