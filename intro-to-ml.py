# I am learning linear regression so I tried it with small numbers first.
# Just plain Python lists here, no extra libraries needed.

# First I wrote down some example data.
# x is hours studied, y is the exam score.
x = [1, 2, 3, 4, 5]
y = [50, 60, 65, 75, 85]

# Now I find the average of x and y.
mean_x = sum(x) / len(x)
mean_y = sum(y) / len(y)

# This part calculates the slope.
# slope = sum((x - mean_x) * (y - mean_y)) / sum((x - mean_x) ** 2)
numerator = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
denominator = sum((xi - mean_x) ** 2 for xi in x)
slope = numerator / denominator

# Then I work out the intercept, so the line goes through (mean_x, mean_y).
intercept = mean_y - slope * mean_x

# Now I can use the line y = slope * x + intercept to guess a score.
# Let me test it with 6 hours.
hours_to_predict = 6
predicted_score = slope * hours_to_predict + intercept

print(f"Slope: {slope}")
print(f"Intercept: {intercept}")
print(f"Predicted score after {hours_to_predict} hours of study: {predicted_score}")
