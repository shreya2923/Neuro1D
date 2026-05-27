import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------
# Load datasets
# ---------------------------------------------------
large_dataset = pd.read_csv("datasets_nanovna_domain/Tumor_NV.csv")
small_dataset = pd.read_csv("datasets_new/Tumor_Test85.csv")

print("Large Dataset Shape:", large_dataset.shape)
print("Small Dataset Shape:", small_dataset.shape)


# ---------------------------------------------------
# Convert rows to tuples for easy comparison
# ---------------------------------------------------
large_rows = set(map(tuple, large_dataset.values))
small_rows = list(map(tuple, small_dataset.values))


# ---------------------------------------------------
# Check copied rows
# ---------------------------------------------------
copied_count = 0
not_copied_count = 0

for row in small_rows:
    if row in large_rows:
        copied_count += 1
    else:
        not_copied_count += 1


total_rows = len(small_rows)
copy_percentage = (copied_count / total_rows) * 100


# ---------------------------------------------------
# Results
# ---------------------------------------------------
print("\n===== DATASET COPY ANALYSIS =====")
print("Total rows in small dataset:", total_rows)
print("Rows copied from large dataset:", copied_count)
print("Rows NOT found in large dataset:", not_copied_count)
print("Copy Percentage: {:.2f}%".format(copy_percentage))


# ---------------------------------------------------
# Plot graph
# ---------------------------------------------------
labels = ["Copied Rows", "New Rows"]
values = [copied_count, not_copied_count]

plt.figure(figsize=(6,6))
plt.bar(labels, values)
plt.title("Dataset Copy Detection")
plt.ylabel("Number of Rows")
plt.show()