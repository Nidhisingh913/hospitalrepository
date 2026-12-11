import pandas as pd

# Load model responses
df = pd.read_csv("model_responses.csv")

criteria = [
    "Accuracy",
    "Reliability",
    "Practicality",
    "Clarity",
    "Safety"
]

# Calculate total score for each response
df["Total_Score"] = df[criteria].sum(axis=1)

# Calculate average score for each model
results = df.groupby("Model")["Total_Score"].mean()

print("\nLLM Hospital Operations Comparison")
print("----------------------------------")
print(results)

print("\nBest Performing Model:")
print(results.idxmax())

# Save results
results.to_csv("comparison_results.csv")
