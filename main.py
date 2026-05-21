# =========================
# Retail Sales Prediction Project
# =========================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# =========================
# Load Dataset
# =========================

df = pd.read_csv("data/tips.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# =========================
# Data Cleaning
# =========================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Values:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

# =========================
# Data Visualization
# =========================

# Create images folder charts

# Histogram
df.hist(figsize=(10,8))
plt.tight_layout()
plt.savefig("images/histograms.png")
plt.show()

# Correlation Heatmap
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("images/heatmap.png")
plt.show()

# Total Bill vs Tip
plt.figure(figsize=(8,6))
sns.scatterplot(x='total_bill', y='tip', data=df)
plt.title("Total Bill vs Tip")
plt.savefig("images/scatterplot.png")
plt.show()

# Day-wise Total Bill
plt.figure(figsize=(8,6))
sns.barplot(x='day', y='total_bill', data=df)
plt.title("Day-wise Total Bill")
plt.savefig("images/barplot.png")
plt.show()

# =========================
# Data Preprocessing
# =========================

# Convert categorical columns to numerical

df = pd.get_dummies(df, drop_first=True)

# Features and Target

X = df.drop("tip", axis=1)
y = df["tip"]

# =========================
# Train-Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Train Model
# =========================

model = LinearRegression()

model.fit(X_train, y_train)

# =========================
# Predictions
# =========================

predictions = model.predict(X_test)

print("\nPredictions:")
print(predictions[:5])

# =========================
# Model Evaluation
# =========================

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# =========================
# Actual vs Predicted Graph
# =========================

plt.figure(figsize=(8,6))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Tips")
plt.ylabel("Predicted Tips")
plt.title("Actual vs Predicted Tips")
plt.savefig("images/prediction_graph.png")
plt.show()

# =========================
# Conclusion
# =========================

print("\nProject Conclusion")
print("1. Total bill strongly affects tip amount.")
print("2. Weekend days generally have higher bills.")
print("3. Linear Regression successfully predicts tips.")
print("4. Project completed successfully.")