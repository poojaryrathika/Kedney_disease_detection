import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load dataset
df = pd.read_csv("kidney_cleaned_dataset.csv")
df = df.drop(columns=["Unnamed: 0"])

# Feature/target split
X = df.drop(columns=["target"])
y = df["target"]

# Preprocessing
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train CART model
model = DecisionTreeClassifier(criterion='gini', random_state=42)
model.fit(X_train, y_train)

# Save model and scaler
with open("kidney_model.pkl", "wb") as f:
    pickle.dump((scaler, model), f)

print("Model trained and saved as 'kidney_model.pkl'")
