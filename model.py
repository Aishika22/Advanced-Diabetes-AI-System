import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
import pickle

# Load dataset
data = pd.read_csv("diabetes.csv")

# Split features and target
X = data.drop("Complication", axis=1)
y = data["Complication"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Naive Bayes model
model = GaussianNB()
model.fit(X_train, y_train)

# Save trained model
with open("diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Naive Bayes model trained and saved successfully")
