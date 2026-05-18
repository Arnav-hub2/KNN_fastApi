import pandas as pd
import joblib
from sklearn.neighbors import KNeighborsClassifier

# Step 1: Create DataFrame
data = {
    "annual_income": [15, 16, 17, 25, 30, 35, 50, 55, 60],
    "spending_score": [39, 81, 6, 40, 60, 20, 50, 65, 10],
    
    # Labels for training (example categories)
    "label": [
        "Risk",
        "Topper",
        "Risk",
        "Average",
        "Topper",
        "Average",
        "Average",
        "Topper",
        "Risk"
    ]
}

df = pd.DataFrame(data)

print("Training Data:")
print(df)

# Step 2: Select features (X) and target (y)
X = df[["annual_income", "spending_score"]]
y = df["label"]

# Step 3: Train KNN model
model = KNeighborsClassifier(n_neighbors=3)

model.fit(X, y)

# Step 4: Save model
joblib.dump(model, "model.pkl")

print("✅ KNN model saved as model.pkl")