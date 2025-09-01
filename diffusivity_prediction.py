import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, confusion_matrix, classification_report


df = pd.read_csv("diffData.csv")


Db_data = df[df["Diffusion"] == "Db"]
Dgb_data = df[df["Diffusion"] == "Dgb"]


def train_linear_regression(data, label):
    X = data[["time"]]
    y = data["distance"] ** 2
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression(fit_intercept=False)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(f"{label} diffusivity constant (D): {model.coef_[0]:.4e}")
    print(f"MAE: {mean_absolute_error(y_test, predictions):.4e}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.4e}\n")
    

    plt.scatter(y_test, predictions, label=label)
    plt.xlabel("True Values")
    plt.ylabel("Predictions")
    plt.title(f"Test vs Predicted ({label})")
    plt.legend()
    return model

plt.figure(figsize=(10,5))
Db_model = train_linear_regression(Db_data, "Bulk (Db)")
Dgb_model = train_linear_regression(Dgb_data, "Grain Boundary (Dgb)")
plt.tight_layout()
plt.show()


X = df[["time", "distance"]]
y = df["Diffusion"]


X_norm = (X - X.mean()) / X.std()

X_train, X_test, y_train, y_test = train_test_split(X_norm, y, test_size=0.2, random_state=42)

clf = LogisticRegression()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
