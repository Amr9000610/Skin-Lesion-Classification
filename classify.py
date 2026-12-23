import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

train_df = pd.read_csv("train_features.csv")
test_df = pd.read_csv("test_features.csv")

X_train = train_df.drop("label", axis=1)
y_train = train_df["label"]
X_test = test_df.drop("label", axis=1)
y_test = test_df["label"]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train_scaled, y_train)
preds = model.predict(X_test_scaled)

acc = accuracy_score(y_test, preds)
print(f"XGBoost Accuracy: {acc * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, preds, target_names=["Benign", "Malignant"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, preds))

joblib.dump(model, "best_skin_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nSaved best_skin_model.pkl and scaler.pkl successfully.")