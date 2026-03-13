import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv("creditcard.csv")

print("Dataset shape:", df.shape)

# Scale Time and Amount
scaler = RobustScaler()
df["scaled_time"] = scaler.fit_transform(df[["Time"]])
df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])

df.drop(["Time", "Amount"], axis=1, inplace=True)

# Split features and target
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handle class imbalance
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_res, y_train_res)

# Predict probabilities
y_prob = model.predict_proba(X_test)[:,1]

# Threshold tuning
threshold = 0.3
y_pred = (y_prob >= threshold).astype(int)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Precision Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)

plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Precision Recall Curve (AP={ap:.3f})")

plt.savefig("outputs/precision_recall_curve.png")

plt.show()