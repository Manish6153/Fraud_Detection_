import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import pickle

print("🚀 Starting training...")

# Load dataset
data = pd.read_csv("creditcard.csv")

# Clean column names
data.columns = data.columns.str.strip().str.lower()

print("📊 Columns in dataset:")
print(data.columns)

# Target column
target_col = "is_fraud"

# Drop unnecessary columns
drop_cols = [
    "trans_date_trans_time", "merchant", "category",
    "first", "last", "gender", "street", "city",
    "state", "job", "dob", "trans_num",
    "unnamed: 0", "cc_num", "zip"
]

data = data.drop(columns=[col for col in drop_cols if col in data.columns])

print("🧹 After removing text columns:")
print(data.columns)

# 🔥 FEATURE ENGINEERING
# Distance between user and merchant
data["distance"] = ((data["lat"] - data["merch_lat"])**2 + (data["long"] - data["merch_long"])**2)**0.5

# Features & Target
X = data.drop(target_col, axis=1)
y = data[target_col]

# Save feature names
feature_names = X.columns.tolist()
pickle.dump(feature_names, open("features.pkl", "wb"))

# 🔥 SCALING
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
pickle.dump(scaler, open("scaler.pkl", "wb"))

# 🔥 BALANCE DATA USING SMOTE
print("⚖ Balancing dataset with SMOTE...")

smote = SMOTE(random_state=42)

X_balanced, y_balanced = smote.fit_resample(X_scaled, y)

print("After balancing:")
print(pd.Series(y_balanced).value_counts())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42
)

# 🔥 IMPROVED MODEL
print("🤖 Training model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

# 📊 Evaluate model
y_pred = model.predict(X_test)

print("\n📈 MODEL PERFORMANCE")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\n📉 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("\n✅ Model trained & saved!")