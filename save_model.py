# --- Import Necessary Libraries ---
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

print("Libraries imported successfully.")

# --- Load and Preprocess the Dataset ---
try:
    df = pd.read_csv('heart_disease_uci.csv')
    print("\nDataset loaded successfully.")
except FileNotFoundError:
    print("\nError: 'heart_disease_uci.csv' not found.")
    exit()
    q
# --- Data Cleaning (Identical to your previous script) ---
print("\n--- Starting Data Cleaning and Preprocessing ---")
df['target'] = (df['num'] > 0).astype(int)
df = df.drop(columns=['id', 'dataset', 'ca', 'slope', 'thal', 'num'])
df['sex'] = df['sex'].map({'Male': 1, 'Female': 0})
numerical_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang']

for col in numerical_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())
for col in categorical_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# --- IMPORTANT: We need to save the column order and dtypes AFTER one-hot encoding ---
# This ensures the data we send from the form matches exactly.
df = pd.get_dummies(df, columns=['cp', 'restecg'], drop_first=True)
for col in df.select_dtypes(include='bool').columns:
    df[col] = df[col].astype(int)

print("--- Data Cleaning Complete ---")

# --- Prepare Data for Training ---
X = df.drop('target', axis=1)
y = df['target']

# Save the columns to a file to use in the backend
model_columns = X.columns
joblib.dump(model_columns, 'model_columns.pkl')
print("\nModel columns saved to 'model_columns.pkl'")


# --- Scale Features ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- Train the Random Forest Model ---
print("\nTraining the Random Forest model...")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_scaled, y)
print("Model trained successfully.")

# --- Save the Model and Scaler to Files ---
joblib.dump(rf_model, 'random_forest_model.joblib')
joblib.dump(scaler, 'scaler.joblib')

print("\nModel saved as 'random_forest_model.joblib'")
print("Scaler saved as 'scaler.joblib'")
print("\nSetup complete. You can now run the backend server.")