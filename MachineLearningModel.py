# Heart Disease Prediction: Model Training Script
# This script loads, cleans, and trains multiple predictive models on the UCI Heart Disease dataset for comparison.

# --- 1. Import Necessary Libraries ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Libraries imported successfully.")

# --- 2. Load and Preprocess the Dataset ---
try:
    df = pd.read_csv('heart_disease_uci.csv')
    print("\nDataset loaded successfully.")
    print("Original shape:", df.shape)
except FileNotFoundError:
    print("\nError: 'heart_disease_uci.csv' not found. Please make sure the dataset file is in the correct directory.")
    exit()

# --- Data Cleaning ---
print("\n--- Starting Data Cleaning and Preprocessing ---")
df['target'] = (df['num'] > 0).astype(int)
df = df.drop(columns=['id', 'dataset', 'ca', 'slope', 'thal', 'num'])
df['sex'] = df['sex'].map({'Male': 1, 'Female': 0})
numerical_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang']

for col in numerical_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

for col in categorical_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)

df = pd.get_dummies(df, columns=['cp', 'restecg'], drop_first=True)
print("--- Data Cleaning Complete ---")
print("Shape of cleaned dataset:", df.shape)

# --- 3. Model Training and Evaluation ---
print("\n--- Starting Model Training and Evaluation ---")

# --- Step 1: Prepare the Data ---
X = df.drop('target', axis=1)
y = df['target']
for col in X.select_dtypes(include='bool').columns:
    X[col] = X[col].astype(int)

# --- Step 2: Split the Data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nData split into training ({len(X_train)} rows) and testing ({len(X_test)} rows) sets.")

# --- Step 3: Scale the Features ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features have been scaled using StandardScaler.")

# --- Dictionary to store model results ---
model_accuracies = {}

# --- Step 4: Train and Evaluate Logistic Regression Model ---
print("\n--- Model 1: Logistic Regression ---")
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
model_accuracies['Logistic Regression'] = accuracy_lr
print(f"Accuracy: {accuracy_lr * 100:.2f}%")
print("Classification Report:\n", classification_report(y_test, y_pred_lr))

# --- Step 5: Train and Evaluate Random Forest Model ---
print("\n--- Model 2: Random Forest Classifier ---")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)
y_pred_rf = rf_model.predict(X_test_scaled)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
model_accuracies['Random Forest'] = accuracy_rf
print(f"Accuracy: {accuracy_rf * 100:.2f}%")
print("Classification Report:\n", classification_report(y_test, y_pred_rf))
# --- Step 6: Train and Evaluate Support Vector Machine (SVM) ---
print("\n--- Model 3: Support Vector Machine (SVM) ---")
svm_model = SVC(random_state=42)
svm_model.fit(X_train_scaled, y_train)
y_pred_svm = svm_model.predict(X_test_scaled)
accuracy_svm = accuracy_score(y_test, y_pred_svm)
model_accuracies['Support Vector Machine'] = accuracy_svm
print(f"Accuracy: {accuracy_svm * 100:.2f}%")
print("Classification Report:\n", classification_report(y_test, y_pred_svm))

# --- Step 7: Train and Evaluate Gradient Boosting Model ---
print("\n--- Model 4: Gradient Boosting Classifier ---")
gb_model = GradientBoostingClassifier(random_state=42)
gb_model.fit(X_train_scaled, y_train)
y_pred_gb = gb_model.predict(X_test_scaled)
accuracy_gb = accuracy_score(y_test, y_pred_gb)
model_accuracies['Gradient Boosting'] = accuracy_gb
print(f"Accuracy: {accuracy_gb * 100:.2f}%")
print("Classification Report:\n", classification_report(y_test, y_pred_gb))


# --- 4. Visualization of Confusion Matrices ---
print("\n--- Displaying Confusion Matrices for all models ---")

# Plot for Logistic Regression
cm_lr = confusion_matrix(y_test, y_pred_lr)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
plt.title('Logistic Regression Confusion Matrix', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.show()

# Plot for Random Forest
cm_rf = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
plt.title('Random Forest Confusion Matrix', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.show()

# Plot for SVM
cm_svm = confusion_matrix(y_test, y_pred_svm)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Oranges', xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
plt.title('SVM Confusion Matrix', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.show()

# Plot for Gradient Boosting
cm_gb = confusion_matrix(y_test, y_pred_gb)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_gb, annot=True, fmt='d', cmap='Purples', xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
plt.title('Gradient Boosting Confusion Matrix', fontsize=16)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.show()


# --- 5. Final Summary ---
print("\n\n--- Model Comparison Summary ---")
for model, accuracy in model_accuracies.items():
    print(f"{model} Accuracy: {accuracy * 100:.2f}%")

# Find and print the best model
best_model_name = max(model_accuracies, key=model_accuracies.get)
best_model_accuracy = model_accuracies[best_model_name]

print(f"\nThe best performing model is '{best_model_name}' with an accuracy of {best_model_accuracy * 100:.2f}%.")
print("\n--- Analysis and Training Complete ---")
