# Heart Disease Prediction: Project Review 1 Script
# This script covers the initial analysis and visualization of the UCI Heart Disease dataset.
# UPDATED: Now includes a cleaning and preprocessing step to handle the full dataset.

# --- 1. Import Necessary Libraries ---
# pandas is used for data manipulation and analysis.
import pandas as pd
# matplotlib.pyplot is used for creating the plots.
import matplotlib.pyplot as plt
# seaborn is a high-level visualization library based on matplotlib. It makes plots look nicer.
import seaborn as sns
# numpy is used for numerical operations
import numpy as np

print("Libraries imported successfully.")

# --- 2. Load and Inspect the Dataset ---
# We load the dataset from a CSV file into a pandas DataFrame.
# This script now assumes you are using the full 'heart.csv' with 920 rows.
try:
    df = pd.read_csv('heart_disease_uci.csv')
    # --- FIX: Create a copy of the original dataframe for later use ---
    original_df = df.copy()
    print("\nDataset loaded successfully and a copy has been made for plotting.")
    print("Shape of the dataset (rows, columns):", df.shape)
except FileNotFoundError:
    print("\nError: 'heart.csv' not found. Please make sure the dataset file is in the correct directory.")
    exit()

# Display the first 5 rows to get a feel for the data
print("\n--- First 5 Rows of the Original Dataset ---")
print(df.head())

# Get a concise summary of the dataframe, including data types and non-null values
print("\n--- Original Dataset Info ---")
df.info()

# Check for any missing values in the original dataset
print("\n--- Checking for Missing Values ---")
print(df.isnull().sum())


# --- 3. Data Cleaning and Preprocessing ---
print("\n--- Starting Data Cleaning and Preprocessing ---")

# The original dataset uses 'num' as the target, with values 0-4.
# We will create a binary 'target' column: 0 = no disease, 1 = disease.
df['target'] = (df['num'] > 0).astype(int)
print("\nCreated binary 'target' column from 'num' column.")

# Drop columns that are not useful or have too many missing values for this initial analysis
# 'id' is just an identifier.
# 'dataset' is metadata.
# 'ca', 'slope', 'thal' have over 30% missing values.
# 'num' is now replaced by our 'target' column.
df = df.drop(columns=['id', 'dataset', 'ca', 'slope', 'thal', 'num'])
print("Dropped columns: 'id', 'dataset', 'ca', 'slope', 'thal', 'num'.")

# Convert 'sex' from text ('Male'/'Female') to numbers (1/0)
df['sex'] = df['sex'].map({'Male': 1, 'Female': 0})
print("Converted 'sex' column to numeric.")

# Separate columns into numerical and categorical for proper imputation
numerical_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang']

# Impute missing values for numerical columns using the median
for col in numerical_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"Filled missing values in numerical column '{col}' with median ({median_val}).")

# Impute missing values for categorical columns using the mode (most frequent value)
for col in categorical_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
        print(f"Filled missing values in categorical column '{col}' with mode ('{mode_val}').")

# One-Hot Encode categorical features to convert them to a numerical format
# This is crucial for the correlation matrix and for future model training.
# We drop the first category of each to avoid multicollinearity.
df = pd.get_dummies(df, columns=['cp', 'restecg'], drop_first=True)
print("\nApplied One-Hot Encoding to 'cp' and 'restecg'.")


print("\n--- Data Cleaning Complete ---")
print("\nShape of the cleaned dataset:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum().sum(), "total missing values.")


# --- 4. Statistical Analysis (on Cleaned Data) ---
print("\n--- Descriptive Statistics (on Cleaned Data) ---")
print(df.describe())

# Analyze the distribution of our new target variable.
print("\n--- Target Variable Distribution (Presence of Heart Disease) ---")
target_counts = df['target'].value_counts()
print(target_counts)
# 1 = Heart Disease, 0 = No Heart Disease
print(f"\nPercentage with Heart Disease (1): {target_counts[1] / len(df) * 100:.2f}%")
print(f"Percentage without Heart Disease (0): {target_counts[0] / len(df) * 100:.2f}%")
print("Insight: After processing, the dataset shows a majority of patients have some form of heart disease.")


# --- 5. Data Visualization (on Cleaned Data) ---
# Set the style for the plots for better aesthetics.
sns.set_style('whitegrid')

# --- Visualization 1: Correlation Heatmap ---
plt.figure(figsize=(16, 12))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.1f')
plt.title('Correlation Matrix of Heart Disease Features', fontsize=16)
plt.show()
print("\nDisplaying Correlation Heatmap...")
print("Insight from Heatmap: One-hot encoded features now show their individual correlation with the target.")


# --- Visualization 2: Distribution of Age with Hue for Target ---
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='age', hue='target', multiple='stack', kde=True)
plt.title('Age Distribution by Heart Disease Presence', fontsize=16)
plt.xlabel('Age', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.legend(title='Heart Disease', labels=['Present (1)', 'Absent (0)'])
plt.show()
print("\nDisplaying Age Distribution Plot...")
print("Insight from Age Distribution: Heart disease appears to be more prevalent in the 50-65 age range.")


# --- Visualization 3: Heart Disease Frequency by Sex ---
plt.figure(figsize=(8, 6))
ax = sns.countplot(data=df, x='sex', hue='target')
plt.title('Heart Disease Frequency by Sex', fontsize=16)
plt.xlabel('Sex', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(ticks=[0, 1], labels=['Female', 'Male'])
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['No Disease', 'Disease'], title='Heart Disease')
plt.show()
print("\nDisplaying Heart Disease Frequency by Sex Plot...")


# --- Visualization 4: Max Heart Rate (thalch) vs. Heart Disease ---
# NOTE: The column is 'thalch' in this dataset, not 'thalach'.
plt.figure(figsize=(8, 6))
# Updated syntax to remove the warning
sns.boxplot(data=df, x='target', y='thalch', hue='target', palette='viridis', legend=False)
plt.title('Max Heart Rate vs. Heart Disease Presence', fontsize=16)
plt.xlabel('Heart Disease (0 = No, 1 = Yes)', fontsize=12)
plt.ylabel('Maximum Heart Rate (thalch)', fontsize=12)
plt.show()
print("\nDisplaying Max Heart Rate Box Plot...")
print("Insight from Box Plot: Patients with heart disease tend to have a lower maximum heart rate achieved.")

# --- Visualization 5: Chest Pain Type vs. Heart Disease ---
# --- FIX: Use the 'original_df' copy we made at the start ---
# This plot will now use the original 'cp' data from our copy for clarity
# since one-hot encoding makes it hard to visualize directly.
original_df['target'] = (original_df['num'] > 0).astype(int)
plt.figure(figsize=(10, 6))
ax = sns.countplot(data=original_df, x='cp', hue='target', order=original_df['cp'].value_counts().index)
plt.title('Chest Pain Type vs. Heart Disease Presence', fontsize=16)
plt.xlabel('Chest Pain Type (cp)', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.legend(title='Heart Disease', labels=['No Disease', 'Disease'])
plt.show()