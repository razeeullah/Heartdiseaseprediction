import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC

print("Environment is ready for SVM project 🚀")


def main():
    # 1. Load Data
    print("Loading data...")
    try:
        df = pd.read_csv('heart_disease.csv')
    except FileNotFoundError:
        print("Error: heart_disease.csv not found.")
        return

    # 2. Preprocessing
    print("Preprocessing data...")
    
    # Identify categorical and numerical columns
    # Based on initial inspection of CSV header
    categorical_cols = [
        'Gender', 'Exercise Habits', 'Smoking', 'Family Heart Disease', 
        'Diabetes', 'High Blood Pressure', 'Low HDL Cholesterol', 
        'High LDL Cholesterol', 'Alcohol Consumption', 'Stress Level', 
        'Sugar Consumption', 'Heart Disease Status'
    ]
    
    # Fill missing values if any (simple strategy: mode for categorical, mean for numerical)
    # Checking for missing values first is good practice, but for simplicity we'll impute
    for col in df.columns:
        if df[col].dtype == 'object' or col in categorical_cols:
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].mean())

    # Encode categorical variables
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Separate features and target
    target_col = 'Heart Disease Status'
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Scale numerical features
    # SVM is sensitive to scale, so this is crucial
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Split Data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # 4. Train Model
    print("Training SVM model...")
    svm_model = SVC(kernel='linear', probability=True, random_state=42) # customized kernel can be chosen
    svm_model.fit(X_train, y_train)

    # 5. Evaluate
    print("Evaluating model...")
    y_pred = svm_model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # 6. Save Model and Artifacts
    print("Saving model and artifacts...")
    # We need to save the model, the scaler, and the label encoders to reproduce preprocessing in the app
    joblib.dump(svm_model, 'svm_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoders, 'label_encoders.pkl')
    joblib.dump(X.columns.tolist(), 'feature_names.pkl') # Save feature names for the app
    
    print("Done! Model saved to svm_model.pkl")

if __name__ == "__main__":
    main()
