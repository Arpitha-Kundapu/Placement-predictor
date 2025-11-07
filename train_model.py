import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle

# 1. Load data
try:
    df = pd.read_csv('historical_data.csv')
except FileNotFoundError:
    print("Error: historical_data.csv not found.")
    print("Please run 'python 3. generate_data.py' first.")
    exit()

# 2. Define Features (X) and Target (y)
X = df.drop('placed', axis=1)
y = df['placed']

# 3. Define preprocessing steps
# We need to scale numbers and one-hot encode text
numeric_features = ['cgpa', 'quiz_score', 'internships']
categorical_features = ['department']

# Create a transformer pipeline
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# Use ColumnTransformer to apply different transformers to different columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 4. Create the full ML pipeline
# This will 1) Preprocess the data, then 2) Train the model
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# 5. Train the model
print("Training the ML model...")
model_pipeline.fit(X, y)
print("Model training complete.")

# 6. Save the entire pipeline (preprocessor + model) to a file
with open('placement_model.pkl', 'wb') as f:
    pickle.dump(model_pipeline, f)

print(f"Model saved successfully as placement_model.pkl")