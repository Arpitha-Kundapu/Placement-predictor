import pandas as pd
import numpy as np

# Number of fake students
NUM_STUDENTS = 1000

# Create lists of possible values
departments = ["Computer Science", "Electronics", "Mechanical", "Information Technology"]

# Generate data
data = {
    'cgpa': np.random.uniform(5.0, 10.0, NUM_STUDENTS),
    'quiz_score': np.random.randint(40, 100, NUM_STUDENTS),
    'internships': np.random.randint(0, 4, NUM_STUDENTS),
    'department': np.random.choice(departments, NUM_STUDENTS)
}

df = pd.DataFrame(data)

# --- NEW, SIMPLER LOGIC (BASED ON YOUR RULES) ---
# We will use your rules to create the 'placed' column
# I am assuming 'quiz_score > 75' should be 'placed = 1' (you had a typo)

# 1. Start with all 0 (Not Placed)
df['placed'] = 0

# 2. Create the conditions
condition_cgpa = df['cgpa'] > 6
condition_quiz = df['quiz_score'] > 75
condition_internship = df['internships'] >= 1

# 3. Where ALL conditions are true, set 'placed' to 1
# This is the clear pattern the model will learn
df.loc[condition_cgpa & condition_quiz & condition_internship, 'placed'] = 1

# 4. (Optional) Add a tiny bit of "noise" to make the model's job realistic
# This flips the result for 50 random students
noise_indices = np.random.choice(df.index, size=50, replace=False) 
df.loc[noise_indices, 'placed'] = 1 - df.loc[noise_indices, 'placed']

# --- END OF NEW LOGIC ---

# Save to CSV
df.to_csv('historical_data.csv', index=False)

print(f"Successfully generated {NUM_STUDENTS} rows of NEW, IMPROVED fake data and saved to historical_data.csv")