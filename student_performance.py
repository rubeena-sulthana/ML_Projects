# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score

# # Load dataset
# data = pd.read_csv("student_data.csv")

# # Convert categorical columns to numbers
# le = LabelEncoder()

# categorical_cols = [
#     'school','sex','address','famsize','Pstatus','Mjob','Fjob',
#     'reason','guardian','schoolsup','famsup','paid','activities',
#     'nursery','higher','internet','romantic'
# ]

# for col in categorical_cols:
#     data[col] = le.fit_transform(data[col])

# # Create Pass/Fail column based on final grade
# data["pass"] = data["G3"].apply(lambda x: 1 if x >= 10 else 0)

# # Features and target
# X = data.drop(["G1","G2","G3","pass"], axis=1)
# y = data["pass"]

# # Split dataset
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Model
# model = RandomForestClassifier(n_estimators=100, random_state=42)

# # Train model
# model.fit(X_train, y_train)

# # Predictions
# predictions = model.predict(X_test)

# # Accuracy
# accuracy = accuracy_score(y_test, predictions)

# print("Model Accuracy:", accuracy)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("student_data.csv")

print("First 5 rows of dataset:")
print(data.head())


# -----------------------------
# 2. Convert Categorical Data
# -----------------------------
le = LabelEncoder()

categorical_columns = [
    'school','sex','address','famsize','Pstatus','Mjob','Fjob',
    'reason','guardian','schoolsup','famsup','paid','activities',
    'nursery','higher','internet','romantic'
]

for col in categorical_columns:
    data[col] = le.fit_transform(data[col])


# -----------------------------
# 3. Create Pass/Fail Column
# -----------------------------
data["pass"] = data["G3"].apply(lambda x: 1 if x >= 10 else 0)


# -----------------------------
# 4. Graph 1 : Pass vs Fail
# -----------------------------
plt.figure()
data['pass'].value_counts().plot(kind='bar')

plt.title("Pass vs Fail")
plt.xlabel("Result (0=Fail, 1=Pass)")
plt.ylabel("Number of Students")

plt.show()


# -----------------------------
# 5. Graph 2 : Study Time vs Grade
# -----------------------------
plt.figure()
plt.scatter(data['studytime'], data['G3'])

plt.title("Study Time vs Final Grade")
plt.xlabel("Study Time")
plt.ylabel("Final Grade (G3)")

plt.show()


# -----------------------------
# 6. Graph 3 : Failures vs Grade
# -----------------------------
plt.figure()
plt.scatter(data['failures'], data['G3'])

plt.title("Past Failures vs Final Grade")
plt.xlabel("Number of Failures")
plt.ylabel("Final Grade")

plt.show()


# -----------------------------
# 7. Graph 4 : Correlation Heatmap
# -----------------------------
plt.figure()

sns.heatmap(data.corr())

plt.title("Feature Correlation Heatmap")

plt.show()


# -----------------------------
# 8. Features and Target
# -----------------------------
X = data.drop(["G1","G2","G3","pass"], axis=1)
y = data["pass"]


# -----------------------------
# 9. Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -----------------------------
# 10. Train Model
# -----------------------------
model = RandomForestClassifier()

model.fit(X_train, y_train)


# -----------------------------
# 11. Prediction
# -----------------------------
predictions = model.predict(X_test)


# -----------------------------
# 12. Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)