import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# -----------------------------
# LOAD DATASET
# -----------------------------

df = pd.read_csv("Titanic-Dataset.csv")

# -----------------------------
# UNDERSTANDING DATASET
# -----------------------------

print("Shape of Dataset:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# -----------------------------
# CHECKING MISSING VALUES
# -----------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing Age values with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column
df.drop("Cabin", axis=1, inplace=True)

# -----------------------------
# REMOVE DUPLICATES
# -----------------------------

print("\nDuplicate Rows:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

# -----------------------------
# OUTLIER DETECTION
# -----------------------------

sns.boxplot(x=df["Fare"])
plt.title("Boxplot of Fare")
plt.show()

# IQR Method

Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

df = df[
    (df["Fare"] >= lower_limit) &
    (df["Fare"] <= upper_limit)
]

# -----------------------------
# HANDLE DATA TYPES
# -----------------------------

print("\nData Types:")
print(df.dtypes)

df["Pclass"] = df["Pclass"].astype("category")

# -----------------------------
# REMOVE IRRELEVANT FEATURES
# -----------------------------

df.drop(
    ["PassengerId", "Name", "Ticket"],
    axis=1,
    inplace=True
)

# -----------------------------
# HANDLE CATEGORICAL VARIABLES
# -----------------------------

df = pd.get_dummies(
    df,
    columns=["Sex", "Embarked"],
    drop_first=True
)

# -----------------------------
# HANDLE SKEWNESS
# -----------------------------

print("\nSkewness:")
print(df.skew(numeric_only=True))

df["Fare"] = np.log1p(df["Fare"])

# -----------------------------
# FEATURE SCALING
# -----------------------------

X = df.drop("Survived", axis=1)
y = df["Survived"]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# LOGISTIC REGRESSION
# -----------------------------

lr = LogisticRegression()

lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

# -----------------------------
# KNN
# -----------------------------

knn = KNeighborsClassifier()

knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)

# -----------------------------
# DECISION TREE
# -----------------------------

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

# -----------------------------
# MODEL EVALUATION FUNCTION
# -----------------------------

def evaluate_model(y_test, y_pred, model_name):

    print("\n========================")
    print(model_name)
    print("========================")

    print("Accuracy:",
          accuracy_score(y_test, y_pred))

    print("Precision:",
          precision_score(y_test, y_pred))

    print("Recall:",
          recall_score(y_test, y_pred))

    print("F1 Score:",
          f1_score(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# -----------------------------
# EVALUATE MODELS
# -----------------------------

evaluate_model(
    y_test,
    y_pred_lr,
    "Logistic Regression"
)

evaluate_model(
    y_test,
    y_pred_knn,
    "KNN"
)

evaluate_model(
    y_test,
    y_pred_dt,
    "Decision Tree"
)
