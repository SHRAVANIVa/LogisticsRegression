
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Load dataset
df = pd.read_csv(r"F:\Python\Logistics Regression\data\train.csv")

# Preprocess
df = df[['Pclass','Sex','Age','Fare','Survived']].dropna()
df['Sex'] = df['Sex'].map({'male':0, 'female':1})

X = df[['Pclass','Sex','Age','Fare']]
y = df['Survived']

# Train-test split
train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(max_iter=200)
model.fit(train_x, train_y)

# Evaluate
preds = model.predict(test_x)
print("Accuracy:", accuracy_score(test_y, preds))

# Save model
joblib.dump(model, "models/logistic_regression_model.pkl")
