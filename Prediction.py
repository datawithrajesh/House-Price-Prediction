import pandas as pd

df = pd.read_csv(
    "house Prediction Data Set.csv",
    header=None,
    sep=r"\s+"
)

print(df.shape)
print(df.head())
df.columns = [
    'CRIM','ZN','INDUS','CHAS','NOX',
    'RM','AGE','DIS','RAD','TAX',
    'PTRATIO','B','LSTAT','PRICE'
]
print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())
X = df.drop('PRICE', axis=1)
y = df['PRICE']
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(y_pred[:10])
from sklearn.metrics import r2_score, mean_squared_error

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("R2 Score:", r2)
print("MSE:", mse)
import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")

plt.show()
import seaborn as sns

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.show()
sns.histplot(df["PRICE"], kde=True)
plt.show()
print("R2 Score:", r2)
print("MSE:", mse)