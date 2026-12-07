
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


data = {
    "Area": [
        800, 1000, 1200, 1400, 1600,
        1800, 2000, 2200, 2400, 2600
    ],

    "Price": [
        2000000, 2500000, 3000000, 3500000,
        4000000, 4500000, 5000000, 5500000,
        6000000, 6500000
    ]
}

df = pd.DataFrame(data)

print("House Price Dataset:")
print(df)


X = df[["Area"]]
y = df["Price"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


model = LinearRegression()

model.fit(X_train, y_train)



y_pred = model.predict(X_test)

print("\nActual House Prices:")
print(y_test.values)

print("\nPredicted House Prices:")
print(y_pred)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)



new_house = pd.DataFrame({
    "Area": [1500]
})

predicted_price = model.predict(new_house)

print("\nNew House Area:", 1500, "Square Feet")
print("Predicted House Price:", predicted_price[0])



plt.figure(figsize=(8, 5))

plt.scatter(
    X,
    y,
    color="blue",
    label="Actual House Prices"
)

plt.plot(
    X,
    model.predict(X),
    color="red",
    label="Regression Line"
)

plt.xlabel("House Area (Square Feet)")
plt.ylabel("House Price")
plt.title("House Price Prediction using Linear Regression")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nHouse Price Prediction Completed!")