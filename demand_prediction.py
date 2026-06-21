import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder


script_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(script_dir, "ecommerce_data.csv"))
df["OrderDate"] = pd.to_datetime(df["OrderDate"], dayfirst=True)
df["Month"] = df["OrderDate"].dt.month
df["Year"]  = df["OrderDate"].dt.year

print(df.shape)
print(df.head())

monthly = df.groupby(["Year","Month"])["Sales"].sum().reset_index()
monthly["Period"] = pd.to_datetime(dict(year=monthly.Year, month=monthly.Month, day=1))

plt.figure(figsize=(10,4))
plt.plot(monthly["Period"], monthly["Sales"], marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Date"); plt.ylabel("Sales ($)")
plt.tight_layout(); plt.show()

top10 = df.groupby("ProductName")["Sales"].sum().nlargest(10)

plt.figure(figsize=(8,5))
top10.sort_values().plot(kind="barh", color="steelblue")
plt.title("Top 10 Products by Sales")
plt.xlabel("Sales ($)"); plt.tight_layout(); plt.show()

region = df.groupby("Region")[["Sales","Profit"]].sum()
print("\nRegion Performance:\n", region)

region["Sales"].plot(kind="bar", figsize=(7,4), color="coral", title="Sales by Region")
plt.ylabel("Sales ($)"); plt.tight_layout(); plt.show()


seasonal = df.groupby("Month")["Sales"].sum()

plt.figure(figsize=(8,4))
seasonal.plot(kind="bar", color="mediumseagreen")
plt.title("Sales by Month (Seasonal Pattern)")
plt.xlabel("Month"); plt.ylabel("Sales ($)")
plt.tight_layout(); plt.show()


weekly = df.groupby(["Year","Month","Category","Region"])["Sales"].sum().reset_index()
le = LabelEncoder()
weekly["Category_enc"] = le.fit_transform(weekly["Category"])
weekly["Region_enc"]   = le.fit_transform(weekly["Region"])
weekly["Sales_lag1"]   = weekly.groupby(["Category_enc","Region_enc"])["Sales"].shift(1)
weekly.dropna(inplace=True)

X = weekly[["Year","Month","Category_enc","Region_enc","Sales_lag1"]]
y = weekly["Sales"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
print(f"\nLinear Regression  → MAE: {mean_absolute_error(y_test,pred_lr):.2f}  R²: {r2_score(y_test,pred_lr):.3f}")

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
print(f"Random Forest      → MAE: {mean_absolute_error(y_test,pred_rf):.2f}  R²: {r2_score(y_test,pred_rf):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12,4))
for ax, pred, title in zip(axes, [pred_lr, pred_rf], ["Linear Regression", "Random Forest"]):
    ax.scatter(y_test, pred, alpha=0.5)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    ax.set_title(f"{title}\nR²={r2_score(y_test,pred):.3f}")
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
plt.tight_layout(); plt.show()