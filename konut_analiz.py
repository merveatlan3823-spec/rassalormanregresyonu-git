import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.pipeline import Pipeline

# Veriyi yükle ve incele
housing = fetch_california_housing(as_frame=True)
df = housing.frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

print(df.head())
print(df.info())
print("Eksik değerler:\n", df.isna().sum())

# Keşifçi analiz ve görselleştirme
sns.histplot(y, bins=40)
plt.title("Medyan konut değerlerinin dağilimi")
plt.xlabel("MedHouseVal (100.000 USD birimi)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
plt.title("Özellikler ve hedef arasındaki korelasyon")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
plt.scatter(df["Longitude"], df["Latitude"], c=y, s=3, alpha=0.4, cmap="viridis")
plt.colorbar(label="MedHouseVal (100.000 USD birimi)")
plt.title("Konumlara göre medyan konut değeri")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.show()

# Test verisini modelleme sürecinden ayrı tut
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("forest", RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# Çapraz doğrulama yalnızca eğitim verisinde
cv = cross_validate(
    model,
    X_train,
    y_train,
    cv=5,
    scoring={
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    },
    n_jobs=1
)
print("5-kat CV MAE:", -cv["test_mae"].mean())
print("5-kat CV RMSE:", -cv["test_rmse"].mean())
print("5-kat CV R²:", cv["test_r2"].mean())

# Son modeli eğit ve test kümesinde değerlendir
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print(f"Test MAE:  {mae:.3f} (yaklaşik ${mae * 100_000:,.0f})")
print(f"Test RMSE: {rmse:.3f} (yaklaşik ${rmse * 100_000:,.0f})")
print(f"Test R²:   {r2:.3f}")

# Özellik önemini permütasyonla ölç
importance = permutation_importance(
    model, X_test, y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)
feature_importance = pd.Series(
    importance.importances_mean, index=X.columns
).sort_values()

feature_importance.plot.barh(title="Permütasyonla özellik önemi")
plt.xlabel("MAE üzerindeki ortalama etki")
plt.tight_layout()
plt.show()