"""Car price + alternative-brand recommendation agent (built on car_data.csv)."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CURRENT_YEAR = 2026
OWNER_CODE = {"1st": 0, "2nd": 1, "3rd": 3}          # dataset coding: 0=first, 1=second, 3=third
OWNER_LABEL = {v: k for k, v in OWNER_CODE.items()}

# The CSV has only the model name, so company is mapped here (cars only; bikes are dropped)
COMPANY = {
    "800": "Maruti", "alto 800": "Maruti", "alto k10": "Maruti", "baleno": "Maruti", "ciaz": "Maruti",
    "dzire": "Maruti", "ertiga": "Maruti", "ignis": "Maruti", "omni": "Maruti", "ritz": "Maruti",
    "s cross": "Maruti", "swift": "Maruti", "sx4": "Maruti", "vitara brezza": "Maruti", "wagon r": "Maruti",
    "amaze": "Honda", "brio": "Honda", "city": "Honda", "jazz": "Honda",
    "camry": "Toyota", "corolla": "Toyota", "corolla altis": "Toyota", "etios cross": "Toyota",
    "etios g": "Toyota", "etios gd": "Toyota", "etios liva": "Toyota", "fortuner": "Toyota",
    "innova": "Toyota", "land cruiser": "Toyota",
    "creta": "Hyundai", "elantra": "Hyundai", "eon": "Hyundai", "grand i10": "Hyundai",
    "i10": "Hyundai", "i20": "Hyundai", "verna": "Hyundai", "xcent": "Hyundai",
}

def load_clean(path="car_data.csv"):
    df = pd.read_csv(path)
    df["Car_Name"] = df["Car_Name"].str.strip().str.lower()
    df = df[df["Car_Name"].isin(COMPANY)].copy()            # drop motorcycles/scooters
    df = df[df["Fuel_Type"].isin(["Petrol", "Diesel"])]     # only 2 CNG rows
    df = df[df["Kms_Driven"] < 300000].drop_duplicates()    # remove outlier + duplicates
    df["company"] = df["Car_Name"].map(COMPANY)
    df = df.rename(columns={"Car_Name": "model", "Selling_Price": "price", "Kms_Driven": "km",
                            "Fuel_Type": "fuel", "Transmission": "trans", "Owner": "owner_c"})
    df["age"] = CURRENT_YEAR - df["Year"]
    df["owner"] = df["owner_c"].map(OWNER_LABEL)
    # showroom price is not something a seller knows -> derive from the model's median
    df["showroom"] = df.groupby("model")["Present_Price"].transform("median")
    return df.reset_index(drop=True)

class CarAgent:
    X_COLS = ["company", "model", "fuel", "trans", "age", "km", "owner_c", "showroom"]

    def __init__(self, path="car_data.csv"):
        self.df = load_clean(path)
        self.model_showroom = self.df.groupby("model")["showroom"].first().to_dict()
        X, y = self.df[self.X_COLS], np.log1p(self.df["price"])
        pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"),
                                  ["company", "model", "fuel", "trans"])], remainder="passthrough")
        self.pipe = Pipeline([("pre", pre), ("rf", RandomForestRegressor(300, random_state=1, n_jobs=-1))])
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1)
        self.pipe.fit(Xtr, ytr)
        p, t = np.expm1(self.pipe.predict(Xte)), np.expm1(yte)
        cv = cross_val_score(self.pipe, X, y, cv=5, scoring="r2").mean()
        self.metrics = {"R2": round(r2_score(t, p), 3), "MAE_lakh": round(mean_absolute_error(t, p), 2),
                        "CV_R2": round(cv, 3), "rows": len(self.df)}
        self.pipe.fit(X, y)                                  # final fit on all data

    def predict_price(self, model, year, km, fuel, trans, owner):
        row = pd.DataFrame([{"company": COMPANY[model], "model": model, "fuel": fuel, "trans": trans,
                             "age": CURRENT_YEAR - year, "km": km, "owner_c": OWNER_CODE[owner],
                             "showroom": self.model_showroom[model]}])
        return float(np.expm1(self.pipe.predict(row))[0])

    def recommend(self, model, year, km, fuel, trans, owner, asking=None, tol=0.10, top_n=5):
        est = self.predict_price(model, year, km, fuel, trans, owner)
        target, age = asking or est, CURRENT_YEAR - year
        c = self.df[(self.df["company"] != COMPANY[model]) & (self.df["fuel"] == fuel)].copy()
        c["fit"] = c["price"].between(target * (1 - tol), target * (1 + tol))
        c = c[c["fit"]] if c["fit"].any() else c[c["price"].between(target * .7, target * 1.3)]
        if c.empty:
            return est, pd.DataFrame()
        c["score"] = (0.5 * (c["price"] - target).abs() / target + 0.2 * (c["age"] - age).abs() / 10
                      + 0.2 * (c["km"] - km).abs() / 100000 + 0.1 * (c["trans"] != trans))
        c = c.sort_values("score").drop_duplicates("model").head(top_n)
        c["match_%"] = (100 * (1 - c["score"].clip(0, 1))).round(1)
        c["why"] = c.apply(lambda r: self.explain(r, target, age, km, trans), axis=1)
        c["company"] = c["company"].str.title(); c["model"] = c["model"].str.title()
        return est, c[["company", "model", "Year", "km", "fuel", "trans", "owner", "price", "match_%", "why"]].reset_index(drop=True)

    @staticmethod
    def explain(r, target, age, km, trans):
        d = (r["price"] - target) / target * 100
        pts = ["about the same price" if abs(d) < 1 else f"{abs(d):.0f}% {'cheaper' if d < 0 else 'costlier'}"]
        if r["km"] < km * .85: pts.append("lower km")
        if r["age"] < age: pts.append("newer")
        if r["trans"] == trans: pts.append(f"same {trans.lower()} gearbox")
        return ", ".join(pts)

if __name__ == "__main__":
    a = CarAgent(); print(a.metrics)
    est, r = a.recommend("city", 2015, 50000, "Petrol", "Manual", "1st")
    print(f"\nCity 2015 estimate: Rs {est:.2f} lakh\n"); print(r.to_string())
