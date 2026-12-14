"""0단계 점검: 라이브러리, XGBoost GPU, 데이터(행 수·사기 비율·SHA-256)."""
import hashlib, json, sys, time
import numpy as np, pandas as pd, sklearn, imblearn, xgboost as xgb, lightgbm as lgb, shap

print("python", sys.version.split()[0])
for m in (np, pd, sklearn, imblearn, xgb, lgb, shap):
    print(f"{m.__name__:10s} {m.__version__}")

rng = np.random.default_rng(0)
X = rng.normal(size=(1_000_000, 20)).astype(np.float32)
y = (X[:, 0] + rng.normal(size=len(X)) > 2).astype(int)
for dev in ("cpu", "cuda"):
    t = time.perf_counter()
    m = xgb.XGBClassifier(n_estimators=300, max_depth=8, tree_method="hist", device=dev).fit(X, y)
    dev_used = json.loads(m.get_booster().save_config())["learner"]["generic_param"]["device"]
    print(f"xgb {dev}: {time.perf_counter() - t:.1f}s, booster device={dev_used}")

path = sys.argv[1]
h = hashlib.sha256()
with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
df = pd.read_csv(path)
rows, fraud = len(df), df["isFraud"].mean()
print(f"rows={rows:,} fraud={fraud:.5%} fraud_n={df['isFraud'].sum():,} step=[{df.step.min()},{df.step.max()}]")
print("sha256", h.hexdigest())
assert rows == 6_362_620, rows
assert round(fraud * 100, 3) == 0.129, fraud
print("DATA OK")
