"""
FDS 재학습·재검증 (better_agent_v2.ipynb 대체, 노트북은 옛 결과 근거로 보존).

실행 (레포 루트, Docker):
  docker run --rm --gpus all -v "<repo>:/work" -v "<DataSet>:/data:ro" -w /work fds-ml \
      python ml/train.py --data /data/Fraud.csv
  빠른 확인: --sample-frac 0.05 --seeds 42  (모델·MODEL_CARD 저장 안 함)

절차 (누수 방지):
  1. 분할: time = step 기준 앞 70% / 다음 15% / 마지막 15%, random = 층화 70/15/15
  2. 언더샘플링(10:1) + SMOTE(0.5)는 train에만
  3. XGBoost(GPU)·LightGBM(CPU)은 train으로 학습, eval_set은 val (조기 종료 없음, 노트북과 같은 300 라운드)
  4. 메타모델(LogisticRegression)은 val 예측 확률로 학습
  5. 임계값은 val에서 고름: THRESHOLD_RULE (메타는 val 5-fold OOF 점수로 고름)
  6. test는 조합마다 한 번만 평가
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
from app.services.features import FEATURE_COLS, RAW_COLS, build_features  # noqa: E402

import imblearn  # noqa: E402
import lightgbm as lgb  # noqa: E402
import sklearn  # noqa: E402
import xgboost as xgb  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.pipeline import Pipeline  # noqa: E402
from imblearn.under_sampling import RandomUnderSampler  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split  # noqa: E402

THRESHOLD_RULE = "val에서 Recall >= 0.99인 임계값 중 Precision 최대 (동률이면 Recall이 더 높은 쪽)"
MIN_RECALL = 0.99
MAIN = ("time", "v3")  # 서빙용 모델을 저장하는 조합
SAVE_SEED = 42

# ── 피처 세트 ──────────────────────────────────────────────
LEGACY_COLS = [  # better_agent_v2.ipynb 8번 셀 (비교용, 서빙 불가)
    "step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "isFlaggedFraud", "orig_is_customer", "dest_is_merchant", "balance_diff_orig",
    "balance_diff_dest", "type_enc", "balance_drain_ratio", "orig_zero_after", "is_large_tx",
    "dest_no_increase",
]


def legacy_features(df: pd.DataFrame) -> pd.DataFrame:
    """노트북 engineer_features와 같은 16개 피처 (거래 후 잔액 포함)."""
    v3 = build_features(df[RAW_COLS])
    out = pd.DataFrame({
        "step": df["step"], "amount": df["amount"], "oldbalanceOrg": df["oldbalanceOrg"],
        "newbalanceOrig": df["newbalanceOrig"], "oldbalanceDest": df["oldbalanceDest"],
        "newbalanceDest": df["newbalanceDest"], "isFlaggedFraud": df["isFlaggedFraud"],
        "orig_is_customer": df["orig_first"].eq("C"), "dest_is_merchant": df["dest_first"].eq("M"),
        "balance_diff_orig": df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"],
        "balance_diff_dest": df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"],
        "type_enc": v3["type_enc"], "balance_drain_ratio": v3["balance_drain_ratio"],
        "orig_zero_after": df["newbalanceOrig"].eq(0),
        "is_large_tx": v3["is_large_tx"],
        "dest_no_increase": df["newbalanceDest"].eq(0) & df["oldbalanceDest"].eq(0),
    })
    return out[LEGACY_COLS].astype("float32")


FEATURE_SETS = {
    "v3": None,  # FEATURE_COLS 전체
    "v3_no_balance_ratio": ["balance_drain_ratio", "orig_after_expected"],  # 실험 ②
    "legacy16": None,
    "legacy16_no_flag": ["isFlaggedFraud"],  # 실험 ①
}


def make_X(feats_v3: pd.DataFrame, feats_legacy: pd.DataFrame, name: str) -> pd.DataFrame:
    base = feats_legacy if name.startswith("legacy") else feats_v3
    drop = FEATURE_SETS[name] or []
    return base.drop(columns=drop)


# ── 데이터 ────────────────────────────────────────────────
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path, sample_frac: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["orig_first"] = df.pop("nameOrig").str[0]
    df["dest_first"] = df.pop("nameDest").str[0]
    if sample_frac < 1:
        df = df.sample(frac=sample_frac, random_state=0).sort_index()
    return df.reset_index(drop=True)


def split_indices(df: pd.DataFrame, kind: str, seed: int) -> dict[str, np.ndarray]:
    idx = np.arange(len(df))
    if kind == "time":
        # step 경계에서 자른다: 같은 step이 두 구간에 걸치지 않게
        q70, q85 = df["step"].quantile([0.70, 0.85]).to_numpy()
        s = df["step"].to_numpy()
        return {"train": idx[s <= q70], "val": idx[(s > q70) & (s <= q85)], "test": idx[s > q85]}
    y = df["isFraud"].to_numpy()
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return {"train": tr, "val": va, "test": te}


# ── 모델 ──────────────────────────────────────────────────
def fit_base(X_tr, y_tr, X_va, y_va, seed: int):
    pipe = Pipeline([
        ("u", RandomUnderSampler(sampling_strategy=0.1, random_state=seed)),
        ("o", SMOTE(sampling_strategy=0.5, random_state=seed)),
    ])
    X_res, y_res = pipe.fit_resample(X_tr, y_tr)

    xgb_m = xgb.XGBClassifier(
        n_estimators=300, max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, tree_method="hist", device="cuda", eval_metric="logloss",
        random_state=seed, n_jobs=1,
    )
    xgb_m.fit(X_res, y_res, eval_set=[(X_va, y_va)], verbose=False)
    xgb_m.set_params(device="cpu")  # 예측·서빙은 CPU (서빙 서버에 GPU 없음)

    lgbm_m = lgb.LGBMClassifier(
        n_estimators=300, max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        # ponytail: n_jobs=-1(22스레드)은 Docker에서 과다 구독으로 fit 0.3s → 115s. 다른 머신이면 다시 잴 것
        min_child_samples=20, device="cpu", n_jobs=8, random_state=seed, verbose=-1,
    )
    lgbm_m.fit(X_res, y_res, eval_X=(X_va,), eval_y=(y_va,))
    return xgb_m, lgbm_m, len(y_res), int(y_res.sum())


def pick_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]  # 마지막 점(recall=0)은 임계값이 없다
    ok = np.flatnonzero(rec >= MIN_RECALL)
    return float(thr[ok[np.argmax(prec[ok])]])  # argmax = 첫 최대 = 가장 낮은 임계값 = Recall 최대


def evaluate(y, p, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    pr_p, pr_r, _ = precision_recall_curve(y, p)
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "pr_auc_trapz": auc(pr_r, pr_p),  # 노트북 방식 (옛 수치와 비교용)
        "recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run_one(X, y, sp, seed: int):
    X_tr, X_va, X_te = (X.iloc[sp[k]] for k in ("train", "val", "test"))
    y_tr, y_va, y_te = (y[sp[k]] for k in ("train", "val", "test"))
    t0 = time.perf_counter()
    xgb_m, lgbm_m, n_res, n_res_fraud = fit_base(X_tr, y_tr, X_va, y_va, seed)

    va = {"xgb": xgb_m.predict_proba(X_va)[:, 1], "lgbm": lgbm_m.predict_proba(X_va)[:, 1]}
    te = {"xgb": xgb_m.predict_proba(X_te)[:, 1], "lgbm": lgbm_m.predict_proba(X_te)[:, 1]}

    meta_va = np.column_stack([va["xgb"], va["lgbm"]])
    meta = LogisticRegression(max_iter=1000, random_state=seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    va["stack"] = cross_val_predict(meta, meta_va, y_va, cv=cv, method="predict_proba")[:, 1]
    meta.fit(meta_va, y_va)
    te["stack"] = meta.predict_proba(np.column_stack([te["xgb"], te["lgbm"]]))[:, 1]

    results = {}
    for m in ("xgb", "lgbm", "stack"):
        thr = pick_threshold(y_va, va[m])
        results[m] = {"threshold": thr, "val": evaluate(y_va, va[m], thr), "test": evaluate(y_te, te[m], thr)}
    info = {"seconds": round(time.perf_counter() - t0, 1), "resampled_rows": n_res, "resampled_fraud": n_res_fraud}
    return results, info, (xgb_m, lgbm_m), meta


# ── 메인 ──────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--splits", nargs="+", default=["time", "random"])
    ap.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS))
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=ROOT / "ml" / "results")
    args = ap.parse_args()
    full = args.sample_frac >= 1
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    data_sha = sha256_file(args.data)
    df = load(args.data, args.sample_frac)
    y = df["isFraud"].to_numpy()
    feats_v3 = build_features(df[RAW_COLS])
    feats_legacy = legacy_features(df)
    print(f"[data] rows={len(df):,} fraud={y.mean():.5%} sha256={data_sha} ({time.perf_counter() - t0:.0f}s)", flush=True)

    runs, split_info, saved = [], {}, None
    for split in args.splits:
        for seed in args.seeds:
            sp = split_indices(df, split, seed)
            split_info.setdefault(split, {})[str(seed)] = {
                k: {"rows": len(v), "fraud": int(y[v].sum()), "fraud_rate": float(y[v].mean()),
                    "step_min": int(df["step"].iloc[v].min()), "step_max": int(df["step"].iloc[v].max())}
                for k, v in sp.items()
            }
            for fs in args.feature_sets:
                X = make_X(feats_v3, feats_legacy, fs)
                res, info, base, meta = run_one(X, y, sp, seed)
                runs.append({"split": split, "features": fs, "feature_cols": list(X.columns), "seed": seed, **info, "models": res})
                s = res["stack"]["test"]
                print(f"[{split:6s} {fs:20s} seed={seed}] stack test ROC={s['roc_auc']:.4f} PR={s['pr_auc']:.4f} "
                      f"R={s['recall']:.4f} P={s['precision']:.4f} ({info['seconds']}s)", flush=True)
                if (split, fs) == MAIN and seed == SAVE_SEED:
                    saved = (base, meta, res, list(X.columns))

    summary = summarize(runs)
    meta_block = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"path": str(args.data), "sha256": data_sha, "rows": len(df), "fraud_rate": float(y.mean()), "sample_frac": args.sample_frac},
        "threshold_rule": THRESHOLD_RULE, "seeds": args.seeds, "splits": split_info,
        "versions": versions(), "total_seconds": round(time.perf_counter() - t0, 1),
    }
    name = "metrics.json" if full else f"metrics_sample{args.sample_frac}.json"
    (args.out / name).write_text(json.dumps({"meta": meta_block, "summary": summary, "runs": runs}, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"[out] {args.out / name}")
    print(markdown_table(summary))

    if full and saved:
        save_artifacts(saved, meta_block, summary)
    elif not full:
        print("[skip] sample run: 모델·MODEL_CARD 저장 안 함")


def summarize(runs) -> list[dict]:
    rows = []
    keys = sorted({(r["split"], r["features"]) for r in runs}, key=lambda k: (k[0] != "time", list(FEATURE_SETS).index(k[1])))
    for split, fs in keys:
        group = [r for r in runs if r["split"] == split and r["features"] == fs]
        for m in ("xgb", "lgbm", "stack"):
            row = {"split": split, "features": fs, "model": m, "n_seeds": len(group)}
            for k in ("roc_auc", "pr_auc", "pr_auc_trapz", "recall", "precision", "fp", "fn"):
                v = np.array([r["models"][m]["test"][k] for r in group], dtype=float)
                row[k] = {"mean": v.mean(), "std": v.std(ddof=1) if len(v) > 1 else 0.0}
            rows.append(row)
    return rows


def markdown_table(summary) -> str:
    f = lambda d, n=4: f"{d['mean']:.{n}f} ± {d['std']:.{n}f}"
    lines = ["| 분할 | 피처 | 모델 | ROC-AUC | PR-AUC(AP) | Recall | Precision | FP | FN |", "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['split']} | {r['features']} | {r['model']} | {f(r['roc_auc'])} | {f(r['pr_auc'])} | "
                     f"{f(r['recall'])} | {f(r['precision'])} | {f(r['fp'], 0)} | {f(r['fn'], 0)} |")
    return "\n".join(lines)


def versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__,
            "xgboost": xgb.__version__, "lightgbm": lgb.__version__, "joblib": joblib.__version__}


def save_artifacts(saved, meta_block, summary):
    (xgb_m, lgbm_m), meta, res, cols = saved
    assert cols == FEATURE_COLS, cols
    model_dir = ROOT / "backend" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump((xgb_m, lgbm_m), model_dir / "base_models.pkl")  # model_loader가 기대하는 이름·형태
    joblib.dump(meta, model_dir / "meta_model.pkl")
    shas = {n: sha256_file(model_dir / n) for n in ("base_models.pkl", "meta_model.pkl")}
    manifest = {
        "model_version": "FDS_v3_time_split", "created_utc": meta_block["created_utc"],
        "files": shas, "feature_cols": FEATURE_COLS, "block_threshold": res["stack"]["threshold"],
        "threshold_rule": THRESHOLD_RULE, "train_config": {"split": MAIN[0], "features": MAIN[1], "seed": SAVE_SEED},
        "data_sha256": meta_block["data"]["sha256"],
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_model_card(manifest, meta_block, res, summary)
    print(f"[save] {model_dir}/base_models.pkl, meta_model.pkl, manifest.json, ml/MODEL_CARD.md")


def write_model_card(manifest, meta_block, res, summary):
    sp = meta_block["splits"]["time"][str(SAVE_SEED)]
    split_rows = "\n".join(f"| {k} | {v['step_min']}–{v['step_max']} | {v['rows']:,} | {v['fraud']:,} | {v['fraud_rate']:.4%} |" for k, v in sp.items())
    t = res["stack"]["test"]
    card = f"""# MODEL CARD — {manifest['model_version']}

자동 생성: `ml/train.py` ({meta_block['created_utc']}). 수치는 `ml/results/metrics.json`.

## 데이터
- PaySim `Fraud.csv` — Kaggle에서 직접 다운로드(데이터셋 버전 번호 미기록). 파일 기준으로 고정한다.
- SHA-256: `{meta_block['data']['sha256']}`
- 행 수 {meta_block['data']['rows']:,}, 사기 비율 {meta_block['data']['fraud_rate']:.3%}

## 분할 (step 기준 시간 분할: 앞 70% / 다음 15% / 마지막 15%, step 경계에서 자름)
| 구간 | step | 행 수 | 사기 | 사기 비율 |
|---|---|---|---|---|
{split_rows}

## 피처 (심사 시점에 알 수 있는 값만, `backend/app/services/features.py`)
`{', '.join(FEATURE_COLS)}`
- 거래 후 잔액, `isFlaggedFraud`, 계좌 이름 기반 피처는 쓰지 않는다.
- `hour` = step % 24 (학습) / `transaction_dt.hour` (서빙). PaySim step의 실제 시각 대응은 정의되어 있지 않다.

## 학습
- 리샘플링: train에만 RandomUnderSampler(0.1) → SMOTE(0.5)
- XGBoost (device=cuda 학습, 저장 시 cpu) · LightGBM (cpu): 노트북과 같은 하이퍼파라미터, 300 라운드, eval_set=val
- 메타: LogisticRegression, val 예측 확률로 학습
- 차단 임계값: {THRESHOLD_RULE} → **{manifest['block_threshold']:.6f}**
- 시드: 저장 모델 {SAVE_SEED} / 반복 평가 {meta_block['seeds']}

## 저장 모델의 test 성능 (시드 {SAVE_SEED}, 스태킹)
ROC-AUC {t['roc_auc']:.4f} · PR-AUC(AP) {t['pr_auc']:.4f} · Recall {t['recall']:.4f} · Precision {t['precision']:.4f} · TN {t['tn']:,} / FP {t['fp']:,} / FN {t['fn']:,} / TP {t['tp']:,}

## 시드 반복 결과 (test, 평균 ± 표본표준편차)
{markdown_table(summary)}

## 아티팩트
| 파일 | SHA-256 |
|---|---|
""" + "\n".join(f"| backend/models/{n} | `{s}` |" for n, s in manifest["files"].items()) + f"""

## 라이브러리
{', '.join(f'{k} {v}' for k, v in meta_block['versions'].items())} (전체: `ml/requirements-lock.txt`, 이미지: `ml/Dockerfile`)

## 한계
- PaySim은 시뮬레이션 데이터다. 사기 거래의 97.8%가 잔액 전액 이체(amount == oldbalanceOrg)이고 정상 거래에는 거의 없다.
  이 패턴 덕분에 점수가 높게 나오며, 실제 금융 데이터에 그대로 옮겨지지 않는다.
- 시간 분할 test 구간(후반 step)은 사기 비율이 다른 구간보다 높다. Precision·PR-AUC는 이 비율의 영향을 받는다.
- SMOTE는 이산 피처(type_enc, hour, is_large_tx)에도 보간값을 만든다 (노트북과 같은 방식 유지).
"""
    (ROOT / "ml" / "MODEL_CARD.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    main()
