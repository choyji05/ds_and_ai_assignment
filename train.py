"""모델 생성 코드: 연간 의료비(charges) 회귀 모델을 학습하고 joblib으로 저장한다.

사용법:  python train.py [--data data/insurance.csv] [--model-out model/medical_cost_model.joblib]
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (AGE_BANDS, CATEGORICAL, DATA_PATH, FEATURE_COLUMNS, MODEL_PATH,
                    NUMERIC, OUTPUT_DIR, RAW_COLUMNS, TARGET, add_features, age_band)

SEED = 42


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing_cols = set(RAW_COLUMNS + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"필요한 열이 없습니다: {sorted(missing_cols)}")
    print(f"원본 {len(df)}행, 결측치 {int(df.isna().sum().sum())}개")
    df = df.dropna()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)  # 분할 전에 중복 제거(데이터 누수 방지)
    print(f"중복 행 {before - len(df)}개 제거 -> {len(df)}행")
    return df


def explore(df: pd.DataFrame) -> None:
    """탐색적 분석: 요약 통계를 출력하고 그림을 저장한다."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    print("\n[기초 통계]")
    print(df.describe().round(2).to_string())
    print("\n[흡연 여부별 평균 의료비]")
    print(df.groupby("smoker")[TARGET].agg(["count", "mean", "median"]).round(0).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.histplot(df[TARGET], bins=40, ax=axes[0])
    axes[0].set_title("Distribution of charges")
    sns.boxplot(data=df, x="smoker", y=TARGET, ax=axes[1])
    axes[1].set_title("Charges by smoker")
    sns.scatterplot(data=df, x="bmi", y=TARGET, hue="smoker", alpha=0.6, ax=axes[2])
    axes[2].set_title("BMI vs charges")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "eda_overview.png", dpi=150)
    plt.close(fig)

    corr_df = add_features(df)
    corr_df["smoker_flag"] = (corr_df["smoker"] == "yes").astype(int)
    cols = ["age", "bmi", "children", "smoker_flag", "smoker_obese", TARGET]
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr_df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "eda_correlation.png", dpi=150)
    plt.close()


def build_pipeline(model) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def candidate_models() -> dict:
    return {
        "LinearRegression": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "RandomForest": (
            RandomForestRegressor(random_state=SEED, n_jobs=-1),
            {"model__n_estimators": [200, 400],
             "model__max_depth": [4, 6, 8, None],
             "model__min_samples_leaf": [2, 5, 10]},
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=SEED),
            {"model__n_estimators": [100, 200, 300],
             "model__learning_rate": [0.03, 0.05, 0.1],
             "model__max_depth": [2, 3, 4],
             "model__subsample": [0.8, 1.0]},
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    df = load_data(args.data)
    explore(df)

    data = add_features(df)
    X, y = data[FEATURE_COLUMNS], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"\n학습 {len(X_train)}행 / 테스트 {len(X_test)}행")

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = [], {}
    for name, (model, grid) in candidate_models().items():
        search = GridSearchCV(build_pipeline(model), grid, cv=cv, scoring="r2", n_jobs=-1)
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        row = {
            "model": name,
            "cv_r2": search.best_score_,
            "test_r2": r2_score(y_test, pred),
            "test_mae": mean_absolute_error(y_test, pred),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        }
        results.append(row)
        fitted[name] = search.best_estimator_
        print(f"{name:18s} CV R2={row['cv_r2']:.3f} | Test R2={row['test_r2']:.3f} "
              f"MAE={row['test_mae']:.0f} RMSE={row['test_rmse']:.0f}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # 최종 모델은 교차검증 점수로 고른다(테스트 점수로 고르면 평가가 낙관적이 된다).
    best = max(results, key=lambda r: r["cv_r2"])
    model = fitted[best["model"]]
    print(f"\n최종 모델: {best['model']} {best['best_params']}")
    print(f"테스트 R2 = {best['test_r2']:.3f}  ({'목표 80% 달성' if best['test_r2'] >= 0.8 else '목표 80% 미달'})")

    pred = model.predict(X_test)
    plt.figure(figsize=(5.5, 5))
    plt.scatter(y_test, pred, alpha=0.5)
    lim = [0, max(y_test.max(), pred.max())]
    plt.plot(lim, lim, "r--")
    plt.xlabel("Actual charges")
    plt.ylabel("Predicted charges")
    plt.title(f"{best['model']} (R2={best['test_r2']:.3f})")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "pred_vs_actual.png", dpi=150)
    plt.close()

    imp = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=SEED, scoring="r2")
    imp_df = pd.Series(imp.importances_mean, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\n[변수 중요도(순열 중요도, R2 감소량)]")
    print(imp_df.round(3).to_string())

    # 앱에서 쓸 참고 정보: 입력 범위, 나이대별 평균 의료비
    band = df["age"].apply(age_band)
    bundle = {
        "model": model,
        "model_name": best["model"],
        "best_params": best["best_params"],
        "metrics": {k: float(best[k]) for k in ("cv_r2", "test_r2", "test_mae", "test_rmse")},
        "bounds": {"age": (int(df["age"].min()), int(df["age"].max())),
                   "bmi": (float(df["bmi"].min()), float(df["bmi"].max())),
                   "children": (int(df["children"].min()), int(df["children"].max()))},
        "age_band_mean": {label: float(df.loc[band == label, TARGET].mean())
                          for _, _, label in AGE_BANDS if (band == label).any()},
        "overall_mean": float(df[TARGET].mean()),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model_out)
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps({"model": best["model"], **bundle["metrics"], "all": results},
                   ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n모델 저장 완료: {args.model_out}")


if __name__ == "__main__":
    main()
