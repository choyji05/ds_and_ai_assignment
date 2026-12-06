"""공통 설정과 함수 (train.py와 앱이 함께 사용한다)."""
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "insurance.csv"
MODEL_PATH = BASE_DIR / "model" / "medical_cost_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"

TARGET = "charges"
RAW_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]
NUMERIC = ["age", "bmi", "children", "smoker_obese"]
CATEGORICAL = ["sex", "smoker", "region"]
FEATURE_COLUMNS = NUMERIC + CATEGORICAL

AGE_BANDS = [(18, 29, "18-29세"), (30, 39, "30-39세"), (40, 49, "40-49세"),
             (50, 59, "50-59세"), (60, 200, "60세 이상")]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """파생 변수: 흡연자이면서 비만(BMI 30 이상)인지 여부."""
    df = df.copy()
    df["smoker_obese"] = ((df["smoker"] == "yes") & (df["bmi"] >= 30)).astype(int)
    return df


def age_band(age: float) -> str:
    for low, high, label in AGE_BANDS:
        if low <= age <= high:
            return label
    return AGE_BANDS[-1][2]


def predict_charge(bundle: dict, profile: dict) -> float:
    """프로필 한 명의 연간 의료비(USD)를 예측한다."""
    df = add_features(pd.DataFrame([profile], columns=RAW_COLUMNS))
    pred = bundle["model"].predict(df[FEATURE_COLUMNS])[0]
    return max(0.0, float(pred))
