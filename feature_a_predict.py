"""기능 A: 연간 의료비 예측 - 입력한 정보로 1년 동안의 예상 의료비를 계산한다."""
from common import predict_charge
from ui import ask_profile

TITLE = "연간 의료비 예측"


def run(bundle: dict) -> None:
    profile = ask_profile(bundle["bounds"])
    annual = predict_charge(bundle, profile)
    rmse = bundle["metrics"]["test_rmse"]
    print("\n=== 연간 의료비 예측 결과 ===")
    print(f"예상 연간 의료비: ${annual:,.0f}")
    print(f"(모델 평균 오차 수준: 약 ±${rmse:,.0f})")
