"""기능 C: 월 부담액과 위험 등급 - 월 평균 비용으로 환산하고 같은 나이대 평균과 비교한다."""
from common import age_band, predict_charge
from ui import ask_profile

TITLE = "월 부담액과 위험 등급"

# (같은 나이대 평균 대비 배율 상한, 등급)
GRADES = [(0.8, "낮음"), (1.2, "보통"), (1.8, "높음"), (float("inf"), "매우 높음")]


def grade_of(ratio: float) -> str:
    for limit, name in GRADES:
        if ratio <= limit:
            return name
    return GRADES[-1][1]


def run(bundle: dict) -> None:
    profile = ask_profile(bundle["bounds"])
    annual = predict_charge(bundle, profile)
    monthly = annual / 12

    band = age_band(profile["age"])
    avg_annual = bundle["age_band_mean"].get(band, bundle["overall_mean"])
    ratio = annual / avg_annual if avg_annual else 0.0

    print("\n=== 월 부담액과 위험 등급 ===")
    print(f"예상 연간 의료비: ${annual:,.0f}  (월 ${monthly:,.0f})")
    print(f"{band} 평균 연간 의료비: ${avg_annual:,.0f}  (월 ${avg_annual / 12:,.0f})")
    print(f"평균 대비: {ratio:.2f}배  ->  위험 등급: {grade_of(ratio)}")
    print("등급 기준: 평균의 0.8배 이하=낮음 / 1.2배 이하=보통 / 1.8배 이하=높음 / 초과=매우 높음")
