"""기능 B: 생활습관 시뮬레이션 - 금연, 체중 감량 시 의료비가 얼마나 줄어드는지 비교한다."""
from common import predict_charge
from ui import ask_profile

TITLE = "생활습관 변화 시뮬레이션"
TARGET_BMI = 25.0  # 과체중 경계 기준


def build_scenarios(profile: dict) -> list[tuple[str, dict]]:
    """현재 상태에서 적용할 수 있는 시나리오만 만든다."""
    scenarios = []
    can_quit = profile["smoker"] == "yes"
    can_lose = profile["bmi"] > TARGET_BMI
    if can_quit:
        scenarios.append(("금연", {**profile, "smoker": "no"}))
    if can_lose:
        scenarios.append((f"BMI {TARGET_BMI:g}로 감량", {**profile, "bmi": TARGET_BMI}))
    if can_quit and can_lose:
        scenarios.append(("금연 + 감량", {**profile, "smoker": "no", "bmi": TARGET_BMI}))
    return scenarios


def run(bundle: dict) -> None:
    profile = ask_profile(bundle["bounds"])
    base = predict_charge(bundle, profile)
    scenarios = build_scenarios(profile)

    print("\n=== 생활습관 변화 시뮬레이션 ===")
    print(f"현재 상태 예상 연간 의료비: ${base:,.0f}")
    if not scenarios:
        print("이미 비흡연이고 BMI도 25 이하여서 시뮬레이션할 항목이 없습니다.")
        return
    print(f"{'시나리오':<14}{'예상 의료비':>14}{'절감액':>12}{'절감률':>8}")
    for name, changed in scenarios:
        cost = predict_charge(bundle, changed)
        saved = base - cost
        rate = saved / base * 100 if base else 0.0
        print(f"{name:<14}{'$' + format(cost, ',.0f'):>14}{'$' + format(saved, ',.0f'):>12}{rate:>7.1f}%")
    print("※ 통계 모델의 추정치이며, 실제로 같은 금액이 줄어든다는 뜻은 아닙니다.")
