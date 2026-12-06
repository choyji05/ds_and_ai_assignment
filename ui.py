"""터미널 입력 도우미 (입력값 검사 포함)."""

REGIONS = {"1": ("northeast", "북동부"), "2": ("northwest", "북서부"),
           "3": ("southeast", "남동부"), "4": ("southwest", "남서부")}


def ask_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        text = input(f"{prompt} ({lo}~{hi}): ").strip()
        try:
            value = int(text)
        except ValueError:
            print("  숫자(정수)로 입력해 주세요.")
            continue
        if lo <= value <= hi:
            return value
        print(f"  {lo}~{hi} 사이의 값을 입력해 주세요.")


def ask_float(prompt: str, lo: float, hi: float) -> float:
    while True:
        text = input(f"{prompt} ({lo:g}~{hi:g}): ").strip()
        try:
            value = float(text)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if lo <= value <= hi:
            return value
        print(f"  {lo:g}~{hi:g} 사이의 값을 입력해 주세요.")


def ask_yes_no(prompt: str) -> bool:
    while True:
        text = input(f"{prompt} (y/n): ").strip().lower()
        if text in ("y", "yes", "예", "ㅇ"):
            return True
        if text in ("n", "no", "아니오", "ㄴ"):
            return False
        print("  y 또는 n으로 입력해 주세요.")


def ask_profile(bounds: dict) -> dict:
    """사용자 프로필(나이, 성별, BMI, 자녀 수, 흡연, 지역)을 입력받는다."""
    age_lo, age_hi = bounds["age"]
    print("\n--- 정보 입력 ---")
    age = ask_int("나이", age_lo, age_hi)
    sex = "male" if ask_yes_no("남성입니까?") else "female"
    height = ask_float("키(cm)", 120, 220)
    weight = ask_float("몸무게(kg)", 30, 250)
    bmi = round(weight / (height / 100) ** 2, 1)
    lo, hi = bounds["bmi"]
    print(f"  계산된 BMI: {bmi}")
    if not lo <= bmi <= hi:
        print(f"  ※ 학습 데이터의 BMI 범위({lo:g}~{hi:g})를 벗어나 예측이 부정확할 수 있습니다.")
    children = ask_int("부양 자녀 수", *bounds["children"])
    smoker = "yes" if ask_yes_no("흡연자입니까?") else "no"
    print("  지역: " + ", ".join(f"{k}={v[1]}" for k, v in REGIONS.items()) + " (데이터가 미국 4개 지역 기준)")
    while True:
        key = input("지역 번호: ").strip()
        if key in REGIONS:
            region = REGIONS[key][0]
            break
        print("  1~4 중에서 선택해 주세요.")
    return {"age": age, "sex": sex, "bmi": bmi, "children": children,
            "smoker": smoker, "region": region}
