"""응용 SW: 저장된 모델(joblib)을 불러와 의료비 관련 3가지 기능을 제공하는 CLI 프로그램.

사용법:  python app.py [--model model/medical_cost_model.joblib]
"""
import argparse
import importlib
import sys
from pathlib import Path

import joblib

from common import MODEL_PATH

# (메뉴 번호, 기능 모듈). 모듈 파일이 아직 없으면 메뉴에서 빠진다(기능별로 나눠 커밋하기 위함).
FEATURE_MODULES = [("1", "feature_a_predict"), ("2", "feature_b_simulate"), ("3", "feature_c_burden")]


def load_features() -> list:
    loaded = []
    for key, name in FEATURE_MODULES:
        try:
            loaded.append((key, importlib.import_module(name)))
        except ModuleNotFoundError as err:
            if err.name != name:
                raise
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    if not args.model.exists():
        sys.exit(f"모델 파일이 없습니다: {args.model}\n먼저 `python train.py`로 모델을 만들어 주세요.")
    bundle = joblib.load(args.model)
    features = load_features()
    metrics = bundle["metrics"]

    print("=" * 46)
    print(" 의료비 예측 서비스")
    print(f" 모델: {bundle['model_name']} (테스트 R² {metrics['test_r2']:.3f})")
    print("=" * 46)

    try:
        while True:
            print()
            for key, module in features:
                print(f" {key}. {module.TITLE}")
            print(" 0. 종료")
            choice = input("메뉴 선택: ").strip()
            if choice == "0":
                break
            module = dict(features).get(choice)
            if module is None:
                print("메뉴에 있는 번호를 입력해 주세요.")
                continue
            module.run(bundle)
    except (KeyboardInterrupt, EOFError):
        print()
    print("프로그램을 종료합니다.")


if __name__ == "__main__":
    main()
