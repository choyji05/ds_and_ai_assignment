# 의료비 예측 서비스 (데이터과학과인공지능 과제)

개인의 나이, BMI, 흡연 여부 등으로 연간 의료비를 예측하고, 이를 활용한 3가지 기능을 제공하는 터미널(CLI) 프로그램입니다.

## 구성

| 파일 | 역할 |
|---|---|
| `train.py` | 모델 생성 코드. 전처리, 알고리즘 4종 비교, 하이퍼파라미터 튜닝 후 `joblib`으로 저장 |
| `app.py` | 응용 SW. 저장된 모델을 `joblib.load`로 불러와 메뉴 제공 |
| `feature_a_predict.py` | 기능 A: 연간 의료비 예측 |
| `feature_b_simulate.py` | 기능 B: 금연·체중 감량 시뮬레이션 |
| `feature_c_burden.py` | 기능 C: 월 부담액과 위험 등급 |
| `common.py`, `ui.py` | 공통 설정·함수, 입력 도우미 |

## 실행 방법

```bash
pip install -r requirements.txt
# data/insurance.csv 를 준비한다 (아래 데이터 출처 참고)
python train.py      # 모델 생성 -> model/medical_cost_model.joblib, outputs/ 에 그래프와 성능표 저장
python app.py        # 서비스 실행
```

## 데이터 출처

Kaggle "Medical Cost Personal Datasets" (`insurance.csv`, 1,338행: age, sex, bmi, children, smoker, region, charges).
다운로드 후 `data/insurance.csv`에 두세요. 

- 출처: Miri Choi, [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance), Kaggle (원 출처: Brett Lantz, *Machine Learning with R*, Packt Publishing)
- 라이선스: 이 레포의 `data/insurance.csv`는 위 데이터를 그대로 담고 있으며, 원본과 같이 [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/)을 따르고 개별 내용은 [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/)을 따릅니다.

## 기능별 커밋 순서 (예시)

각 단계마다 `git add` -> `git commit` -> `git push` 합니다. 기능 파일이 없어도 `app.py`는 동작하도록 만들어서 단계마다 실행 가능합니다.

1. `common.py`, `train.py`, `requirements.txt`, `README.md`, `data/insurance.csv`, 생성된 `model/`
   - 메시지: `모델 생성: 의료비 데이터 전처리, 4개 알고리즘 비교, GridSearchCV 튜닝, joblib 저장`
2. `ui.py`, `app.py`, `feature_a_predict.py`
   - 메시지: `기능 A: 나이, BMI, 흡연 여부 등을 입력받아 연간 의료비를 예측하는 기능과 메뉴 추가`
3. `feature_b_simulate.py`
   - 메시지: `기능 B: 금연, BMI 25 감량 시나리오별 예상 의료비와 절감액을 비교하는 시뮬레이션 추가`
4. `feature_c_burden.py`
   - 메시지: `기능 C: 월 부담액 환산 및 나이대 평균 대비 위험 등급 판정 기능 추가`
