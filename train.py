"""train.py — data/clean.csv로 기준선과 모델 두 개를 비교하고, 앱에 넣을 모델을 저장한다.

입력: data/clean.csv (clean.py의 결과)
출력: results/train_log.txt   화면 출력 전부
      results/wrong_examples.csv   앱 모델이 테스트에서 틀린 사례
      results/model.joblib   앱이 읽는 모델과 입력 범위
하면 안 되는 일: 테스트 데이터로 전처리 값(중앙값, 평균 등)을 계산하기,
                 테스트 정확도를 보고 모델을 고르기 (모델은 훈련 데이터 교차검증으로 고른다)
실패 시 동작: clean.csv가 없으면 clean.py를 먼저 실행하라고 출력하고 종료한다
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).parent
DATA = BASE / "data" / "clean.csv"
RESULTS = BASE / "results"
SEED = 42  # 나누기와 학습의 무작위성을 고정해, 다시 실행해도 같은 숫자가 나오게 한다

NUM = ["거치대수", "기온", "강수량", "풍속"]
CAT = ["요일", "대여소유형"]
TARGET = "대여수준"
LABELS = ["적음", "많음"]

lines = []


def log(text=""):
    """화면에 출력하고, 같은 내용을 train_log.txt에 저장하려고 모아 둔다."""
    print(text)
    lines.append(str(text))


def make_preprocess():
    # 숫자: 결측은 훈련 데이터 중앙값으로 채우고, 단위가 다른 값들을 표준화한다.
    # 범주: 요일·유형은 크기 순서가 없으므로 원-핫으로 바꾼다.
    #       처음 보는 범주가 들어와도 오류 없이 0으로 처리한다.
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        (OneHotEncoder(handle_unknown="ignore"), CAT),
    )


def main():
    if not DATA.exists():
        sys.exit("data/clean.csv가 없다. 먼저 python clean.py를 실행한다.")
    RESULTS.mkdir(exist_ok=True)

    df = pd.read_csv(DATA, encoding="utf-8-sig")
    X, y = df[NUM + CAT], df[TARGET]

    # 1. 훈련·테스트를 먼저 나눈다. 전처리는 모두 이 뒤에 파이프라인 안에서 훈련 데이터로만 맞춘다.
    #    stratify: 많음/적음 비율(약 3:7)을 훈련·테스트에 똑같이 유지한다.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    log(f"데이터 {len(df)}줄 → 훈련 {len(X_tr)}줄, 테스트 {len(X_te)}줄")
    log(f"훈련 정답 비율: {y_tr.value_counts(normalize=True).round(3).to_dict()}\n")

    models = {
        # 기준선: 입력을 보지 않고 가장 많은 답(적음)만 낸다. 모델은 이 숫자보다 나아야 의미가 있다.
        "기준선(전부 적음)": DummyClassifier(strategy="most_frequent"),
        "로지스틱 회귀": make_pipeline(make_preprocess(),
                                    LogisticRegression(max_iter=1000, random_state=SEED)),
        # 5장의 은닉층 모델. 은닉층 하나(뉴런 16개).
        "은닉층 신경망(MLP)": make_pipeline(make_preprocess(),
                                       MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000,
                                                     random_state=SEED)),
    }

    # 2. 학습하고 훈련·테스트 정확도와 교차검증 정확도를 한 표로 낸다.
    #    교차검증(훈련 데이터를 5조각으로 나눠 돌아가며 검증)은 앱 모델을 고르는 기준이다.
    log("=== 정확도 비교 ===")
    log(f"{'모델':<16}{'훈련':>8}{'테스트':>8}{'차이':>8}{'교차검증':>10}")
    rows = []
    for name, model in models.items():
        cv = cross_val_score(model, X_tr, y_tr, cv=5).mean()
        model.fit(X_tr, y_tr)
        tr, te = model.score(X_tr, y_tr), model.score(X_te, y_te)
        rows.append((name, tr, te, cv))
        log(f"{name:<16}{tr:>8.3f}{te:>8.3f}{tr - te:>8.3f}{cv:>10.3f}")
    log("(차이 = 훈련 - 테스트. 클수록 훈련 데이터에만 맞춘 과적합에 가깝다)\n")

    # 3. 앱 모델: 기준선을 뺀 모델 중 교차검증 정확도가 가장 높은 것
    best_name = max((r for r in rows if not r[0].startswith("기준선")), key=lambda r: r[3])[0]
    best = models[best_name]
    log(f"앱에 넣을 모델: {best_name} (교차검증 정확도가 가장 높음)\n")

    # 4. 혼동행렬: 어느 쪽으로 틀렸는지 본다
    pred = best.predict(X_te)
    cm = confusion_matrix(y_te, pred, labels=LABELS)
    log(f"=== 혼동행렬 ({best_name}, 테스트) ===")
    log(f"{'':<10}{'예측 적음':>10}{'예측 많음':>10}")
    for label, row in zip(LABELS, cm):
        log(f"{'실제 ' + label:<10}{row[0]:>10}{row[1]:>10}")
    log(f"많음을 적음으로 놓친 것: {cm[1][0]}건, 적음을 많음으로 잘못 본 것: {cm[0][1]}건\n")

    # 5. 틀린 사례 저장. 날짜·대여소번호도 남겨 어떤 날이었는지 찾아볼 수 있게 한다.
    prob = best.predict_proba(X_te)[:, list(best.classes_).index("많음")]
    wrong = df.loc[X_te.index].assign(예측=pred, 많음확률=prob.round(3))[pred != y_te]
    wrong.to_csv(RESULTS / "wrong_examples.csv", index=False, encoding="utf-8-sig")
    log(f"틀린 사례 {len(wrong)}건 → results/wrong_examples.csv")

    # 6. 모델 저장. 앱이 원본이나 clean.csv 없이 범위 밖 경고를 할 수 있도록
    #    훈련 데이터의 숫자 범위와 범주 목록도 함께 저장한다.
    bundle = {
        "model": best,
        "model_name": best_name,
        "num_cols": NUM,
        "cat_cols": CAT,
        "ranges": {c: (float(X_tr[c].min()), float(X_tr[c].max())) for c in NUM},
        "categories": {c: sorted(X_tr[c].unique().tolist()) for c in CAT},
        "test_accuracy": round(float(best.score(X_te, y_te)), 3),
    }
    joblib.dump(bundle, RESULTS / "model.joblib")
    log("모델 → results/model.joblib")
    log(f"학습 범위: {bundle['ranges']}")

    (RESULTS / "train_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("화면 출력 → results/train_log.txt")


if __name__ == "__main__":
    main()
