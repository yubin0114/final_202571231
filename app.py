"""app.py — 따릉이 대여 예측 앱 (Streamlit)

입력: 화면에서 받는 6개 값 (요일, 대여소 유형, 거치대 수, 기온, 강수량, 풍속)
출력: 판정, 「많음」 확률, 판단에 쓴 입력값, 범위 밖 경고, 한계 안내
하면 안 되는 일: raw/나 data/ 읽기 (배포 서버에는 없다), 입력값 저장, 개인정보 입력칸 만들기
실패 시 동작: model.joblib이 없으면 train.py를 먼저 실행하라고 표시하고 멈춘다.
              있을 수 없는 값이면 계산하지 않고 이유를 표시한다.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "results" / "model.joblib"

# 받는 범위: 이 밖의 값은 있을 수 없는 값으로 보고 계산하지 않는다(거절).
# 배운 범위(model.joblib에 저장된 훈련 데이터 최솟값~최댓값)와 다르다.
ACCEPT = {
    "거치대수": (1, 100, "개"),
    "기온": (-30.0, 45.0, "도"),
    "강수량": (0.0, 300.0, "mm"),
    "풍속": (0.0, 40.0, "m/s"),
}

# README 6절과 같은 내용이어야 한다.
LIMITS = [
    "실제 따릉이 기록이 아니라 규칙을 정해 만든 가상 데이터 552줄로 학습했다. 실제 대여소에서 시험한 적이 없다.",
    "요일, 대여소 유형, 거치대 수, 기온, 강수량, 풍속 6개만 본다. 공휴일, 행사, 미세먼지, 출퇴근 시간대는 보지 않으므로 그런 날에는 실제와 다를 수 있다.",
    "학습한 범위(기온 -5.4~36.1도, 강수량 0~38.2mm, 풍속 0.2~10.9m/s, 거치대 8~30개) 밖의 값에는 경고가 표시된다. 이때의 확률은 검증하지 않은 값이다.",
    "실제 「많음」인 날의 38%를 「적음」으로 놓쳤다. 「적음」이라는 답은 「많음」이라는 답보다 덜 믿어야 한다.",
]

st.set_page_config(page_title="따릉이 대여 예측", page_icon="🚲")
st.title("따릉이 대여 예측")
st.info("이 화면의 답은 AI 모델이 계산한 예측이다. 사람이 확인한 답이 아니다.")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("results/model.joblib이 없다. 먼저 python train.py를 실행한다.")
    st.stop()
bundle = load_bundle()

# ① 입력 받기: 단위를 함께 표시한다. 범주는 학습한 값 중에서만 고르게 한다.
# 숫자 칸에 최솟값·최댓값을 걸지 않은 이유: 잘못된 값도 입력되게 두고, ② 입력 검사에서 이유를 보여 주기 위해서다.
st.subheader("1. 조건 입력")
c1, c2 = st.columns(2)
with c1:
    day = st.selectbox("요일", ["월", "화", "수", "목", "금", "토", "일"])
    kind = st.selectbox("대여소 유형", bundle["categories"]["대여소유형"])
    docks = st.number_input("거치대 수 (개)", value=15, step=1)
with c2:
    temp = st.number_input("기온 (도, 섭씨)", value=20.0, step=0.5)
    rain = st.number_input("강수량 (mm, 하루 합계)", value=0.0, step=0.5)
    wind = st.number_input("풍속 (m/s)", value=2.0, step=0.1)

values = {"거치대수": docks, "기온": temp, "강수량": rain, "풍속": wind}

# ② 입력 검사: 받는 범위 밖이면 계산하지 않는다
errors = [f"{name} {v}{unit}: {low}~{high}{unit} 사이여야 한다."
          for name, v in values.items()
          for low, high, unit in [ACCEPT[name]]
          if not low <= v <= high]

st.subheader("2. 예측 결과")
if errors:
    st.error("있을 수 없는 값이 있어 계산하지 않았다.\n\n" + "\n\n".join(errors))
else:
    # ③ 계산
    row = pd.DataFrame([{**values, "요일": day, "대여소유형": kind}])
    row = row[bundle["num_cols"] + bundle["cat_cols"]]
    model = bundle["model"]
    prob = model.predict_proba(row)[0][list(model.classes_).index("많음")]

    # ④ 결과 표시: 단정하지 않고 확률과 함께 보여 준다. 0.5 근처는 판단을 보류한다.
    if 0.4 <= prob <= 0.6:
        st.warning(f"판단하기 어렵다. 「많음」일 확률 {prob:.2f}로 0.5에 가깝다.")
    elif prob > 0.6:
        st.success(f"대여가 「많음」일 가능성이 높다. 「많음」일 확률 {prob:.2f}")
    else:
        st.success(f"대여가 「적음」일 가능성이 높다. 「많음」일 확률 {prob:.2f}")

    # 배운 범위 밖이면 확률과 함께 경고한다(13장: 범위 밖에서는 확률이 높아도 맞는 비율이 떨어진다)
    outside = [f"{name} {values[name]} (배운 범위 {low:g}~{high:g})"
               for name, (low, high) in bundle["ranges"].items()
               if not low <= values[name] <= high]
    if outside:
        st.warning("모델이 배운 범위 밖의 값이 있다. 위 확률은 검증하지 않은 값이다.\n\n"
                   + "\n\n".join(outside))

    st.caption("판단에 쓴 입력값")
    st.table(row.T.rename(columns={0: "값"}).astype(str))

# ⑤ 한계 안내
st.subheader("3. 이 예측의 한계")
for i, text in enumerate(LIMITS, 1):
    st.markdown(f"{i}. {text}")
st.caption(f"모델: {bundle['model_name']} · 테스트 정확도 {bundle['test_accuracy']:.3f} "
           f"(입력을 보지 않고 전부 「적음」이라고 해도 0.696). 입력값은 저장하지 않는다.")
