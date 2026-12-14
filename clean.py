"""clean.py — raw/따릉이_A.csv를 정제해 data/clean.csv로 저장한다.

입력: raw/따릉이_A.csv (받은 원본. 이 파일은 읽기만 하고 고치지 않는다)
출력: data/clean.csv
하면 안 되는 일: 원본 덮어쓰기, 결측값을 전체 데이터 통계로 채우기
                 (채우기는 train.py가 훈련 데이터로만 한다)
실패 시 동작: 원본이 없거나 필요한 열이 없으면 이유를 출력하고 종료한다

단계마다 몇 줄을 고쳤는지 출력한다. 이 숫자를 README 2절에 그대로 적는다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
RAW = BASE / "raw" / "따릉이_A.csv"
OUT = BASE / "data" / "clean.csv"

NEEDED = ["날짜", "요일", "대여소번호", "대여소유형", "거치대수",
          "기온", "강수량", "풍속", "담당자연락처", "대여건수", "대여수준"]

# 결함 10의 판단 기준. 정상 줄은 대여건수 약 35건 전후에서 많음/적음이 갈린다.
# 이 기준에서 크게 벗어난 줄만 모순으로 본다 (경계 근처 줄은 건드리지 않는다).
MANY_BUT_TOO_FEW = 13   # 「많음」인데 대여건수가 이 값 이하
FEW_BUT_TOO_MANY = 50   # 「적음」인데 대여건수가 이 값 이상


def report(no, title, n):
    print(f"[{no:>2}] {title}: {n}줄")


def main():
    if not RAW.exists():
        sys.exit(f"원본이 없다: {RAW}  (raw/ 폴더에 따릉이_A.csv를 넣는다)")

    # 원본 첫 줄에 BOM이 있어 utf-8-sig로 읽는다. 그냥 읽으면 첫 열 이름이 깨진다.
    df = pd.read_csv(RAW, encoding="utf-8-sig")
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        sys.exit(f"원본에 필요한 열이 없다: {missing}")
    print(f"원본: {len(df)}줄, {df.shape[1]}열\n")

    # 6. 완전 중복 줄 삭제
    # 같은 하루가 두 번 들어가면 학습과 평가에 이중으로 반영된다.
    before = len(df)
    df = df.drop_duplicates()
    report(6, "완전 중복 줄 삭제", before - len(df))

    # 7. 같은 날·같은 대여소인데 값이 다른 줄 삭제
    # 데이터 규칙은 "대여소 하나의 하루가 한 줄"이다. 두 줄의 날씨가 서로 달라
    # 어느 쪽이 맞는지 알 수 없으므로, 하나를 고르지 않고 둘 다 지운다.
    conflict = df.duplicated(["날짜", "대여소번호"], keep=False)
    report(7, "같은 날·대여소 충돌 줄 삭제", conflict.sum())
    df = df[~conflict].copy()

    # 1. 요일 표기 통일
    # 같은 요일이 '화', '화요일', 'Tue' 세 가지로 적혀 있어 범주가 21개로 갈라졌다.
    # 모델은 이 셋을 서로 다른 값으로 배우므로 한 글자로 맞춘다.
    eng = {"Mon": "월", "Tue": "화", "Wed": "수", "Thu": "목",
           "Fri": "금", "Sat": "토", "Sun": "일"}
    fixed = df["요일"].str.replace("요일", "", regex=False).replace(eng)
    report(1, "요일 표기 통일", (fixed != df["요일"]).sum())
    df["요일"] = fixed

    # 2. 기온의 '도' 글자 제거
    # '14.1도'처럼 단위가 붙은 줄 때문에 기온 열 전체가 문자로 읽혔다.
    has_unit = df["기온"].astype(str).str.contains("도")
    report(2, "기온 '도' 제거 후 숫자 변환", has_unit.sum())
    df["기온"] = pd.to_numeric(df["기온"].astype(str).str.replace("도", "", regex=False))

    # 3. 기온 -99를 결측으로
    # 나머지 기온은 -5.4~37.6도다. -99는 측정값이 아니라 "값 없음"을 숫자로 적은 것으로 본다.
    # 여기서 채우지 않는다. 채우면 테스트 데이터 정보가 섞이므로 train.py가 훈련 데이터로 채운다.
    bad_temp = df["기온"] <= -90
    report(3, "기온 -99를 결측으로", bad_temp.sum())
    df.loc[bad_temp, "기온"] = np.nan

    # 4. 강수량 결측 (확인만 한다)
    # 0으로 채우면 "비가 안 왔다"고 단정하게 된다. train.py가 훈련 데이터 중앙값으로 채운다.
    report(4, "강수량 결측 (train.py에서 채움)", df["강수량"].isna().sum())

    # 5. 거치대수 음수를 양수로
    # 같은 대여소의 다른 줄에는 같은 숫자의 양수가 있다(예: 1396번은 26과 -26).
    # 숫자는 맞고 부호만 잘못 들어간 것이므로 절댓값을 쓴다.
    neg = df["거치대수"] < 0
    report(5, "거치대수 음수를 절댓값으로", neg.sum())
    df["거치대수"] = df["거치대수"].abs()

    # 10. 대여건수와 모순되는 정답 삭제 (대여건수 열을 지우기 전에 한다)
    # 대여수준은 대여건수로 정한 값인데, 0건인데 「많음」인 줄처럼 서로 맞지 않는 줄이 있다.
    # 정답이 틀린 줄로 학습하면 모델이 틀린 규칙을 배운다.
    contra = (((df["대여수준"] == "많음") & (df["대여건수"] <= MANY_BUT_TOO_FEW)) |
              ((df["대여수준"] == "적음") & (df["대여건수"] >= FEW_BUT_TOO_MANY)))
    report(10, "대여건수와 모순되는 정답 삭제", contra.sum())
    df = df[~contra]

    # 8. 담당자연락처 열 삭제 — 휴대폰 번호는 개인정보이고 예측에 필요 없다.
    # 9. 대여건수 열 삭제 — 정답을 만든 숫자라 입력에 넣으면 답을 미리 알려 주는 셈이다(데이터 누수).
    #    앱 사용자도 그날 대여건수를 미리 알 수 없다.
    df = df.drop(columns=["담당자연락처", "대여건수"])
    print("[ 8] 담당자연락처 열 삭제 (개인정보)")
    print("[ 9] 대여건수 열 삭제 (데이터 누수)")

    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT.relative_to(BASE)} — {len(df)}줄, {df.shape[1]}열")
    print("대여수준 비율:", df["대여수준"].value_counts(normalize=True).round(3).to_dict())
    print("남은 결측:", df.isna().sum()[lambda s: s > 0].to_dict())


if __name__ == "__main__":
    main()
