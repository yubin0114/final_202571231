"""check.py — 제출 전 점검 (표 14.2의 검사 8개)

입력: 저장소 안의 파일들. 인자로 경로를 하나 주면 같은 결과를 그 파일에도 저장한다.
      예) python check.py check_final.txt
출력: 검사마다 한 줄에 PASS 또는 FAIL, 마지막 줄에 FAIL n개
하면 안 되는 일: 파일 고치기·지우기, 파이썬 파일 실행하기 (문법은 ast.parse로만 본다)
실패 시 동작: 파일이 없거나 읽지 못하면 그 검사를 FAIL로 표시하고 다음 검사로 넘어간다
"""
import ast
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).parent
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "raw"}

# 빈칸 표시: 아직 채우지 않은 자리로 보는 글자들
BLANK_MARKS = ["TODO", "___", "[입력]", "[출력]", "(작성 예정)"]

# 비밀키: api_key = "..." 처럼 키 이름 뒤에 따옴표 문자열을 직접 넣은 줄
SECRET = re.compile(r"(api[_-]?key|secret|token|password)\s*[=:]\s*['\"][^'\"]+['\"]", re.I)

PERSONAL_COLS = ["이름", "성명", "학번", "연락처", "전화", "휴대폰", "주소", "이메일"]
PHONE = re.compile(r"01[016789]-?\d{3,4}-?\d{4}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def files(*suffixes):
    return [p for p in BASE.rglob("*")
            if p.is_file() and p.suffix in suffixes
            and not SKIP_DIRS & set(p.relative_to(BASE).parts)]


def read(path):
    return path.read_text(encoding="utf-8-sig")


def check_readme():
    text = read(BASE / "README.md")
    left = [m for m in BLANK_MARKS if m in text]
    if "넣으면" not in text:
        return False, "「넣으면」이 들어간 문제 문장이 없다"
    return (not left), f"빈칸 표시 남음: {left}" if left else "문제 문장 있음, 빈칸 없음"


def check_data():
    path = BASE / "data" / "clean.csv"
    n = len(read(path).splitlines())
    return n >= 100, f"{n}줄"


def check_syntax():
    bad = []
    for p in files(".py"):
        try:
            ast.parse(read(p))
        except SyntaxError as e:
            bad.append(f"{p.name}:{e.lineno}")
    return (not bad), f"오류: {bad}" if bad else f".py {len(files('.py'))}개 문법 정상"


def check_evidence():
    log = BASE / "results" / "train_log.txt"
    older = ["train.py", "clean.py", "data/clean.csv"]
    late = [f for f in older if (BASE / f).stat().st_mtime > log.stat().st_mtime]
    return (not late), f"train_log.txt보다 늦게 바뀐 파일: {late}" if late else "train_log.txt가 가장 나중"


def check_wrong():
    ok = (BASE / "results" / "wrong_examples.csv").exists()
    return ok, "있음" if ok else "없음"


def check_secret():
    hits = []
    for p in files(".py", ".md", ".txt", ".toml", ".env"):
        # check.py는 위 SECRET 규칙을 정의하는 줄이 규칙 자체에 걸리므로 제외한다.
        # check_final.txt는 이 검사의 결과 파일이다.
        if p.name in ("check.py", "check_final.txt"):
            continue
        for i, line in enumerate(read(p).splitlines(), 1):
            if SECRET.search(line):
                hits.append(f"{p.name}:{i}")
    return (not hits), f"의심 줄: {hits}" if hits else "없음"


def check_personal():
    df = pd.read_csv(BASE / "data" / "clean.csv", encoding="utf-8-sig", dtype=str)
    cols = [c for c in df.columns if any(w in c for w in PERSONAL_COLS)]
    values = df.fillna("").to_string()
    found = [name for name, pat in [("휴대폰 번호", PHONE), ("이메일", EMAIL)] if pat.search(values)]
    problems = cols + found
    return (not problems), f"발견: {problems}" if problems else "열 이름·값 모두 없음"


def check_ailog():
    text = read(BASE / "AI_LOG.md")
    left = [m for m in BLANK_MARKS if m in text]
    if not text.strip():
        return False, "비어 있음"
    return (not left), f"빈칸 표시 남음: {left}" if left else "빈칸 없음"


CHECKS = [
    ("1 README", check_readme),
    ("2 데이터", check_data),
    ("3 코드 문법", check_syntax),
    ("4 실행 증거", check_evidence),
    ("5 틀린 사례", check_wrong),
    ("6 비밀키", check_secret),
    ("7 개인정보", check_personal),
    ("8 AI 기록", check_ailog),
]


def main():
    out, fails = [], 0
    for name, func in CHECKS:
        try:
            ok, detail = func()
        except Exception as e:  # 파일이 없거나 읽지 못하면 FAIL로 처리한다
            ok, detail = False, f"{type(e).__name__}: {e}"
        fails += not ok
        out.append(f"{'PASS' if ok else 'FAIL'}  {name} — {detail}")
    out.append(f"FAIL {fails}개")
    print("\n".join(out))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
