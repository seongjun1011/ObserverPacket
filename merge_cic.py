"""
CIC-IDS2017 (MachineLearningCSV) 요일별 CSV 파일들을 하나로 병합합니다.

- 열 이름 앞뒤 공백 제거, 라벨 공백 제거
- 일부 파일에 UTF-8 이 아닌 문자(예: 'Web Attack – Brute Force' 의 긴 하이픈)가 있어 latin-1 로 읽음
- 기본값: 이 프로젝트의 탐지 대상 5개 클래스(BENIGN, DDoS, PortScan, FTP-Patator, SSH-Patator)만 남김 (--keep-all 로 전체 유지)
- 월~금 순서로 이어 붙임 -> train.py 의 '--split block'(시간 순서 분할)이 의미를 가지려면 이 순서가 유지되어야 함

데이터 받는 곳: UNB CIC 의 'IDS 2017' 데이터셋 페이지(MachineLearningCSV.zip). 압축을 풀어 data/raw/ 에 CSV 들을 넣으세요.
실행: python merge_cic.py --raw data/raw --out data/cic_ids2017_merged.csv
"""
import argparse
import glob
import os

import pandas as pd

from ids_core import TARGET_LABELS

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]


# 같은 요일 안의 실제 기록 순서 (CIC-IDS2017 일정표 기준: 오전 -> 오후, 금요일 오후는 PortScan(13:55) -> DDoS(15:56)).
# 파일 이름 알파벳순으로 두면 'afternoon' 이 'morning' 보다 앞에 와서 시간 순서가 뒤집힘
PARTS = ["morning", "afternoon-infilteration", "afternoon-portscan", "afternoon-ddos", "afternoon"]


def normalize_label(s):
    """라벨 표기 통일: 원본의 'Web Attack – Brute Force' 긴 하이픈이 인코딩 과정에서 깨진 문자('ï¿½' 등)로 저장돼 있어 'Web Attack - ' 로 통일"""
    s = s.astype(str).str.replace(r"^Web Attack.*?(?=Brute Force|XSS|Sql Injection)", "Web Attack - ", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def day_key(path):
    name = os.path.basename(path).lower()
    part = next((j for j, p in enumerate(PARTS) if f"-{p}" in name), -1)   # 오전/오후 구분 없는 파일(월~수)은 그 요일 하나뿐
    for i, d in enumerate(DAYS):
        if name.startswith(d):
            return (i, part, name)
    return (len(DAYS), part, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/cic_ids2017_merged.csv")
    ap.add_argument("--keep-all", action="store_true", help="대상 5개 클래스 외 라벨도 유지")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw, "*.csv")), key=day_key)
    if not files:
        raise FileNotFoundError(f"'{args.raw}' 에 CSV 가 없습니다. MachineLearningCSV.zip 의 압축을 풀어 넣으세요.")
    first, columns, total = True, None, {}
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()
        df["Label"] = normalize_label(df["Label"])
        if columns is None:
            columns = list(df.columns)
        elif set(df.columns) != set(columns):
            raise ValueError(f"{os.path.basename(f)} 의 열이 첫 파일과 다릅니다: 차이 {set(df.columns) ^ set(columns)}")
        df = df[columns]
        if not args.keep_all:
            df = df[df["Label"].isin(TARGET_LABELS)]
        counts = df["Label"].value_counts().to_dict()
        print(f"  {os.path.basename(f)}: {len(df):,}행  {counts}")
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
        df.to_csv(args.out, mode="w" if first else "a", header=first, index=False)
        first = False
    print(f"\n병합 완료: {args.out}  합계 {sum(total.values()):,}행")
    print(f"라벨별: {total}")


if __name__ == "__main__":
    main()
