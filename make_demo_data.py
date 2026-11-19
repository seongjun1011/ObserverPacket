"""
합성(가짜) 데모 데이터 생성기 - 코드가 끝까지 도는지 확인하는 용도입니다.

!!! 이 데이터로 얻은 성능 수치는 실제 CIC-IDS2017 성능이 아니며, 보고서·발표에 성능으로 쓰면 안 됩니다. !!!

CIC-IDS2017 (MachineLearningCSV) 과 같은 열 이름(78개 피처 + Label)을 흉내 내어,
class 별로 일부 피처의 분포가 다르도록 무작위로 만듭니다. (결측/무한대/중복 행도 일부러 섞어 정제 코드를 시험)

실행: python make_demo_data.py --out data/demo_synthetic.csv --scale 1.0
"""
import argparse

import numpy as np
import pandas as pd

FEATURES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max",
    "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags",
    "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s",
    "Bwd Packets/s", "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance", "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length.1", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init_Win_bytes_forward",
    "Init_Win_bytes_backward", "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]
assert len(FEATURES) == 78


def make_block(rng, label, n, mu, sigma, shift, port_fn, flag_rates):
    cols = {}
    for j, name in enumerate(FEATURES):
        cols[name] = np.exp(rng.normal(mu[j] + shift[j], sigma[j], n))
    cols["Destination Port"] = port_fn(n)
    for name, lam in flag_rates.items():
        cols[name] = rng.poisson(lam, n).astype(float)
    df = pd.DataFrame(cols)
    df["Label"] = label
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo_synthetic.csv")
    ap.add_argument("--scale", type=float, default=1.0, help="행 수 배율 (1.0 = 약 3.5만 행)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    nf = len(FEATURES)
    mu, sigma = rng.uniform(1, 8, nf), rng.uniform(0.6, 1.4, nf)

    def shifts(k, lo, hi):
        s = np.zeros(nf)
        idx = rng.choice(nf, k, replace=False)
        s[idx] = rng.choice([-1, 1], k) * rng.uniform(lo, hi, k)
        return s

    zero = np.zeros(nf)
    benign_b = shifts(10, 0.6, 1.2)                           # 정상 트래픽의 두 번째 모드 (정상도 한 가지 모양이 아니도록)
    sh = {"DDoS": shifts(16, 0.8, 2.2), "PortScan": shifts(16, 0.8, 2.2),
          "FTP-Patator": shifts(14, 0.7, 1.8), "SSH-Patator": shifts(14, 0.7, 1.8)}
    web = lambda n: rng.choice([80, 443, 53, 8080, 443, 80, 8443], n)
    n = lambda base: int(base * args.scale)
    blocks = [
        make_block(rng, "BENIGN", n(9000), mu, sigma, zero, web, {"SYN Flag Count": 0.3, "ACK Flag Count": 3, "RST Flag Count": 0.05}),
        make_block(rng, "BENIGN", n(4000), mu, sigma, benign_b, web, {"SYN Flag Count": 0.4, "ACK Flag Count": 2, "RST Flag Count": 0.1}),
        make_block(rng, "FTP-Patator", n(1500), mu, sigma, sh["FTP-Patator"], lambda k: np.full(k, 21), {"SYN Flag Count": 0.5, "ACK Flag Count": 5, "PSH Flag Count": 3}),
        make_block(rng, "SSH-Patator", n(1500), mu, sigma, sh["SSH-Patator"], lambda k: np.full(k, 22), {"SYN Flag Count": 0.5, "ACK Flag Count": 6, "PSH Flag Count": 4}),
        make_block(rng, "BENIGN", n(5000), mu, sigma, zero, web, {"SYN Flag Count": 0.3, "ACK Flag Count": 3, "RST Flag Count": 0.05}),
        make_block(rng, "PortScan", n(6000), mu, sigma, sh["PortScan"], lambda k: rng.integers(1, 65536, k), {"SYN Flag Count": 1, "ACK Flag Count": 0.2, "RST Flag Count": 1.5}),
        make_block(rng, "DDoS", n(6000), mu, sigma, sh["DDoS"], lambda k: np.full(k, 80), {"SYN Flag Count": 2, "ACK Flag Count": 4, "RST Flag Count": 0.1}),
        make_block(rng, "BENIGN", n(4000), mu, sigma, benign_b, web, {"SYN Flag Count": 0.4, "ACK Flag Count": 2, "RST Flag Count": 0.1}),
    ]
    df = pd.concat(blocks, ignore_index=True)
    # 정제 코드 시험용: 무한대/결측/중복 행 섞기
    bad = rng.choice(len(df), int(len(df) * 0.004), replace=False)
    df.loc[bad[: len(bad) // 2], "Flow Bytes/s"] = np.inf
    df.loc[bad[len(bad) // 2:], "Flow Packets/s"] = np.nan
    dup = df.sample(int(len(df) * 0.01), random_state=args.seed)
    df = pd.concat([df, dup], ignore_index=True)
    df.columns = [" " + c if c != "Label" else " Label" for c in df.columns]    # 원본 CSV 처럼 열 이름 앞에 공백
    df.to_csv(args.out, index=False)
    print(f"저장: {args.out}  ({len(df):,}행, 피처 {nf}개 + Label)  ※ 합성 데이터 - 성능 수치로 사용 금지")


if __name__ == "__main__":
    main()
