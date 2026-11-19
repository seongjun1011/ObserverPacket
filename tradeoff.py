"""
추론 지연 vs 분류 성능 트레이드오프 실험

목표 '플로우 1건 추론 10ms 미만'을 Random Forest(트리 100개)가 넘었기 때문에,
모델 크기(트리 수·깊이)를 줄이면 지연과 Macro F1 이 각각 얼마나 변하는지 측정합니다.
비교 기준으로 Logistic Regression 과 MLP 도 같은 조건에서 함께 잽니다.

- 데이터·분할·전처리는 train.py 와 동일 (ids_core 사용, 기본: 시간 순서 블록 분할)
- 지연: 서버와 같은 조건 = 요청 1건, 스레드 1개, 표준화 포함, 300회 중앙값/p95
- 결과: <results-dir>/tradeoff.csv, <results-dir>/figures/fig_tradeoff.png

실행: python tradeoff.py --data data/cic_ids2017_merged.csv --max-per-class 50000 --split block --results-dir results_block
"""
import argparse
import csv
import os
import time

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import ids_core as core
from train import cls_metrics, latency_ms, set_font, train_mlp, batched

TREES = [5, 10, 25, 50, 100]
DEPTHS = [10, 20]
TARGET_MS = 10.0


def plot(rows, split, out_path):
    """가로 = 지연(로그 축), 세로 = Macro F1. 왼쪽 위로 갈수록 좋음. 세로 점선 = 목표 10ms"""
    # 그래프: 가로 = 지연(로그 축), 세로 = Macro F1. 왼쪽 위로 갈수록 좋음. 세로 점선 = 목표 10ms
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    colors = {"RF 깊이 10": "#eb6834", "RF 깊이 20": "#2a78d6", "LR": "#898781", "MLP": "#1baf7a"}
    x_hi = max(30, max(r["latency_median_ms"] for r in rows) * 1.6)
    ax.axvspan(TARGET_MS, x_hi, color="#d03b3b", alpha=0.05, lw=0)
    ax.axvline(TARGET_MS, color="#d03b3b", lw=1, ls="--")
    ax.text(TARGET_MS * 1.06, 0.95, "목표 10ms 초과", transform=ax.get_xaxis_transform(), color="#d03b3b", fontsize=8)
    for fam in ["RF 깊이 10", "RF 깊이 20"]:
        pts = [r for r in rows if r["family"] == fam]
        xs, ys = [r["latency_median_ms"] for r in pts], [r["macro_f1"] * 100 for r in pts]
        ax.plot(xs, ys, "-o", color=colors[fam], lw=2, ms=6, label=fam, mec="white", mew=1.5)
        dy = 8 if fam.endswith("10") else -13                      # 두 선의 라벨이 겹치지 않도록 위/아래로 나눔
        for r, x_, y_ in zip(pts, xs, ys):
            ax.annotate(f"{r['trees']}그루", (x_, y_), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.5, color="#52514e")
    for fam in ["LR", "MLP"]:
        r = [r for r in rows if r["family"] == fam][0]
        ax.plot(r["latency_median_ms"], r["macro_f1"] * 100, "s", color=colors[fam], ms=8, label=r["model"], mec="white", mew=1.5)
    ax.set_xscale("log")
    ax.set_xlim(min(r["latency_median_ms"] for r in rows) / 1.6, x_hi)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("플로우 1건 추론 지연 중앙값 (ms, 로그 축)")
    ax.set_ylabel("Macro F1 (%)")
    lo = min(r["macro_f1"] for r in rows) * 100
    ax.set_ylim(max(0, np.floor(lo) - 1), 100.3)
    ax.grid(True, color="#e1e0d9", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"지연 vs 성능 트레이드오프 (분할: {split})")
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def read_rows(path):
    """tradeoff.csv -> rows (그래프만 다시 그릴 때)"""
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            name = r["모델"]
            fam = f"RF 깊이 {r['최대 깊이']}" if name.startswith("RF") else ("LR" if name.startswith("Logistic") else "MLP")
            rows.append({"model": name, "family": fam, "trees": r["트리 수"], "macro_f1": float(r["Macro F1(%)"]) / 100,
                         "latency_median_ms": float(r["지연 중앙값(ms)"])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="병합된 CSV (--plot-only 면 불필요)")
    ap.add_argument("--split", choices=["random", "block"], default="block")
    ap.add_argument("--max-per-class", type=int, default=50000)
    ap.add_argument("--results-dir", default="results_block")
    ap.add_argument("--epochs-mlp", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot-only", action="store_true", help="실험 없이 기존 tradeoff.csv 로 그래프만 다시 그림")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.results_dir, "figures"), exist_ok=True)
    set_font()
    if args.plot_only:
        plot(read_rows(os.path.join(args.results_dir, "tradeoff.csv")), args.split, os.path.join(args.results_dir, "figures", "fig_tradeoff.png"))
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X, y_name, _ = core.load_dataset(args.data, max_per_class=args.max_per_class, seed=args.seed)
    classes = core.TARGET_LABELS
    y = y_name.map({c: i for i, c in enumerate(classes)}).values.astype(np.int64)
    tr, te = core.split_data(y, args.split, seed=args.seed)
    scaler = core.fit_scaler(X.iloc[tr])
    Z_tr, Z_te = core.transform(scaler, X.iloc[tr].values), core.transform(scaler, X.iloc[te].values)
    y_tr, y_te = y[tr], y[te]
    raw_te = X.iloc[te].values
    print(f"분할 {args.split}: 학습 {len(tr):,} / 테스트 {len(te):,}")

    rows = []

    def record(name, family, trees, depth, pred, lat, train_s, size_mb):
        m = cls_metrics(y_te, pred, classes)
        rows.append({"model": name, "family": family, "trees": trees, "max_depth": depth,
                     "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                     "min_class_f1": min(v["f1"] for v in m["per_class"].values()),
                     "latency_median_ms": lat["median_ms"], "latency_p95_ms": lat["p95_ms"],
                     "train_seconds": train_s, "model_mb": size_mb})
        r = rows[-1]
        print(f"  {name:<22s} Macro F1 {r['macro_f1'] * 100:6.2f}%  최저 클래스 F1 {r['min_class_f1'] * 100:6.2f}%  "
              f"지연 {r['latency_median_ms']:6.2f} / p95 {r['latency_p95_ms']:6.2f} ms  ({size_mb:.1f}MB)", flush=True)

    torch.set_num_threads(1)
    for depth in DEPTHS:
        for n in TREES:
            t = time.time()
            rf = RandomForestClassifier(n_estimators=n, max_depth=depth, class_weight="balanced_subsample",
                                        n_jobs=-1, random_state=args.seed).fit(Z_tr, y_tr)
            train_s = time.time() - t
            pred = rf.predict(Z_te)
            rf.n_jobs = 1
            lat = latency_ms(lambda r: rf.predict_proba(core.transform(scaler, r)), raw_te)
            nodes = sum(e.tree_.node_count for e in rf.estimators_)
            record(f"RF 트리{n} 깊이{depth}", f"RF 깊이 {depth}", n, depth, pred, lat, train_s, nodes * 48 / 1e6)

    t = time.time()
    lr = LogisticRegression(max_iter=300, class_weight="balanced").fit(Z_tr, y_tr)
    record("Logistic Regression", "LR", "", "", lr.predict(Z_te),
           latency_ms(lambda r: lr.predict_proba(core.transform(scaler, r)), raw_te), time.time() - t, lr.coef_.nbytes / 1e6)

    t = time.time()
    mlp = train_mlp(Z_tr, y_tr, len(classes), args.epochs_mlp, device, args.seed)
    train_s = time.time() - t
    pred = batched(mlp, Z_te, device).argmax(1)
    mlp_cpu = mlp.to("cpu").eval()
    with torch.no_grad():
        lat = latency_ms(lambda r: mlp_cpu(torch.from_numpy(core.transform(scaler, r))).softmax(1).numpy(), raw_te)
    record("MLP", "MLP", "", "", pred, lat, train_s, sum(p.numel() for p in mlp_cpu.parameters()) * 4 / 1e6)

    path = os.path.join(args.results_dir, "tradeoff.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["모델", "트리 수", "최대 깊이", "Macro F1(%)", "정확도(%)", "최저 클래스 F1(%)",
                    "지연 중앙값(ms)", "지연 p95(ms)", "학습시간(초)", "모델 크기(MB, 근사)"])
        for r in rows:
            w.writerow([r["model"], r["trees"], r["max_depth"], f"{r['macro_f1'] * 100:.2f}", f"{r['accuracy'] * 100:.2f}",
                        f"{r['min_class_f1'] * 100:.2f}", f"{r['latency_median_ms']:.2f}", f"{r['latency_p95_ms']:.2f}",
                        f"{r['train_seconds']:.1f}", f"{r['model_mb']:.2f}"])

    plot(rows, args.split, os.path.join(args.results_dir, "figures", "fig_tradeoff.png"))
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
