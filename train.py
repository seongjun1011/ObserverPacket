"""
학습 + 성능 비교 평가 스크립트

[실험 A] 공격 유형 분류 모델 비교 (지도학습): Logistic Regression(기준선) vs MLP vs Random Forest
[실험 B] 이상 탐지 모델 비교 (비지도, 정상 트래픽만 학습): Isolation Forest vs Autoencoder
[평가]   Precision / Recall / F1-Score / 추론 지연시간(ms), 혼동 행렬, ROC 곡선, 피처 중요도
[저장]   models/  : 서버(app.py)가 쓰는 모델·스케일러·메타정보, 시뮬레이터용 테스트 샘플
         results/ : 지표 표(csv, json)와 그래프(png) -> 보고서·발표 자료에 그대로 사용

실행 예:
  python train.py --data data/cic_ids2017_merged.csv                  # 무작위 분할 (80:20)
  python train.py --data data/cic_ids2017_merged.csv --split block    # 시간 순서 블록 분할 (더 엄격)
  python train.py --data data/demo_synthetic.csv --max-per-class 5000 # 합성 데이터로 코드 동작만 확인
"""
import argparse
import csv
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, TensorDataset

import ids_core as core


def set_font():
    """그래프 한글 깨짐 방지: 설치된 한글 폰트를 자동으로 찾아 지정"""
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for c in ["NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
        if c in names:
            plt.rcParams["font.family"] = c
            break
    plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def latency_ms(fn, rows, n=300):
    """행 1개씩 n번 호출해 지연시간(ms) 중앙값/95백분위 측정 (프로세스 내부, 네트워크 제외)"""
    n = min(n, len(rows))
    fn(rows[:1])                                              # 워밍업
    ts = []
    for i in range(n):
        t = time.perf_counter()
        fn(rows[i:i + 1])
        ts.append((time.perf_counter() - t) * 1000)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


def cls_metrics(y_true, y_pred, classes):
    rep = classification_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes,
                                output_dict=True, zero_division=0)
    return {"accuracy": rep["accuracy"],
            "macro_precision": rep["macro avg"]["precision"],
            "macro_recall": rep["macro avg"]["recall"],
            "macro_f1": rep["macro avg"]["f1-score"],
            "per_class": {c: {"precision": rep[c]["precision"], "recall": rep[c]["recall"],
                              "f1": rep[c]["f1-score"], "support": int(rep[c]["support"])} for c in classes}}


@torch.no_grad()
def batched(model, Z, device, bs=8192, fn=None):
    model.eval()
    out = []
    for i in range(0, len(Z), bs):
        x = torch.from_numpy(Z[i:i + bs]).to(device)
        out.append((fn(model, x) if fn else model(x)).cpu())
    return torch.cat(out).numpy()


def train_mlp(Z_tr, y_tr, n_classes, epochs, device, seed):
    set_seed(seed)
    model = core.TrafficMLP(Z_tr.shape[1], n_classes).to(device)
    cnt = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    weight = torch.tensor(len(y_tr) / (n_classes * np.maximum(cnt, 1)), device=device)   # 클래스 불균형 보정 가중치
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.from_numpy(Z_tr), torch.from_numpy(y_tr.astype(np.int64))),
                        batch_size=1024, shuffle=True)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
        print(f"    [MLP] 에폭 {ep + 1}/{epochs}  손실 {tot / len(y_tr):.4f}", flush=True)
    return model


def train_autoencoder(Z_benign, epochs, device, seed):
    set_seed(seed)
    model = core.TrafficAutoencoder(Z_benign.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(Z_benign)), batch_size=512, shuffle=True)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        print(f"    [AE] 에폭 {ep + 1}/{epochs}  복원 손실 {tot / len(Z_benign):.5f}", flush=True)
    return model


def ae_scores(model, Z, device):
    return batched(model, Z, device, fn=lambda m, x: torch.mean((m(x) - x) ** 2, dim=1))


def anomaly_metrics(score_benign_train, score_test, is_attack, y_test_names, attack_names):
    """정상 학습 데이터 점수의 95백분위를 기준값으로 삼아 '기준값 초과 = 이상'으로 판정"""
    thr = float(np.percentile(score_benign_train, 95))
    pred = score_test > thr
    p, r, f1, _ = precision_recall_fscore_support(is_attack, pred, average="binary", zero_division=0)
    return {"threshold": thr,
            "roc_auc": float(roc_auc_score(is_attack, score_test)),
            "pr_auc": float(average_precision_score(is_attack, score_test)),
            "precision": float(p), "recall": float(r), "f1": float(f1),
            "false_positive_rate": float(pred[~is_attack].mean()),
            "recall_by_attack": {a: float(pred[y_test_names == a].mean()) for a in attack_names}}


# ----------------------------------------------------------------------- 그래프
def fig_confusion(cm, classes, path, title):
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j] * 100:.1f}%\n({cm[i, j]:,})", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("예측")
    ax.set_ylabel("실제")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_f1_compare(results, classes, path):
    names = list(results)
    labels = classes + ["Macro 평균"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [results[n]["per_class"][c]["f1"] * 100 for c in classes] + [results[n]["macro_f1"] * 100]
        ax.bar(np.arange(len(labels)) + (i - (len(names) - 1) / 2) * w, vals, w, label=n)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    lo = min(min(results[n]["per_class"][c]["f1"] for c in classes) for n in names) * 100
    ax.set_ylim(max(0, np.floor(lo / 10) * 10 - 10), 101)
    ax.set_ylabel("F1-Score (%)")
    ax.set_title("공격 유형 분류: 모델별 클래스 F1-Score")
    ax.legend(loc="lower center", ncol=len(names), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_roc(curves, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("이상 탐지 ROC (정상 vs 공격)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_ae_dist(score_test, y_names, classes, thr, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(np.log10(max(score_test.min(), 1e-8)), np.log10(score_test.max()), 60)
    for c in classes:
        s = score_test[y_names == c]
        if len(s):
            ax.hist(np.log10(np.maximum(s, 1e-8)), bins=bins, alpha=0.5, density=True, label=c)
    ax.axvline(np.log10(thr), color="k", ls="--", label="기준값(정상 95백분위)")
    ax.set_xlabel("오토인코더 복원 오차 (log10 MSE)")
    ax.set_ylabel("밀도")
    ax.set_title("클래스별 복원 오차 분포")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_importance(imp, names, path, k=15):
    idx = np.argsort(imp)[::-1][:k][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.barh([names[i] for i in idx], imp[idx], color="tab:blue")
    ax.set_xlabel("Random Forest 피처 중요도")
    ax.set_title(f"상위 {k}개 피처")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="병합된 CSV 경로 (merge_cic.py 결과 또는 make_demo_data.py 결과)")
    ap.add_argument("--split", choices=["random", "block"], default="random")
    ap.add_argument("--max-per-class", type=int, default=0, help="클래스당 최대 행 수 (0=전부 사용)")
    ap.add_argument("--epochs-ae", type=int, default=15)
    ap.add_argument("--epochs-mlp", type=int, default=10)
    ap.add_argument("--rf-trees", type=int, default=100)
    ap.add_argument("--rf-depth", type=int, default=20, help="RF 트리 최대 깊이 (서버용 경량 모델: --rf-trees 50 --rf-depth 10)")
    ap.add_argument("--skip-lr", action="store_true", help="Logistic Regression 건너뛰기 (대용량에서 느릴 때)")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    fig_dir = os.path.join(args.results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    set_font()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"장치: {device}")

    # ---------- 1. 데이터 ----------
    print("[1/6] 데이터 불러오기·정제·분할")
    X, y_name, info = core.load_dataset(args.data, max_per_class=args.max_per_class, seed=args.seed)
    classes = core.TARGET_LABELS
    y = y_name.map({c: i for i, c in enumerate(classes)}).values.astype(np.int64)
    feature_names = list(X.columns)
    print(f"  원본 {info['rows_raw']:,}행 -> 대상 라벨 {info['rows_target_labels']:,} -> 결측/무한대 제거 "
          f"{info['rows_after_dropna']:,} -> 중복 제거 {info['rows_after_dedup']:,}")
    print(f"  사용 클래스별 행 수: {info['counts']}  | 피처 {len(feature_names)}개 | 분할 방식: {args.split}")
    tr, te = core.split_data(y, args.split, seed=args.seed)
    scaler = core.fit_scaler(X.iloc[tr])                       # 스케일러는 '학습 구간'에서만 통계를 계산 (누수 방지)
    Z_tr, Z_te = core.transform(scaler, X.iloc[tr].values), core.transform(scaler, X.iloc[te].values)
    y_tr, y_te = y[tr], y[te]
    y_te_name = np.array(classes)[y_te]
    is_attack_te = y_te != 0
    benign_id = classes.index(core.BENIGN)
    print(f"  학습 {len(tr):,}행 / 테스트 {len(te):,}행")

    results, timing = {}, {}
    raw_te = X.iloc[te].values

    # ---------- 2. 실험 A: 분류 모델 비교 ----------
    print("[2/6] 실험 A: 공격 유형 분류 (LR vs MLP vs RF)")
    if not args.skip_lr:
        t = time.time()
        lr = LogisticRegression(max_iter=300, class_weight="balanced")
        lr.fit(Z_tr, y_tr)
        timing["Logistic Regression"] = time.time() - t
        results["Logistic Regression"] = cls_metrics(y_te, lr.predict(Z_te), classes)
        results["Logistic Regression"]["latency"] = latency_ms(lambda r: lr.predict_proba(core.transform(scaler, r)), raw_te)
        print(f"  Logistic Regression 완료 ({timing['Logistic Regression']:.0f}초)")

    t = time.time()
    mlp = train_mlp(Z_tr, y_tr, len(classes), args.epochs_mlp, device, args.seed)
    timing["MLP"] = time.time() - t
    mlp_pred = batched(mlp, Z_te, device).argmax(1)
    results["MLP"] = cls_metrics(y_te, mlp_pred, classes)
    mlp_cpu = mlp.to("cpu").eval()
    torch.set_num_threads(1)
    results["MLP"]["latency"] = latency_ms(
        lambda r: mlp_cpu(torch.from_numpy(core.transform(scaler, r))).argmax(1).numpy(), raw_te)

    t = time.time()
    rf = RandomForestClassifier(n_estimators=args.rf_trees, max_depth=args.rf_depth, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=args.seed)
    rf.fit(Z_tr, y_tr)
    timing["Random Forest"] = time.time() - t
    rf_pred = rf.predict(Z_te)
    results["Random Forest"] = cls_metrics(y_te, rf_pred, classes)
    rf.n_jobs = 1                                              # 서버와 같은 조건(요청 1건, 스레드 1개)으로 지연시간 측정
    results["Random Forest"]["latency"] = latency_ms(lambda r: rf.predict_proba(core.transform(scaler, r)), raw_te)
    for n in results:
        results[n]["train_seconds"] = timing[n]
        m = results[n]
        print(f"  {n:<20s} 정확도 {m['accuracy'] * 100:.2f}%  Macro P/R/F1 {m['macro_precision'] * 100:.2f}/"
              f"{m['macro_recall'] * 100:.2f}/{m['macro_f1'] * 100:.2f}%  지연 {m['latency']['median_ms']:.2f}ms(중앙값)")
    cm = confusion_matrix(y_te, rf_pred, labels=list(range(len(classes))))

    # ---------- 3. 실험 B: 이상 탐지 비교 ----------
    print("[3/6] 실험 B: 이상 탐지 (Isolation Forest vs Autoencoder, 정상 트래픽만 학습)")
    Z_benign = Z_tr[y_tr == benign_id]
    attack_names = [c for c in classes if c != core.BENIGN]
    anomaly, curves = {}, {}

    t = time.time()
    iso_train = Z_benign if len(Z_benign) <= 200_000 else Z_benign[np.random.RandomState(args.seed).choice(len(Z_benign), 200_000, replace=False)]
    iso = IsolationForest(n_estimators=100, random_state=args.seed, n_jobs=-1).fit(iso_train)
    s_iso_b, s_iso_te = -iso.score_samples(Z_benign), -iso.score_samples(Z_te)     # 값이 클수록 이상
    anomaly["Isolation Forest"] = anomaly_metrics(s_iso_b, s_iso_te, is_attack_te, y_te_name, attack_names)
    anomaly["Isolation Forest"]["train_seconds"] = time.time() - t
    fpr, tpr, _ = roc_curve(is_attack_te, s_iso_te)
    curves["Isolation Forest"] = (fpr, tpr, anomaly["Isolation Forest"]["roc_auc"])

    t = time.time()
    ae = train_autoencoder(Z_benign, args.epochs_ae, device, args.seed)
    s_ae_b, s_ae_te = ae_scores(ae, Z_benign, device), ae_scores(ae, Z_te, device)
    anomaly["Autoencoder"] = anomaly_metrics(s_ae_b, s_ae_te, is_attack_te, y_te_name, attack_names)
    anomaly["Autoencoder"]["train_seconds"] = time.time() - t
    fpr, tpr, _ = roc_curve(is_attack_te, s_ae_te)
    curves["Autoencoder"] = (fpr, tpr, anomaly["Autoencoder"]["roc_auc"])
    ae_cpu = ae.to("cpu").eval()
    anomaly["Autoencoder"]["latency"] = latency_ms(
        lambda r: torch.mean((ae_cpu(torch.from_numpy(core.transform(scaler, r))) - torch.from_numpy(core.transform(scaler, r))) ** 2).item(),
        raw_te)
    for n, m in anomaly.items():
        print(f"  {n:<18s} ROC-AUC {m['roc_auc']:.4f}  PR-AUC {m['pr_auc']:.4f}  P/R/F1 {m['precision'] * 100:.2f}/"
              f"{m['recall'] * 100:.2f}/{m['f1'] * 100:.2f}%  정상 오탐률 {m['false_positive_rate'] * 100:.2f}%")

    # ---------- 4. 산출물 저장 ----------
    print("[4/6] 서버용 모델·시뮬레이터용 테스트 샘플 저장")
    ae_threshold = anomaly["Autoencoder"]["threshold"]
    joblib.dump(scaler, os.path.join(args.models_dir, "scaler.joblib"))
    joblib.dump(rf, os.path.join(args.models_dir, "rf_classifier.joblib"), compress=3)
    torch.save({"state_dict": ae_cpu.state_dict(), "input_dim": Z_tr.shape[1], "threshold": ae_threshold},
               os.path.join(args.models_dir, "autoencoder.pt"))
    torch.save({"state_dict": mlp_cpu.state_dict(), "input_dim": Z_tr.shape[1], "n_classes": len(classes)},
               os.path.join(args.models_dir, "mlp_classifier.pt"))      # 서버에서 RF 대신 MLP 를 고를 수 있도록 저장
    core.save_meta(args.models_dir, {
        "classes": classes, "feature_names": feature_names, "n_features": len(feature_names),
        "rf_importances": [float(v) for v in rf.feature_importances_],
        "ae_threshold": ae_threshold, "split": args.split, "rf_trees": args.rf_trees, "rf_depth": args.rf_depth, "data_file": os.path.basename(args.data),
        "data_info": info, "n_train": int(len(tr)), "n_test": int(len(te)),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    rng = np.random.RandomState(args.seed)                     # 시뮬레이터는 '테스트 구간' 샘플만 사용 (학습 데이터로 시연하지 않도록)
    keep = np.concatenate([rng.choice(np.where(y_te == k)[0], min(2000, (y_te == k).sum()), replace=False)
                           for k in range(len(classes))])
    sample = X.iloc[te].iloc[np.sort(keep)].copy()
    sample["Label"] = y_te_name[np.sort(keep)]
    sample.to_csv(os.path.join(args.models_dir, "test_samples.csv"), index=False)

    # ---------- 5. 표 / json ----------
    print("[5/6] 결과 표 저장")
    with open(os.path.join(args.results_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "data_info": info, "classification": results, "anomaly": anomaly},
                  f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.results_dir, "classification_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["모델", "정확도(%)", "Macro Precision(%)", "Macro Recall(%)", "Macro F1(%)", "학습시간(초)", "추론지연 중앙값(ms)", "추론지연 p95(ms)"])
        for n, m in results.items():
            w.writerow([n, f"{m['accuracy'] * 100:.2f}", f"{m['macro_precision'] * 100:.2f}", f"{m['macro_recall'] * 100:.2f}",
                        f"{m['macro_f1'] * 100:.2f}", f"{m['train_seconds']:.1f}", f"{m['latency']['median_ms']:.2f}", f"{m['latency']['p95_ms']:.2f}"])
    with open(os.path.join(args.results_dir, "per_class_rf.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["클래스", "Precision(%)", "Recall(%)", "F1(%)", "테스트 샘플 수"])
        for c in classes:
            p = results["Random Forest"]["per_class"][c]
            w.writerow([c, f"{p['precision'] * 100:.2f}", f"{p['recall'] * 100:.2f}", f"{p['f1'] * 100:.2f}", p["support"]])
    with open(os.path.join(args.results_dir, "anomaly_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["모델", "ROC-AUC", "PR-AUC", "Precision(%)", "Recall(%)", "F1(%)", "정상 오탐률(%)"] + [f"재현율 {a}(%)" for a in attack_names])
        for n, m in anomaly.items():
            w.writerow([n, f"{m['roc_auc']:.4f}", f"{m['pr_auc']:.4f}", f"{m['precision'] * 100:.2f}", f"{m['recall'] * 100:.2f}",
                        f"{m['f1'] * 100:.2f}", f"{m['false_positive_rate'] * 100:.2f}"] + [f"{m['recall_by_attack'][a] * 100:.2f}" for a in attack_names])

    # ---------- 6. 그래프 ----------
    print("[6/6] 그래프 저장")
    tag = f"(분할: {args.split})"
    fig_confusion(cm, classes, os.path.join(fig_dir, "fig_confusion_rf.png"), f"Random Forest 혼동 행렬 {tag}")
    fig_f1_compare(results, classes, os.path.join(fig_dir, "fig_f1_compare.png"))
    fig_roc(curves, os.path.join(fig_dir, "fig_roc_anomaly.png"))
    fig_ae_dist(s_ae_te, y_te_name, classes, ae_threshold, os.path.join(fig_dir, "fig_ae_distribution.png"))
    fig_importance(rf.feature_importances_, feature_names, os.path.join(fig_dir, "fig_rf_importance.png"))
    print(f"완료. 모델: {args.models_dir}/  결과: {args.results_dir}/")


if __name__ == "__main__":
    main()
