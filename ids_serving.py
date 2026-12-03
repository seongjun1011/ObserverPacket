"""
서버(app.py)가 쓰는 추론 코드 - NumPy 만 필요함 (PyTorch 불필요)

최종 시스템의 모델은 Random Forest(오용 탐지)와 kNN 거리(이상 탐지) 두 개이고, PyTorch 오토인코더·MLP 와 LightGBM 은 비교 실험에만 씀.
예전에는 이 함수들이 ids_core.py 에 있어 서버가 쓰지도 않는 PyTorch 를 함께 불러왔음 -> 분리
"""
import numpy as np

BENIGN = "BENIGN"


def top_features(z_row, importances, names, k=3):
    """탐지 근거 후보 상위 k개 = (RF 전역 중요도) x (이 플로우의 표준화 편차 |z|).
    ※ 정확한 개별 기여도(SHAP 등)가 아니라 '중요한 피처가 평소와 얼마나 달랐는가'를 보여주는 간이 지표"""
    score = np.asarray(importances) * np.abs(z_row)
    idx = np.argsort(score)[::-1][:k]
    return [{"feature": names[i], "z": round(float(z_row[i]), 2), "importance": round(float(importances[i]), 3)}
            for i in idx]


# =====================================================================
# 1건 추론용 빠른 Random Forest (서버 지연 단축)
# =====================================================================
class FastForest:
    """학습된 sklearn RandomForestClassifier 의 트리 배열을 꺼내 '1행'을 직접 순회해 확률을 계산.
    결과는 rf.predict_proba 와 같음 (load 시 검증). sklearn 은 1행이라도 트리마다 입력 검증·병렬 처리 준비를 반복해
    50그루면 수 ms 가 드는데, 깊이 10 트리를 따라 내려가는 실제 계산은 트리당 비교 10번뿐이라 이 오버헤드를 없앤 것"""

    def __init__(self, rf):
        self.classes_ = rf.classes_
        self.trees = []
        for est in rf.estimators_:
            t = est.tree_
            v = t.value[:, 0, :].astype(np.float64)
            v = v / np.maximum(v.sum(axis=1, keepdims=True), 1e-12)       # 잎의 클래스 비율 (sklearn predict_proba 와 동일)
            self.trees.append((t.children_left.tolist(), t.children_right.tolist(), t.feature.tolist(),
                               t.threshold.tolist(), v))

    def predict_proba_one(self, x):
        x = np.asarray(x, dtype=np.float32).ravel().tolist()               # sklearn 과 같은 float32 비교
        acc = None
        for left, right, feat, thr, val in self.trees:
            n = 0
            while left[n] != -1:
                n = left[n] if x[feat[n]] <= thr[n] else right[n]
            acc = val[n].copy() if acc is None else acc + val[n]
        return acc / len(self.trees)
