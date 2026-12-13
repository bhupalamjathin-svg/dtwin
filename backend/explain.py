"""Why did the Random Forest choose this fault? Per-prediction feature contributions.

Tree-path attribution (Saabas): in every tree, follow the sample from the root to its leaf. Each split
moves the predicted probability of the chosen class up or down; that change is credited to the feature
the split used. Averaged over all trees:

    P(class | x) = base + sum(contribution[feature])

so the contributions add up exactly to the model's probability. Same idea as SHAP values for trees,
computed in plain numpy (no extra library), a few milliseconds per prediction.
"""
import numpy as np

NAMES = {"rms": "Vibration RMS", "peak": "Peak amplitude", "crest": "Crest factor", "kurtosis": "Kurtosis",
         "skew": "Skewness", "fft_peak_hz": "Dominant frequency", "fft_peak_amp": "Spectral peak height"}


class ForestExplainer:
    def __init__(self, rf, feature_names):
        self.names = list(feature_names)
        self.classes = list(rf.classes_)
        self.trees = []
        for est in rf.estimators_:
            t = est.tree_
            v = t.value[:, 0, :].astype(float)
            v = v / np.maximum(v.sum(axis=1, keepdims=True), 1e-12)     # class proportions per node
            self.trees.append((t.children_left, t.children_right, t.feature, t.threshold, v))

    def explain(self, x_scaled, class_index):
        """Returns (base probability, contributions per feature) for one sample and one class."""
        x = np.asarray(x_scaled, dtype=float).ravel()
        contrib = np.zeros(len(self.names))
        base = 0.0
        for left, right, feat, thr, val in self.trees:
            node = 0
            base += val[0, class_index]
            while left[node] != -1:
                f = feat[node]
                nxt = left[node] if x[f] <= thr[node] else right[node]
                contrib[f] += val[nxt, class_index] - val[node, class_index]
                node = nxt
        n = len(self.trees)
        return base / n, contrib / n

    def top(self, x_scaled, raw_row, class_index, k=5):
        """Top-k features by size of contribution, ready for the dashboard."""
        base, c = self.explain(x_scaled, class_index)
        order = np.argsort(-np.abs(c))[:k]
        return {
            "class": str(self.classes[class_index]),
            "base": round(float(base), 3),
            "prob": round(float(base + c.sum()), 3),
            "features": [{"feature": self.names[i], "label": NAMES.get(self.names[i], self.names[i]),
                          "value": round(float(raw_row[i]), 4), "contribution": round(float(c[i]), 3)}
                         for i in order],
        }
