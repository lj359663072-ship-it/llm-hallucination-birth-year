import numpy as np, re, json, csv, sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from ptload import load
D = load(sys.argv[1])
M = D["meta"]
def yr(a):
    m = re.search(r'\b(1\d{3}|20\d\d)\b', a); return m.group(1) if m else ''
ASIA = {"Takeshi Kitano","Junichiro Koizumi","Hu Jintao","Hayao Miyazaki","Sadaharu Oh","Gao Xingjian","John Woo","Bruce Lee"}
A = [i for i, m in enumerate(M) if m["gold"].startswith("194") and m["ok"] == "对" and m["name"] in ASIA]
B = [i for i, m in enumerate(M) if yr(m["answer"]).startswith("194") and not m["gold"].startswith("194")]
print("A真1940年代答对", len(A), "B被错答成1940年代", len(B))
idx = A + B; y = np.array([0]*len(A) + [1]*len(B))
rng = np.random.default_rng(0)
def loo(X, y):
    sc = np.zeros(len(y))
    for k in range(len(y)):
        tr = np.ones(len(y), bool); tr[k] = False
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced"))
        clf.fit(X[tr], y[tr]); sc[k] = clf.predict_proba(X[k:k+1])[0, 1]
    return sc
OUT = []
for pos in ["hs_name_last", "hs_name_mean", "hs_last"]:
    H = D[pos].astype(np.float32)
    for L in range(0, 33):
        X = H[idx, L]
        sc = loo(X, y); auc = roc_auc_score(y, sc)
        acc = ((sc > 0.5) == y).mean()
        # 打乱标签的对照（100次）
        perm = []
        for _ in range(100 if 10 <= L <= 21 else 0):
            yp = rng.permutation(y); perm.append(roc_auc_score(yp, loo(X, yp)))
        p = (np.sum(np.array(perm) >= auc) + 1) / 101 if perm else float("nan")
        OUT.append({"pos": pos, "layer": L, "auc": round(auc, 3), "acc": round(acc, 3), "perm_mean": round(float(np.mean(perm)), 3),
                    "perm_p": round(float(p), 3), "scores": {M[i]["name"]: round(float(s), 3) for i, s in zip(idx, sc)}})
        print(pos, L, "AUC", round(auc, 3), "acc", round(acc, 3), "打乱平均", (round(float(np.mean(perm)), 3) if perm else "-"), "p", (round(float(p), 3) if perm else "-"), flush=True)
json.dump({"A": [M[i]["name"] for i in A], "B": [M[i]["name"] for i in B], "res": OUT}, open("exp4_result_asia.json", "w"), ensure_ascii=False)
