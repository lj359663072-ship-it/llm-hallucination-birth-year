import requests, json, time, threading, numpy as np, torch
from tqdm.auto import tqdm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from IPython.display import Javascript, display

ALL = [("旧", g, n, y) for g, n, y in OLD] + [("新", g, n, y) for g, n, y in NEW]
CNT = {}
def cnt(q):
    for t in range(8):
        try:
            r = requests.post("https://api.infini-gram.io/", json={"index": "v4_olmo-mix-1124_llama", "query_type": "count", "query": q}, timeout=120).json()
            if "count" in r: return r["count"]
        except Exception as e:
            pass
        time.sleep(5 * (t + 1))
    return -1
def worker():
    for s, g, n, y in ALL:
        if n in CNT: continue
        CNT[n] = (cnt(f"{n} AND {y}"), cnt(n))
        json.dump(CNT, open("/content/freq_counts.json", "w"))
        time.sleep(1.5)
TH_ = threading.Thread(target=worker, daemon=True); TH_.start()

# 隐藏状态：出生年份题最后一个词，几层都存
LAYERS = [16, 20, 24, 28, 30]
H = {}
for s, g, n, y in tqdm(ALL):
    hs = hsall(enc(qmsgs(n)))
    H[n] = {L: hs[L][0, -1].float().cpu().numpy() for L in LAYERS}
CORR = {r["nm"]: int(r["yr"] in r["raw"]) for r in R}
for (g, n, y), c in zip(OLD, Y): CORR[n] = int(c)
S28 = {r["nm"]: float(r["s28"]) for r in R}
S20 = {r["nm"]: float(r["s20"]) for r in R}
print("隐藏状态好了，计数进度", len(CNT), "/", len(ALL))
