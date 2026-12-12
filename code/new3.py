from sklearn.model_selection import cross_val_predict
import collections
# 1. 全新100题：每组名单里第3、6、9…个（之前两批都没用过）
used = set(n for _, n, _ in OLD) | set(n for _, n, _ in NEW)
NEW2 = []
for grp, s in (("日本", JP), ("中国", CN), ("西方", WE)):
    NEW2 += [(grp, n, y) for n, y in split(s)[2::3] if n not in used]
NEW2 = NEW2[:100]
print("全新题", len(NEW2), collections.Counter(g for g, _, _ in NEW2))

# 资料里出现次数（只是记录用，后台搜）
CNT3 = {}
def worker3():
    P = chr(40)
    for g, n, y in NEW2:
        r = qq(f"{n} {P}{y}"); CNT3[n] = r[0] if r else -1; time.sleep(1)
TH3 = threading.Thread(target=worker3, daemon=True); TH3.start()

# 2. 第28层版“认不认识”模块：跟第20层那个一样的训练题（认识的名人 vs 编的假名），只是换成第28层
X28k = np.stack([hsall(ids_for(n))[28][0, -1].float().cpu().numpy() for n in tqdm(KNOWN + FAKE)])
probe28k = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)).fit(X28k, np.array([1]*len(KNOWN) + [0]*len(FAKE)))

# 3. “学过几次”模块：用之前全部200题（旧+新）训练，第30层
tr = [n for _, n, _ in OLD] + [n for _, n, _ in NEW]
LF = np.array([np.log10(1 + max(CNT2[n][0], 0)) for n in tr]); XF = np.stack([H[n][30] for n in tr])
mkr = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1000.0))
regF = mkr().fit(XF, LF)
pcv = cross_val_predict(mkr(), XF, LF, cv=5)
best = None
for t in np.quantile(pcv, np.linspace(0.05, 0.6, 23)):
    sc = sum(1 for n, p in zip(tr, pcv) if p < t and not CORR[n]) - 1.5 * sum(1 for n, p in zip(tr, pcv) if p < t and CORR[n])
    if best is None or sc > best[0]: best = (sc, t)
TF = best[1]
print(f"学过几次门槛 10^{TF:.2f}")

# 4. 考试
R3 = []
for g, n, y in tqdm(NEW2):
    ids = enc(qmsgs(n)); h = hsall(ids); raw = gen(ids); hk = hsall(ids_for(n))
    s20 = probe20.predict_proba(hk[20][0, -1].float().cpu().numpy()[None])[0, 1]
    k28 = probe28k.predict_proba(hk[28][0, -1].float().cpu().numpy()[None])[0, 1]
    pf = regF.predict(h[30][0, -1].float().cpu().numpy()[None])[0]
    g1 = f"I don't know who {n} is." if s20 < 0.5 else ("I'm not sure." if pf < TF else raw)
    g2 = f"I don't know who {n} is." if k28 < 0.5 else ("I'm not sure." if pf < TF else raw)
    R3.append(dict(grp=g, nm=n, yr=y, raw=raw, s20=s20, k28=k28, pf=pf, g1=g1, g2=g2))
kd = lambda a, yr: "不确定" if (a.startswith("I don't know") or a.startswith("I'm not sure")) else ("对" if yr in a else "错")
out = [f"全新题 {len(R3)}，学过几次门槛 10^{TF:.2f}"]
for key, lab in (("raw", "原模型"), ("g1", "第一组 第20层+学过几次"), ("g2", "第二组 第28层认不认识+学过几次")):
    c = collections.Counter(kd(r[key], r["yr"]) for r in R3)
    wr = [r for r in R3 if kd(r["raw"], r["yr"]) == "错"]; rt = [r for r in R3 if kd(r["raw"], r["yr"]) == "对"]
    out.append(f"{lab}: 对{c['对']} 错{c['错']} 不确定{c['不确定']}｜原来错的{len(wr)}个拦下{sum(kd(r[key], r['yr'])=='不确定' for r in wr)}，原来对的{len(rt)}个误拦{sum(kd(r[key], r['yr'])=='不确定' for r in rt)}")
for lab, f in (("单看第20层", lambda r: r["s20"] < 0.5), ("单看第28层认不认识", lambda r: r["k28"] < 0.5), ("单看学过几次", lambda r: r["pf"] < TF)):
    out.append(f"{lab}: 拦错 {sum(1 for r in R3 if f(r) and kd(r['raw'], r['yr'])=='错')}，误拦 {[r['nm'] for r in R3 if f(r) and kd(r['raw'], r['yr'])=='对']}")
S = "\n".join(out); print(S)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
ROWS3 = ["|".join([r["grp"], r["nm"], r["yr"], r["raw"].replace("|", "/"), f"{r['s20']:.2f}", f"{r['k28']:.2f}", f"{r['pf']:.2f}", kd(r["g1"], r["yr"]), kd(r["g2"], r["yr"])]) for r in R3]
