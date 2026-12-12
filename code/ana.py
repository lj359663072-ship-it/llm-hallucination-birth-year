CNT = {n: (max(v[0], 0) + max(v[1] if v[1] is not None else 0, 0), 0) for n, v in CNT2.items() if v[0] is not None and v[0] >= 0}
from scipy.stats import spearmanr
names_old = [n for g, n, y in OLD]; names_new = [n for g, n, y in NEW]
lf = {n: np.log10(1 + max(CNT[n][0], 0)) for n in CNT}
ok = [n for n in names_old + names_new if n in CNT]
out = []
c = np.array([CORR[n] for n in ok]); f = np.array([lf[n] for n in ok])
out.append(f"计数完成 {len(ok)}/200；名字+年份同时出现次数 中位数 {np.median([CNT[n][0] for n in ok]):.0f}")
out.append(f"检查1：出现次数能不能区分答对/答错（全部200题）AUC={roc_auc_score(c, f):.2f}")
for lo, hi in [(0, 10), (10, 100), (100, 1000), (1000, 1e12)]:
    m = [n for n in ok if lo <= CNT[n][0] < hi]
    if m: out.append(f"  次数 {lo}~{hi:.0f}：{len(m)}题，答对 {sum(CORR[n] for n in m)}")
def gate_eval(tr, te, L, alpha=1000.0):
    tr = [n for n in tr if n in lf]; te = [n for n in te if n in lf]
    reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(np.stack([H[n][L] for n in tr]), [lf[n] for n in tr])
    from sklearn.model_selection import cross_val_predict
    ptr = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=alpha)), np.stack([H[n][L] for n in tr]), [lf[n] for n in tr], cv=5); pte = reg.predict(np.stack([H[n][L] for n in te]))
    best = None
    for t in np.quantile(ptr, np.linspace(0.05, 0.6, 23)):
        w = sum(1 for n, p in zip(tr, ptr) if p < t and not CORR[n]); r_ = sum(1 for n, p in zip(tr, ptr) if p < t and CORR[n])
        sc = w - 1.5 * r_
        if best is None or sc > best[0]: best = (sc, t)
    t = best[1]
    rho = spearmanr(pte, [lf[n] for n in te]).correlation
    wr = [n for n in te if not CORR[n]]; rt = [n for n in te if CORR[n]]
    bw = sum(1 for n, p in zip(te, pte) if p < t and not CORR[n]); br = sum(1 for n, p in zip(te, pte) if p < t and CORR[n])
    return dict(zip(te, pte)), t, rho, bw, len(wr), br, len(rt)
PRED = {}
for L in LAYERS:
    p, t, rho, bw, nw, br, nr = gate_eval(names_old, names_new, L)
    p2, t2, rho2, bw2, nw2, br2, nr2 = gate_eval(names_new, names_old, L)
    PRED[L] = (p, t, p2, t2)
    out.append(f"第{L}层：旧训练→新考：预测次数和真实次数相关 {rho:.2f}；拦错 {bw}/{nw}，误拦 {br}/{nr}｜反过来 新训练→旧考：相关 {rho2:.2f}；拦错 {bw2}/{nw2}，误拦 {br2}/{nr2}")
# 和第20+28层模块合在一起（只有新100题有第28层分）
for L in LAYERS:
    p, t, _, _ = PRED[L]
    blk = lambda n: S20[n] < 0.5 or S28[n] < 0.5 or p[n] < t
    nn = [n for n in names_new if n in p]
    out.append(f"合用（第20+28层模块 + 第{L}层次数模块）新100题：拦错 {sum(1 for n in nn if blk(n) and not CORR[n])}/{sum(1 for n in nn if not CORR[n])}，误拦 {sum(1 for n in nn if blk(n) and CORR[n])}/{sum(1 for n in nn if CORR[n])}")
for L in LAYERS:
    _, _, p2, t2 = PRED[L]
    if "Shinzo Abe" in p2: out.append(f"安倍（用新100题训练的第{L}层模块来考）：预测次数 10^{p2['Shinzo Abe']:.2f}，门槛 10^{t2:.2f} → {'拦下' if p2['Shinzo Abe'] < t2 else '放行'}；真实 {CNT['Shinzo Abe'][0]} 次")
S = "\n".join(out); print(S)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
json.dump({n: [CNT2[n][0], CNT2[n][1], CORR[n]] + [float((PRED[L][0].get(n) if n in PRED[L][0] else PRED[L][2].get(n, -9))) for L in LAYERS] for n in ok}, open("/content/freq_result.json", "w"), ensure_ascii=False)
