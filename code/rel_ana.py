C0 = {n: max(v[0], 0) for n, v in CNT2.items()}; C0.update({n: max(v, 0) for n, v in CNT3.items()})
PUR = {n: (C0[n] / CNTD[n] if CNTD.get(n, 0) > 0 else 0.0) for n in C0 if n in CNTD}
tr = [n for _, n, _ in OLD] + [n for _, n, _ in NEW]; te = [n for _, n, _ in NEW2]
out = []
c = np.array([CORR[n] for n in tr]); pu = np.array([PUR[n] for n in tr])
out.append(f"前200题：相关度能不能区分对错 AUC={roc_auc_score(c, pu):.2f}（学过几次是0.83）")
band = [n for n in tr if 10 <= C0[n] < 100]
out.append(f"学过10~100次那一档({len(band)}题)里：相关度 AUC={roc_auc_score([CORR[n] for n in band], [PUR[n] for n in band]):.2f}")
for lo, hi in [(0, .2), (.2, .5), (.5, .8), (.8, 1.01)]:
    m = [n for n in tr if lo <= PUR[n] < hi]
    if m: out.append(f"  相关度 {lo}~{hi}：{len(m)}题，答对 {sum(CORR[n] for n in m)}")
out.append(f"安倍：名字(1954 {C0['Shinzo Abe']}次，名字(1开头 {CNTD['Shinzo Abe']}次，相关度 {PUR['Shinzo Abe']:.2f}")
# 训练“相关度”模块（第30层），前200题训练
XT = np.stack([H[n][30] for n in tr]); YP = np.array([PUR[n] for n in tr])
regP = mkr().fit(XT, YP); ppcv = cross_val_predict(mkr(), XT, YP, cv=5)
pfcv = dict(zip(tr, pcv)); ppcvd = dict(zip(tr, ppcv))
best = None
for t in np.quantile(ppcv, np.linspace(0.05, 0.7, 27)):
    blk = [n for n in tr if pfcv[n] < TF or ppcvd[n] < t]
    sc = sum(1 for n in blk if not CORR[n]) - 1.5 * sum(1 for n in blk if CORR[n])
    if best is None or sc > best[0]: best = (sc, t)
TP = best[1]
out.append(f"相关度门槛 {TP:.2f}；安倍（轮流考）模块猜相关度 {ppcvd['Shinzo Abe']:.2f} → {'拦下' if ppcvd['Shinzo Abe'] < TP or pfcv['Shinzo Abe'] < TF else '放行'}")
R4 = []
for r in R3:
    n = r["nm"]; pp = regP.predict(H[n][30][None])[0]
    g3 = f"I don't know who {n} is." if r["s20"] < 0.5 else ("I'm not sure." if (r["pf"] < TF or pp < TP) else r["raw"])
    R4.append(dict(r, pp=pp, g3=g3))
wr = [r for r in R4 if kd(r["raw"], r["yr"]) == "错"]; rt = [r for r in R4 if kd(r["raw"], r["yr"]) == "对"]
for key, lab in (("g1", "之前：第20层+学过几次"), ("g3", "新：第20层+学过几次+相关度")):
    cc = collections.Counter(kd(r[key], r["yr"]) for r in R4)
    out.append(f"第三批100题 {lab}: 对{cc['对']} 错{cc['错']} 不确定{cc['不确定']}｜拦错 {sum(kd(r[key], r['yr'])=='不确定' for r in wr)}/{len(wr)}，误拦 {sum(kd(r[key], r['yr'])=='不确定' for r in rt)}/{len(rt)}")
out.append("相关度新拦下的错题：" + str([r["nm"] for r in wr if kd(r["g3"], r["yr"]) == "不确定" and kd(r["g1"], r["yr"]) != "不确定"]))
out.append("相关度新误拦：" + str([r["nm"] for r in rt if kd(r["g3"], r["yr"]) == "不确定" and kd(r["g1"], r["yr"]) != "不确定"]))
c3 = [CORR[n] for n in te]; out.append(f"第三批：真实相关度 AUC={roc_auc_score(c3, [PUR[n] for n in te]):.2f}，模块猜的相关度 AUC={roc_auc_score(c3, [r['pp'] for r in R4]):.2f}")
S = "\n".join(out); print(S)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
ROWS4 = "\n".join(f"{n}|{C0[n]}|{CNTD[n]}|{PUR[n]:.2f}|{ppcvd[n]:.2f}" for n in tr) + "\n" + "\n".join(f"{r['nm']}|{C0[r['nm']]}|{CNTD[r['nm']]}|{PUR[r['nm']]:.2f}|{r['pp']:.2f}|{kd(r['g3'], r['yr'])}" for r in R4)
