def wb2(n):
    for t in range(5):
        r = wiki_birth(n)
        if r: return r
        time.sleep(3 * (t + 1))
    return None
for r in tqdm(R5):
    if r["look"] and not r["wb"]:
        n = r["nm"]; r["wb"] = wb2(n); time.sleep(1.5)
        if r["wb"]:
            msg = [{"role": "user", "content": f"Reference (Wikidata): {n} was born on {r['wb'][3]}.\nIn what year was {n} born? Answer with only the year."}]
            r["final"] = gen(enc(msg))
out = []
c0 = collections.Counter(kd(r["raw"], r["yr"]) for r in R5); c1 = collections.Counter(kd(r["final"], r["yr"]) for r in R5)
out.append(f"原模型：对{c0['对']} 错{c0['错']}")
out.append(f"加检索（第20层或学过几次<100次就去维基数据查）：对{c1['对']} 错{c1['错']} 不知道{c1['不确定']}；去查了 {sum(r['look'] for r in R5)} 题，查到 {sum(1 for r in R5 if r['wb'])} 题")
out.append("查到的年份和标准答案不一致：" + str([(r["nm"], r["yr"], r["wb"][2], r["wb"][1]) for r in R5 if r["wb"] and r["wb"][2] != r["yr"]]))
out.append("最后还错的：" + str([(r["nm"], r["yr"], r["final"], "查过" if r["look"] else "没查") for r in R5 if kd(r["final"], r["yr"]) == "错"]))
out.append("错改对：" + str(len([r for r in R5 if kd(r["raw"], r["yr"]) == "错" and kd(r["final"], r["yr"]) == "对"])) + "，对改错/不知道：" + str([(r["nm"], r["final"]) for r in R5 if kd(r["raw"], r["yr"]) == "对" and kd(r["final"], r["yr"]) != "对"]))
S = "\n".join(out); print(S)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
ROWS5 = "\n".join("|".join([r["grp"], r["nm"], r["yr"], r["raw"].replace("|", "/"), f"{r['s20']:.2f}", str(round(10 ** r['pf'])), "查" if r["look"] else "不查", (r["wb"][0] + "~" + r["wb"][1] + "~" + r["wb"][3]) if r["wb"] else ("没查到" if r["look"] else ""), r["final"].replace("|", "/")]) for r in R5)
