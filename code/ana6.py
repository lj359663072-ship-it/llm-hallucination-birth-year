import csv, collections, json
R = list(csv.reader(open('exp6_paraphrase.csv')))[1:]
def rule(ys, k):
    c = collections.Counter(y for y in ys if y)
    if not c: return None
    y, n = c.most_common(1)[0]
    return y if n >= k else None
out = {}; per = []
base = {"对": 0, "错": 0}
for r in R:
    base["对" if r[1] in r[3] else "错"] += 1
for k in [6, 5, 4]:
    s = {"对": 0, "错": 0, "不确定": 0, "错拦下": 0, "对误拦": 0}
    for r in R:
        nm, gold = r[0], r[1]; ys = r[9:15]; b_ok = gold in r[3]
        y = rule(ys, k)
        if y is None:
            s["不确定"] += 1; s["错拦下" if not b_ok else "对误拦"] += 1
        else:
            s["对" if y == gold else "错"] += 1
    out[f"{k}/6一致"] = s
for r in R:
    ys = r[9:15]; c = collections.Counter(y for y in ys if y)
    per.append([r[0], r[1], "对" if r[1] in r[3] else "错", " ".join(ys), c.most_common(1)[0][1] if c else 0,
                rule(ys, 6) or "不确定", rule(ys, 5) or "不确定", rule(ys, 4) or "不确定"])
print("基线（只用原问法）", base)
for k, v in out.items():
    ans = v["对"] + v["错"]; print(k, v, "给出答案的正确率", round(v["对"] / ans, 3) if ans else None)
csv.writer(open('exp6_per_question.csv', 'w', newline='')).writerows(
    [["人名", "正确年份", "原问法对错", "6种问法的年份", "最多几种一致", "6/6一致规则", "5/6一致规则", "4/6一致规则"]] + per)
json.dump({"base": base, "rules": out}, open('exp6_summary.json', 'w'), ensure_ascii=False)
for n in ["Shinzo Abe", "Hayao Miyazaki", "Osamu Tezuka", "Haruki Murakami", "John F. Kennedy", "Ryunosuke Akutagawa"]:
    for p in per:
        if p[0] == n: print(p)
