ALL = []
for k, o in enumerate(OUT):
    nm, gold = o[0], o[1]
    if o[5] == "6种一致，直接回答":
        wb = wb3(nm); time.sleep(1.0)
        if wb:
            msg = [{"role": "user", "content": f"Reference (Wikidata): {nm} was born on {wb[3]}.\nIn what year was {nm} born? Answer with only the year."}]
            fin = gen(enc(msg)); how = "原本一致，查到后回答"
        else:
            fin = o[9]; how = "原本一致，没查到，用原答案"
        ALL.append(o[:5] + [how, wb[0] if wb else "", wb[1] if wb else "", wb[3] if wb else "", fin, "对" if gold in fin else "错", o[11], o[9], o[10]])
    else:
        ALL.append(o[:5] + ["原本不一致，沿用查到的结果"] + o[6:11] + [o[11], o[9], o[10]])
    if k % 50 == 0: print(k, nm, ALL[-1][5], ALL[-1][9], ALL[-1][10])
with open("/content/raw_up7/exp8_lookup_all.csv", "w", newline="") as f:
    csv.writer(f).writerows([["人名", "正确年份", "题目集", "6种问法的年份", "最多几种一致", "处理方式", "维基数据编号", "维基数据名字", "查到的出生日期", "一律都查的最终回答", "对错", "原问法对错", "换问法+去查的回答", "换问法+去查的对错"]] + ALL)
print("一律都查：", dict(collections.Counter(a[10] for a in ALL)))
display(Javascript('window.top.postMessage({__rows:"done"},"*")'))
