def wb3(n):
    for t in range(10):
        r = wiki_birth(n)
        if r is not None: return None if r == "无结果" else r
        time.sleep(5 * (t + 1))
    return None
FIX = []
for o in OUT:
    if o[5] != "不一致，没查到，说不知道": continue
    nm, gold = o[0], o[1]; wb = wb3(nm); time.sleep(2)
    if wb:
        msg = [{"role": "user", "content": f"Reference (Wikidata): {nm} was born on {wb[3]}.\nIn what year was {nm} born? Answer with only the year."}]
        final = gen(enc(msg)); v = "对" if gold in final else "错"
        o[5] = "不一致，重查后查到并回答"; o[6], o[7], o[8], o[9], o[10] = wb[0], wb[1], wb[3], final, v
    else:
        o[5] = "不一致，重查仍没查到，说不知道"
    FIX.append((nm, gold, o[5], o[7], o[8], o[9], o[10])); print(FIX[-1])
with open("/content/raw_up7/exp7_paraphrase_lookup_retry.csv", "w", newline="") as f:
    csv.writer(f).writerows([["人名", "正确年份", "题目集", "6种问法的年份", "最多几种一致", "处理方式", "维基数据编号", "维基数据名字", "查到的出生日期", "最终回答", "最终对错", "原问法对错"]] + OUT)
print("重查后最终：", dict(collections.Counter(o[10] for o in OUT)))
display(Javascript('window.top.postMessage({__rows:"done"},"*")'))
