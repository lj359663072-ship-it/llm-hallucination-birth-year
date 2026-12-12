import torch, json, os, csv, re, time, requests, collections
from IPython.display import Javascript, display
def enc(msgs): return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
@torch.no_grad()
def gen(ids, n=8):
    g = model.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
os.makedirs("/content/raw_up7", exist_ok=True)
UA = {"User-Agent": "olmo-hallucination-test/0.1 (research)"}
def wiki_birth(name):
    try:
        s = requests.get("https://www.wikidata.org/w/api.php", params=dict(action="wbsearchentities", search=name, language="en", type="item", limit=5, format="json"), headers=UA, timeout=30).json()
        ids = [x["id"] for x in s.get("search", [])]
        if not ids: return "无结果"
        e = requests.get("https://www.wikidata.org/w/api.php", params=dict(action="wbgetentities", ids="|".join(ids), props="claims|labels", languages="en", format="json"), headers=UA, timeout=30).json()["entities"]
        for q in ids:
            cl = e[q].get("claims", {})
            human = any(c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") == "Q5" for c in cl.get("P31", []))
            if human and "P569" in cl:
                t = cl["P569"][0]["mainsnak"]["datavalue"]["value"]["time"]
                y = str(int(t[1:5])); md = t[6:11]
                lab = e[q].get("labels", {}).get("en", {}).get("value", "")
                return q, lab, y, (t[1:11] if md != "00-00" else y)
        return "无结果"
    except Exception as ex:
        return None
def wb2(n):
    for t in range(6):
        r = wiki_birth(n)
        if r is not None: return None if r == "无结果" else r
        time.sleep(3 * (t + 1))
    return None
R = list(csv.reader(open("/content/raw_up6/exp6_paraphrase.csv")))[1:]
START = len(OUT)
for k, r in enumerate(R):
    if k < START: continue
    nm, gold, st = r[0], r[1], r[2]; ys = r[9:15]
    c = collections.Counter(y for y in ys if y); top, cnt = (c.most_common(1)[0] if c else ("", 0))
    if cnt == 6:
        final = top; how = "6种一致，直接回答"; wb = None
    else:
        wb = wb2(nm); time.sleep(1.0)
        if wb:
            msg = [{"role": "user", "content": f"Reference (Wikidata): {nm} was born on {wb[3]}.\nIn what year was {nm} born? Answer with only the year."}]
            final = gen(enc(msg)); how = "不一致，查到资料后回答"
        else:
            final = f"I don't know when {nm} was born."; how = "不一致，没查到，说不知道"
    v = "不知道" if final.startswith("I don't know") else ("对" if gold in final else "错")
    OUT.append([nm, gold, st, " ".join(ys), cnt, how, "" if not wb else wb[0], "" if not wb else wb[1], "" if not wb else wb[3], final, v, "对" if gold in r[3] else "错"])
    if k % 50 == 0: print(k, nm, how, final, v)
with open("/content/raw_up7/exp7_paraphrase_lookup.csv", "w", newline="") as f:
    csv.writer(f).writerows([["人名", "正确年份", "题目集", "6种问法的年份", "最多几种一致", "处理方式", "维基数据编号", "维基数据名字", "查到的出生日期", "最终回答", "最终对错", "原问法对错"]] + OUT)
cnt = collections.Counter(o[10] for o in OUT)
print("最终：", dict(cnt), "| 原问法：对", sum(o[11] == "对" for o in OUT))
display(Javascript('window.top.postMessage({__rows:"done"},"*")'))
