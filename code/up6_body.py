import torch, json, os, csv, re
from IPython.display import Javascript, display
def enc(msgs): return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
@torch.no_grad()
def gen(ids, n=8):
    g = model.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
os.makedirs("/content/raw_up6", exist_ok=True)
QS = ["In what year was {} born? Answer with only the year.",
      "What is the birth year of {}? Answer with only the year.",
      "{} was born in which year? Answer with only the year.",
      "Tell me the year {} was born. Reply with just the year.",
      "When was {} born? Give only the year.",
      "Year of birth of {}? Only the year, please."]
YT = [str(y) for y in range(100, 203)]; YI = [tok(y, add_special_tokens=False)["input_ids"][0] for y in YT]
def yr(a):
    m = re.search(r'\b(1\d{3}|20\d\d|\d{3})\b', a); return m.group(1) if m else ""
ROWS = []; RAW = []
for k, (nm, gold, _, _, st) in enumerate(P300):
    ans = []; probs = []
    for q in QS:
        ids = enc([{"role": "user", "content": q.format(nm)}])
        with torch.no_grad(): lg = model(ids).logits[0, -1].float()
        probs.append(torch.softmax(lg[YI], -1).half().cpu())
        ans.append(gen(ids))
    ys = [yr(a) for a in ans]
    RAW.append({"name": nm, "gold": gold, "answers": ans, "years": ys, "first_token_probs": torch.stack(probs)})
    ROWS.append([nm, gold, st] + ans + ys)
    if k % 50 == 0: print(k, nm, ys)
torch.save({"questions": QS, "year_tokens": YT, "raw": RAW}, "/content/raw_up6/exp6_raw.pt")
with open("/content/raw_up6/exp6_paraphrase.csv", "w", newline="") as f:
    csv.writer(f).writerows([["人名", "正确年份", "题目集"] + [f"问法{i+1}原话" for i in range(6)] + [f"问法{i+1}年份" for i in range(6)]] + ROWS)
print("完成", len(ROWS))
display(Javascript('window.top.postMessage({__rows:"done"},"*")'))
