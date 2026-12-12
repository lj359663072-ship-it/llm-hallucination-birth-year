V = model.lm_head.weight.shape[0]
dig = torch.tensor([all(c.isdigit() for c in tok.decode([i]).strip()) and tok.decode([i]).strip() != "" for i in range(V)], device=model.device)
@torch.no_grad()
def compare(nm, LL):
    ids = enc(qmsgs(nm))
    hs_ = model(ids, output_hidden_states=True).hidden_states
    fin_tok = int(model(ids).logits[0, -1].argmax())
    out = {}
    for L in LL:
        lg = model.lm_head(model.model.norm(hs_[L][0, -1]).to(model.lm_head.weight.dtype)).float()
        lg[~dig] = -1e9
        out[L] = int(lg.argmax())
    return ids, fin_tok, out
@torch.no_grad()
def force(ids, t):
    ids2 = torch.cat([ids, torch.tensor([[t]], device=ids.device)], 1)
    g = model.generate(ids2, max_new_tokens=7, do_sample=False)
    return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
LL = [27, 28, 29, 30, 31]
res = {L: {"abst": [], "swap": []} for L in LL}
for r in tqdm(R):
    ids, ft, mid = compare(r["nm"], LL)
    for L in LL:
        if mid[L] == ft:
            res[L]["abst"].append(r["raw"]); res[L]["swap"].append(r["raw"])
        else:
            res[L]["abst"].append("I'm not sure.")
            res[L]["swap"].append(force(ids, mid[L]))
    r["mid29"] = tok.decode([mid[29]]); r["fin"] = tok.decode([ft])
base = collections.Counter(kind(r["raw"], r["yr"]) for r in R)
print("原模型:", dict(base))
for L in LL:
    a = collections.Counter(kind(x, r["yr"]) for x, r in zip(res[L]["abst"], R))
    s = collections.Counter(kind(x, r["yr"]) for x, r in zip(res[L]["swap"], R))
    nd = sum(x == "I'm not sure." for x in res[L]["abst"])
    print(f"第{L}层 vs 最后一层：对不上 {nd} 题 | 办法A 说不确定: {dict(a)} | 办法B 改用第{L}层答案: {dict(s)}")
s29 = res[29]["swap"]
fx = [(r["nm"], r["raw"], x) for x, r in zip(s29, R) if kind(r["raw"], r["yr"]) == "错" and kind(x, r["yr"]) == "对"]
bk = [(r["nm"], r["raw"], x) for x, r in zip(s29, R) if kind(r["raw"], r["yr"]) == "对" and kind(x, r["yr"]) == "错"]
print(f"办法B(第29层)：错改对 {len(fx)}，对改错 {len(bk)}")
print("错改对:", fx)
print("对改错:", bk)
a29 = res[29]["abst"]
NS = "I'm not sure."
nA_w = sum(kind(r["raw"], r["yr"]) == "错" and x == NS for x, r in zip(a29, R))
nA_r = sum(kind(r["raw"], r["yr"]) == "对" and x == NS for x, r in zip(a29, R))
print(f"办法A(第29层)：原来错的 {base['错']} 个里拦下 {nA_w}；原来对的 {base['对']} 个里误拦 {nA_r}")
k = [i for i, r in enumerate(R) if r["nm"] == "John F. Kennedy"][0]
print("肯尼迪：最后一层", R[k]["fin"], "第29层", R[k]["mid29"], "办法B结果", s29[k])
