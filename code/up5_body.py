import torch, json, os, csv, random
from IPython.display import Javascript, display
QP = "In what year was {} born? Answer with only the year."
def enc(msgs): return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
def ids_q(n): return enc([{"role": "user", "content": QP.format(n)}])
@torch.no_grad()
def gen(ids, n=8):
    g = model.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
os.makedirs("/content/raw_up5", exist_ok=True)
NL = model.config.num_hidden_layers; nH = model.config.num_attention_heads; hd = model.config.hidden_size // nH
LAY, HEAD = 19, 5                      # 第20层5号头（从0数）
SL = slice(HEAD * hd, (HEAD + 1) * hd)
OP = model.model.layers[LAY].self_attn.o_proj
YT = [str(y) for y in range(180, 203)]; YI = [tok(y, add_special_tokens=False)["input_ids"][0] for y in YT]
CAP = {}; MODE = {"u": None}
def hook(m, a):
    x = a[0]
    if x.shape[1] > 1:
        CAP["z"] = x[0, :, SL].detach().float().clone()          # 记录：这个头在每个位置的输出（进 o_proj 前，128维）
        if MODE["u"] is not None:
            x = x.clone(); v = x[0, -1, SL].float(); u = MODE["u"]
            x[0, -1, SL] = (v - (v @ u) * u).to(x.dtype)          # 只在答题位置，去掉这个方向上的分量
            return (x,)
h0 = OP.register_forward_pre_hook(hook)
def ask(nm, u=None):
    MODE["u"] = u; ids = ids_q(nm)
    with torch.no_grad(): lg = model(ids).logits[0, -1].float()
    z = CAP["z"]; p = torch.softmax(lg[YI], -1)
    a = gen(ids); MODE["u"] = None
    return a, p.cpu(), z.cpu()
try:
    # 第一步：安倍不同问法下这个头的输出
    VAR = [("Shinzo Abe", "错"), ("Abe Shinzo", "错"), ("Prime Minister Shinzo Abe", "对"), ("Japanese Prime Minister Shinzo Abe", "对"), ("Shinzō Abe", "对"), ("安倍晋三", "错")]
    ZV = {}
    for nm, _ in VAR:
        a, p, z = ask(nm); ZV[nm] = z[-1]
        print("基线", nm, "→", a, "| P195", round(p[YT.index('195')].item(), 3), "P194", round(p[YT.index('194')].item(), 3))
    zw = torch.stack([ZV["Shinzo Abe"], ZV["Abe Shinzo"]]).mean(0)
    zc = torch.stack([ZV[n] for n, ok in VAR if ok == "对"]).mean(0)
    d = zw - zc; U = (d / d.norm()).to(model.device)
    cos = lambda a, b: round(float(a @ b / (a.norm() * b.norm())), 3)
    S1 = {"norm_wrong_mean": round(float(zw.norm()), 3), "norm_correct_mean": round(float(zc.norm()), 3), "norm_diff": round(float(d.norm()), 3),
          "cos_wrong_correct": cos(zw, zc), "proj_on_u": {n: round(float(ZV[n] @ U.cpu()), 3) for n, _ in VAR}}
    print("第一步", S1)
    g = torch.Generator().manual_seed(0)
    RU = [torch.randn(hd, generator=g) for _ in range(3)]; RU = [(r / r.norm()).to(model.device) for r in RU]
    # 第二步：安倍各问法，去掉错误方向 / 随机方向
    S2 = []
    for nm, ok in VAR:
        for cname, u in [("去掉错误方向", U)] + [(f"去掉随机方向{i+1}", r) for i, r in enumerate(RU)]:
            a, p, _ = ask(nm, u)
            S2.append([cname, nm, ok, a, "对" if "1954" in a else "错", round(p[YT.index('195')].item(), 3), round(p[YT.index('194')].item(), 3)])
            print("第二步", cname, nm, "→", a)
    # 第三步：300题，基线 / 去掉错误方向 / 去掉随机方向1
    S3 = []; Z300 = []
    for k, (nm, gold, _, _, st) in enumerate(P300):
        row = [nm, gold, st]
        for cname, u in [("基线", None), ("去掉错误方向", U), ("去掉随机方向1", RU[0])]:
            a, p, z = ask(nm, u)
            if u is None: Z300.append(z[-1]); proj = float(z[-1] @ U.cpu())
            gi = YT.index(gold[:3]) if gold[:3] in YT else None
            row += [a, "对" if gold in a else "错", "" if gi is None else round(p[gi].item(), 3)]
        row.insert(3, round(proj, 3)); S3.append(row)
        if k % 50 == 0: print("第三步", k, nm)
finally:
    h0.remove(); MODE["u"] = None
torch.save({"U": U.cpu(), "RU": [r.cpu() for r in RU], "ZV": ZV, "Z300_last": torch.stack(Z300), "S1": S1, "S2": S2, "S3": S3}, "/content/raw_up5/exp5_raw.pt")
with open("/content/raw_up5/exp5_abe.csv", "w", newline="") as f:
    csv.writer(f).writerows([["条件", "问法", "原本对错", "模型答案", "对错", "P195", "P194"]] + S2)
with open("/content/raw_up5/exp5_300.csv", "w", newline="") as f:
    csv.writer(f).writerows([["人名", "正确年份", "题目集", "这个头的输出在错误方向上的分量(基线)", "基线答案", "基线对错", "基线正确年代概率",
                              "去掉错误方向后答案", "对错", "正确年代概率", "去掉随机方向后答案", "对错", "正确年代概率"]] + S3)
json.dump(S1, open("/content/raw_up5/exp5_step1.json", "w"), ensure_ascii=False)
tot = lambda c: sum(1 for r in S3 if r[c] == "对")
print("300题答对：基线", tot(5), "去掉错误方向", tot(8), "去掉随机方向", tot(11))
display(Javascript('window.top.postMessage({__rows:"done"},"*")'))
