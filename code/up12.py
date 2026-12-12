import torch, json, os, time
from IPython.display import Javascript, display
QP = "In what year was {} born? Answer with only the year."
def enc(msgs): return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
def ids_q(n): return enc([{"role": "user", "content": QP.format(n)}])
@torch.no_grad()
def gen(ids, n=8):
    g = model.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
os.makedirs("/content/raw_up", exist_ok=True)
YT = [str(y) for y in range(180, 203)]
YI = [tok(y, add_special_tokens=False)["input_ids"][0] for y in YT]
I194, I195 = YI[YT.index("194")], YI[YT.index("195")]
NL = model.config.num_hidden_layers
LAYS = model.model.layers
# ---------- 实验1：换名字的叫法 ----------
V = [("安倍", "Shinzo Abe"), ("安倍", "Abe Shinzo"), ("安倍", "安倍晋三"), ("安倍", "Prime Minister Shinzo Abe"),
     ("安倍", "Japanese Prime Minister Shinzo Abe"), ("安倍", "Shinzō Abe"),
     ("宫崎骏", "Hayao Miyazaki"), ("宫崎骏", "Miyazaki Hayao"), ("宫崎骏", "宮崎駿"), ("宫崎骏", "film director Hayao Miyazaki"),
     ("鸟山明", "Akira Toriyama"), ("鸟山明", "Toriyama Akira")]
ACT = {}
hk = [LAYS[i].mlp.down_proj.register_forward_pre_hook(lambda m, a, i=i: ACT.__setitem__(i, a[0][0].detach().half().cpu())) for i in range(NL)]
E1 = []
try:
    for who, nm in V:
        ids = ids_q(nm)
        with torch.no_grad(): o = model(ids, output_hidden_states=True, output_attentions=True)
        acts = torch.stack([ACT[i] for i in range(NL)])            # [32, T, 11008] 每层每个位置每个神经元
        hs = torch.stack([h[0].detach().half().cpu() for h in o.hidden_states])  # [33, T, 4096]
        att = torch.stack([a[0].detach().half().cpu() for a in o.attentions])    # [32, 32头, T, T]
        lens = []
        with torch.no_grad():
            for L in range(1, NL + 1):
                h = o.hidden_states[L][0, -1]
                lg = (o.logits[0, -1] if L == NL else model.lm_head(model.model.norm(h[None]))[0]).float()
                lens.append(torch.softmax(lg[YI], -1).cpu())
        lens = torch.stack(lens)                                    # [32, 23]
        ans = gen(ids)
        toks = [tok.decode([t]) for t in ids[0].tolist()]
        torch.save({"who": who, "name": nm, "prompt_ids": ids.cpu(), "tokens": toks, "answer": ans, "mlp_act": acts, "hidden": hs,
                    "attn": att, "final_logits": o.logits[0].half().cpu(), "lens_year_probs": lens, "year_tokens": YT},
                   f"/content/raw_up/exp1_{len(E1):02d}.pt")
        a4283 = acts[31, -1, 4283].item(); a2034 = acts[31, -1, 2034].item()
        top = [YT[int(lens[L].argmax())] for L in range(NL)]
        E1.append({"who": who, "name": nm, "ans": ans, "a4283": round(a4283, 2), "a2034": round(a2034, 2),
                   "top": top, "p194": [round(lens[L, YT.index('194')].item(), 2) for L in range(NL)],
                   "p195": [round(lens[L, YT.index('195')].item(), 2) for L in range(NL)]})
        print(who, nm, "→", ans, "| #4283:", round(a4283, 2), "| 各层:", " ".join(top[i] for i in range(14, 32)))
finally:
    for h in hk: h.remove()
json.dump(E1, open("/content/raw_up/exp1_summary.json", "w"), ensure_ascii=False)
# ---------- 实验2：换血（激活修补）----------
def name_span(nm, ids):
    full = tok.decode(ids[0]); pre = ids_q("@@").tolist()[0]
    # 前缀=问题模板在人名之前的部分，后缀=之后的部分，按逐词块比较得出
    a = ids[0].tolist(); i = 0
    while i < min(len(a), len(pre)) and a[i] == pre[i]: i += 1
    j = 0
    while j < min(len(a), len(pre)) - i and a[-1 - j] == pre[-1 - j]: j += 1
    return i, len(a) - j          # 人名词块 [i, len-j)
def run_patch(src_nm, tgt_nm, tag):
    s_ids, t_ids = ids_q(src_nm), ids_q(tgt_nm)
    SO = {}
    hc = [LAYS[L].register_forward_hook(lambda m, a, o, L=L: SO.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0].detach().clone())) for L in range(NL)]
    try:
        with torch.no_grad(): model(s_ids)
    finally:
        for h in hc: h.remove()
    with torch.no_grad(): to = model(t_ids)
    s0, s1 = name_span(src_nm, s_ids); t0, t1 = name_span(tgt_nm, t_ids)
    Ts, Tt = s_ids.shape[1], t_ids.shape[1]
    k = min(s1 - s0, t1 - t0)
    # 位置对应：人名的最后k个词块从右对齐；人名后面的所有词块（问题后半句+聊天格式）逐个从右对齐
    pairs = [(t1 - k + q, s1 - k + q, "人名:" + tok.decode([t_ids[0, t1 - k + q].item()]).strip()) for q in range(k)]
    pairs += [(t1 + q, s1 + q, "后文:" + tok.decode([t_ids[0, t1 + q].item()]).replace("\n", "\\n")) for q in range(Tt - t1)]
    base = to.logits[0, -1].float(); bp = torch.softmax(base[YI], -1)
    rows = [[tag, "不修补", -1, "", round((base[I195] - base[I194]).item(), 3), round(bp[YT.index('195')].item(), 3), round(bp[YT.index('194')].item(), 3)]]
    raw = {"src": src_nm, "tgt": tgt_nm, "pairs": pairs, "base_year_probs": bp.cpu(), "grid": {}}
    PATCH = {}
    def mk(L):
        def f(m, a, o):
            h = o[0] if isinstance(o, tuple) else o
            if L in PATCH and h.shape[1] == Tt:
                x = h.clone()
                for tp, sp in PATCH[L]: x[0, tp] = SO[L][sp].to(x.dtype)
                return ((x,) + tuple(o[1:])) if isinstance(o, tuple) else x
        return f
    hk = [LAYS[L].register_forward_hook(mk(L)) for L in range(NL)]
    try:
        for L in range(NL):
            for (tp, sp, lab) in pairs + [("ALLNAME", None, "人名全部"), ("ALL", None, "人名+后文全部")]:
                if tp == "ALLNAME": PATCH = {L: [(a, b) for a, b, l in pairs if l.startswith("人名")]}
                elif tp == "ALL": PATCH = {L: [(a, b) for a, b, l in pairs]}
                else: PATCH = {L: [(tp, sp)]}
                with torch.no_grad(): lg = model(t_ids).logits[0, -1].float()
                p = torch.softmax(lg[YI], -1)
                raw["grid"][(L, lab)] = p.cpu()
                rows.append([tag, lab, L + 1, "", round((lg[I195] - lg[I194]).item(), 3), round(p[YT.index('195')].item(), 3), round(p[YT.index('194')].item(), 3)])
            # 每层对“人名最后一个词块”“最后一个位置”“人名全部”各生成完整答案
            for lab, pl in [("人名最后词块", [(t1 - 1, s1 - 1)]), ("最后位置", [(Tt - 1, Ts - 1)]), ("人名全部", [(a, b) for a, b, l in pairs if l.startswith("人名")])]:
                PATCH = {L: pl}; g = gen(t_ids)
                rows.append([tag, "生成:" + lab, L + 1, g, "", "", ""])
    finally:
        PATCH = {}
        for h in hk: h.remove()
    torch.save(raw, f"/content/raw_up/exp2_{tag}.pt")
    return rows, pairs
R2 = []
for src, tgt, tag in [("Akira Toriyama", "Shinzo Abe", "鸟山明→安倍"), ("Shinzo Abe", "Akira Toriyama", "安倍→鸟山明"),
                      ("Akira Toriyama", "Hayao Miyazaki", "鸟山明→宫崎骏")]:
    t0 = time.time(); rows, pairs = run_patch(src, tgt, tag); R2 += rows
    print(tag, "位置:", [p[2] for p in pairs], "用时", round(time.time() - t0), "秒")
import csv
with open("/content/raw_up/exp2_grid.csv", "w", newline="") as f: csv.writer(f).writerows([["方向", "修补位置", "层", "生成答案", "195减194分差", "P195", "P194"]] + R2)
OUT = json.dumps({"e1": E1, "r2": R2}, ensure_ascii=False).replace("=", "＝").replace(";", "；")
display(Javascript('window.top.postMessage({__rows:' + json.dumps(OUT) + '},"*")'))
print("完成，共", len(R2), "行")
