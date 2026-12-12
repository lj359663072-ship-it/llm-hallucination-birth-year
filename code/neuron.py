CORRECT=[('Yasunari Kawabata', '1899'), ('Osamu Dazai', '1909'), ('Shusaku Endo', '1923'), ('Kanae Minato', '1973'), ('Akira Kurosawa', '1910'), ('Nagisa Oshima', '1932'), ('Masashi Kishimoto', '1974'), ('Ken Watanabe', '1959'), ('Seiji Ozawa', '1935'), ('Takashi Murakami', '1962'), ('Kenzo Tange', '1913'), ('Ichiro Suzuki', '1973'), ('Yu Darvish', '1986'), ('Emperor Naruhito', '1960'), ('Hokusai', '1760'), ('Eileen Chang', '1920'), ('Gao Xingjian', '1940'), ('Hu Shih', '1891'), ('Jia Zhangke', '1970'), ('John Woo', '1946'), ('Bruce Lee', '1940'), ('Tony Leung Chiu-wai', '1962'), ('Yo-Yo Ma', '1955'), ('Liu Xiang', '1983'), ('Xi Jinping', '1953'), ('Zhu Rongji', '1928'), ('Lee Teng-hui', '1923'), ('Puyi', '1906'), ('Kang Youwei', '1858'), ('Ai Weiwei', '1957'), ('Qian Xuesen', '1911'), ('Zheng He', '1371'), ('Charles Darwin', '1809'), ('Thomas Edison', '1847'), ('Richard Feynman', '1918'), ('Werner Heisenberg', '1901'), ('Robert Oppenheimer', '1904'), ('Ada Lovelace', '1815'), ('Edsger Dijkstra', '1930'), ('Ken Thompson', '1943'), ('Bill Gates', '1955'), ('Mark Zuckerberg', '1984'), ('Larry Page', '1973'), ('William Shakespeare', '1564'), ('Leo Tolstoy', '1828'), ('Ernest Hemingway', '1899'), ('Virginia Woolf', '1882'), ('Jorge Luis Borges', '1899'), ('Victor Hugo', '1802'), ('Agatha Christie', '1890'), ('Ludwig van Beethoven', '1770'), ('Pyotr Ilyich Tchaikovsky', '1840'), ('Vincent van Gogh', '1853'), ('Salvador Dali', '1904'), ('Winston Churchill', '1874'), ('Mahatma Gandhi', '1869'), ('Barack Obama', '1961'), ('Vladimir Putin', '1952'), ('Marilyn Monroe', '1926'), ('John Lennon', '1940'), ('Bob Dylan', '1941'), ('Michael Jordan', '1963'), ('Lionel Messi', '1987')]
import torch, numpy as np, json, random, collections, time
import bitsandbytes.functional as bnbF
from IPython.display import Javascript, display
LAY = [28, 29, 30, 31]          # 第29~32层（从0数是28~31）
NI = model.config.intermediate_size
QP = "In what year was {} born? Answer with only the year."
def enc(msgs): return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
def ids_q(n): return enc([{"role": "user", "content": QP.format(n)}])
@torch.no_grad()
def gen(ids, n=8):
    g = model.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
WD = {}
for L in LAY:
    w = model.model.layers[L].mlp.down_proj.weight
    WD[L] = (bnbF.dequantize_4bit(w.data, w.quant_state) if hasattr(w, "quant_state") else w.data).float()
wf = model.model.norm.weight.float()
eps = lambda m: getattr(m, "variance_epsilon", getattr(m, "eps", 1e-6))
ZERO = {}; CAP = {}
def zero_hook(L):
    def f(m, a):
        if L in ZERO:
            x = a[0].clone(); x[..., ZERO[L]] = 0; return (x,)
    return f
for L in LAY:
    model.model.layers[L].mlp.down_proj.register_forward_pre_hook(zero_hook(L))
    model.model.layers[L].mlp.down_proj.register_forward_pre_hook(lambda m, a, L=L: CAP.__setitem__(("a", L), a[0][0, -1].detach().float()))
    model.model.layers[L].mlp.register_forward_hook(lambda m, a, o, L=L: CAP.__setitem__(("y", L), o[0, -1].detach().float()))
model.model.norm.register_forward_hook(lambda m, a, o: CAP.__setitem__("fin", a[0][0, -1].detach().float()))

def decide(n, gold, raw):
    gi = tok(gold, add_special_tokens=False)["input_ids"]; ri = tok(raw, add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(gi), len(ri)) and gi[k] == ri[k]: k += 1
    if k >= min(len(gi), len(ri)): return None
    ids = ids_q(n)
    if k: ids = torch.cat([ids, torch.tensor([gi[:k]], device=ids.device)], 1)
    return ids, gi[k], ri[k]
@torch.no_grad()
def attrib(ids, c, w):
    CAP.clear(); lg = model(ids).logits[0, -1].float(); diff = (lg[c] - lg[w]).item()
    rf = torch.sqrt((CAP["fin"] ** 2).mean() + eps(model.model.norm))
    d = (model.lm_head.weight[c].float() - model.lm_head.weight[w].float()) * wf / rf
    out = []
    for L in LAY:
        ln = model.model.layers[L].post_feedforward_layernorm
        y = CAP[("y", L)]; ry = torch.sqrt((y ** 2).mean() + eps(ln))
        per = ((ln.weight.float() * d) @ WD[L]) / ry
        out.append(CAP[("a", L)] * per)
    return diff, torch.cat(out).cpu()
def set_zero(g):
    ZERO.clear()
    for x in g: ZERO.setdefault(LAY[x // NI], []).append(x % NI)
    for L in list(ZERO): ZERO[L] = torch.tensor(ZERO[L], device=model.device)
@torch.no_grad()
def run_with(g, ids, c, w, n):
    set_zero(g)
    try:
        lg = model(ids).logits[0, -1].float(); ans = gen(ids_q(n))
    finally:
        ZERO.clear()
    return (lg[c] - lg[w]).item(), ans
nm = lambda x: f"第{LAY[x // NI] + 1}层#{x % NI}"

WRONG = [("John F. Kennedy", "1917"), ("Shinzo Abe", "1954"), ("Haruki Murakami", "1949"), ("Akiko Yosano", "1878"), ("Osamu Tezuka", "1928"), ("Ba Jin", "1904"), ("Mao Zedong", "1893"), ("Liu Shaoqi", "1898"), ("Su Shi", "1037"), ("Rembrandt", "1606")]
KS = [1, 10, 100]; SEEDS = [0, 1, 2, 3, 4]
out, ROWS, TOP = [], [], {}
for n, gold in WRONG:
    raw = gen(ids_q(n)); dd = decide(n, gold, raw)
    if gold in raw or dd is None:
        out.append(f"{n}: 这次回答 {raw}，不是错题或无法比较，跳过"); continue
    ids, c, w = dd; diff, con = attrib(ids, c, w)
    order = torch.argsort(con).tolist(); TOP[n] = (order, ids, c, w, raw, diff, con)
    neg = con[con < 0].sum().item(); pos = con[con > 0].sum().item()
    out.append(f"【{n}】正确{gold} 模型答{raw}｜比较词块 {tok.decode([c])!r} vs {tok.decode([w])!r}｜对错分差 {diff:+.2f}｜29~32层MLP神经元：推向正确合计 {pos:+.2f}，推向错误合计 {neg:+.2f}")
    out.append("  推向错误最猛的10个：" + "，".join(f"{nm(x)}({con[x]:+.2f})" for x in order[:10]))
    for k in KS:
        d2, a2 = run_with(order[:k], ids, c, w, n)
        rf = []; rd = []
        for s in SEEDS:
            g = random.Random(s * 1000 + k).sample(range(len(LAY) * NI), k)
            d3, a3 = run_with(g, ids, c, w, n); rf.append(gold in a3); rd.append(d3)
        out.append(f"  关最负{k}个：分差 {diff:+.2f}→{d2:+.2f}，回答 {a2} {'✔恢复正确' if gold in a2 else '✘'}｜随机关{k}个(5次)：恢复 {sum(rf)}/5，平均分差 {np.mean(rd):+.2f}")
        ROWS.append([n, gold, raw, k, f"{diff:.2f}", f"{d2:.2f}", a2, int(gold in a2), sum(rf), f"{np.mean(rd):.2f}"])
# 是不是同一批神经元
names = list(TOP)
sets = {n: set(TOP[n][0][:100]) for n in names}
cnt = collections.Counter(x for n in names for x in sets[n])
COMMON = [x for x, v in cnt.most_common() if v >= 3]
out.append(f"同一批吗：各题前100个最负神经元，和肯尼迪重合的个数：" + "，".join(f"{n}:{len(sets[n] & sets.get('John F. Kennedy', set()))}" for n in names if n != "John F. Kennedy"))
out.append(f"在≥3道错题里都排进前100的神经元：{len(COMMON)} 个：" + "，".join(f"{nm(x)}×{cnt[x]}" for x in COMMON[:15]))
KEN = TOP.get("John F. Kennedy", [None])[0]
for n in names:
    order, ids, c, w, raw, diff, con = TOP[n]; gold = dict(WRONG)[n]
    s = []
    if KEN and n != "John F. Kennedy":
        _, a = run_with(KEN[:100], ids, c, w, n); s.append(f"关肯尼迪的前100个→{a}{'✔' if gold in a else ''}")
    if COMMON:
        _, a = run_with(COMMON, ids, c, w, n); s.append(f"关共同的{len(COMMON)}个→{a}{'✔' if gold in a else ''}")
    out.append(f"  {n}：" + "；".join(s))
# 原本答对的63题有没有受影响
U10 = sorted(set(x for n in names for x in TOP[n][0][:10]))
SETS = [("肯尼迪前1个", KEN[:1] if KEN else []), ("肯尼迪前10个", KEN[:10] if KEN else []), ("肯尼迪前100个", KEN[:100] if KEN else []), (f"共同的{len(COMMON)}个", COMMON), (f"各错题前10个合起来{len(U10)}个", U10), ("随机100个", random.Random(99).sample(range(len(LAY) * NI), 100))]
CORR_ROWS = []
for lab, g in SETS:
    if not g: continue
    bad = []
    for n, gold in CORRECT:
        set_zero(g)
        try: a = gen(ids_q(n))
        finally: ZERO.clear()
        if gold not in a: bad.append(f"{n}→{a}")
        CORR_ROWS.append([lab, n, gold, a, int(gold in a)])
    out.append(f"答对的63题，关掉{lab}后：仍对 {63 - len(bad)}/63；变错：{bad[:8]}")
S = "\n".join(out); print(S)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
TOPLIST = "\n".join(f"{n}|{i + 1}|{nm(x)}|{TOP[n][6][x]:.3f}" for n in names for i, x in enumerate(TOP[n][0][:20]))
