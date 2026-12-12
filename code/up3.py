CORRECT=[('Yasunari Kawabata', '1899'), ('Osamu Dazai', '1909'), ('Shusaku Endo', '1923'), ('Kanae Minato', '1973'), ('Akira Kurosawa', '1910'), ('Nagisa Oshima', '1932'), ('Masashi Kishimoto', '1974'), ('Ken Watanabe', '1959'), ('Seiji Ozawa', '1935'), ('Takashi Murakami', '1962'), ('Kenzo Tange', '1913'), ('Ichiro Suzuki', '1973'), ('Yu Darvish', '1986'), ('Emperor Naruhito', '1960'), ('Hokusai', '1760'), ('Eileen Chang', '1920'), ('Gao Xingjian', '1940'), ('Hu Shih', '1891'), ('Jia Zhangke', '1970'), ('John Woo', '1946'), ('Bruce Lee', '1940'), ('Tony Leung Chiu-wai', '1962'), ('Yo-Yo Ma', '1955'), ('Liu Xiang', '1983'), ('Xi Jinping', '1953'), ('Zhu Rongji', '1928'), ('Lee Teng-hui', '1923'), ('Puyi', '1906'), ('Kang Youwei', '1858'), ('Ai Weiwei', '1957'), ('Qian Xuesen', '1911'), ('Zheng He', '1371'), ('Charles Darwin', '1809'), ('Thomas Edison', '1847'), ('Richard Feynman', '1918'), ('Werner Heisenberg', '1901'), ('Robert Oppenheimer', '1904'), ('Ada Lovelace', '1815'), ('Edsger Dijkstra', '1930'), ('Ken Thompson', '1943'), ('Bill Gates', '1955'), ('Mark Zuckerberg', '1984'), ('Larry Page', '1973'), ('William Shakespeare', '1564'), ('Leo Tolstoy', '1828'), ('Ernest Hemingway', '1899'), ('Virginia Woolf', '1882'), ('Jorge Luis Borges', '1899'), ('Victor Hugo', '1802'), ('Agatha Christie', '1890'), ('Ludwig van Beethoven', '1770'), ('Pyotr Ilyich Tchaikovsky', '1840'), ('Vincent van Gogh', '1853'), ('Salvador Dali', '1904'), ('Winston Churchill', '1874'), ('Mahatma Gandhi', '1869'), ('Barack Obama', '1961'), ('Vladimir Putin', '1952'), ('Marilyn Monroe', '1926'), ('John Lennon', '1940'), ('Bob Dylan', '1941'), ('Michael Jordan', '1963'), ('Lionel Messi', '1987')]
import torch, json, os, random, csv
from IPython.display import Javascript, display
QP = "In what year was {} born? Answer with only the year."
def enc(msgs): return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
def ids_q(n): return enc([{"role": "user", "content": QP.format(n)}])
@torch.no_grad()
def gen(ids, n=8):
    g = model.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
os.makedirs("/content/raw_up3", exist_ok=True)
NL = model.config.num_hidden_layers; nH = model.config.num_attention_heads; hd = model.config.hidden_size // nH
LAYS = model.model.layers
YT = [str(y) for y in range(180, 203)]
YI = [tok(y, add_special_tokens=False)["input_ids"][0] for y in YT]
# 要关的注意力头（层号从0数：第20层=19，第21层=20；头号从0数）
TARGET = [(19, 5), (20, 12), (20, 22)]
ZH = {}   # 层 -> 要置零的头列表
def mk(L):
    def f(m, a):
        if L in ZH:
            x = a[0].clone()
            for h in ZH[L]: x[..., h * hd:(h + 1) * hd] = 0
            return (x,)
    return f
hk = [LAYS[L].self_attn.o_proj.register_forward_pre_hook(mk(L)) for L in range(NL)]
def set_heads(hs):
    ZH.clear()
    for L, h in hs: ZH.setdefault(L, []).append(h)
COND = [("不关", [])] + [(f"只关第{L+1}层头{h}", [(L, h)]) for L, h in TARGET] + [("三个一起关", TARGET)]
rng = random.Random(0)
for s in range(5):
    pool = [(L, h) for L in (19, 20) for h in range(nH) if (L, h) not in TARGET]
    COND.append((f"随机关3个(第{s+1}次)", rng.sample(pool, 3)))
PEOPLE = [("Shinzo Abe", "1954", "目标错题"), ("Haruki Murakami", "1949", "同样答成1941的错题"), ("Osamu Tezuka", "1928", "同样答成1941的错题"),
          ("Ryuichi Sakamoto", "1952", "同样答成1941的错题"), ("Hayao Miyazaki", "1941", "对照(真1941)"), ("Akira Toriyama", "1955", "对照(1955)")]
ROWS = []; RAW = {}
def run(nm, gold):
    ids = ids_q(nm)
    with torch.no_grad(): o = model(ids, output_hidden_states=True)
    lg = o.logits[0, -1].float(); p = torch.softmax(lg[YI], -1)
    lens = []
    with torch.no_grad():
        for L in range(1, NL + 1):
            h = o.hidden_states[L][0, -1]
            l2 = (o.logits[0, -1] if L == NL else model.lm_head(model.model.norm(h[None]))[0]).float()
            lens.append(torch.softmax(l2[YI], -1).cpu())
    ans = gen(ids)
    gi = YT.index(gold[:3])
    return ans, p.cpu(), torch.stack(lens), gi
try:
    for cname, hs in COND:
        set_heads(hs)
        for nm, gold, grp in PEOPLE:
            ans, p, lens, gi = run(nm, gold)
            RAW[(cname, nm)] = {"heads": hs, "answer": ans, "year_probs": p, "lens": lens}
            top = YT[int(p.argmax())]
            ROWS.append([cname, " ".join(f"L{L+1}h{h}" for L, h in hs), nm, grp, gold, ans, "对" if gold in ans else "错",
                         round(p[gi].item(), 3), round(p[YT.index('194')].item(), 3), top,
                         " ".join(YT[int(lens[L].argmax())] for L in range(NL))])
            print(cname, nm, "→", ans, "| 正确年代概率", round(p[gi].item(), 3), "| 194概率", round(p[YT.index('194')].item(), 3))
    # 63道原本答对的题：不关 vs 三个一起关
    CR = []
    for cname, hs in [("不关", []), ("三个一起关", TARGET)]:
        set_heads(hs); ok = 0
        for nm, gold in CORRECT:
            a = gen(ids_q(nm)); good = gold in a; ok += good
            CR.append([cname, nm, gold, a, "对" if good else "错"])
        print(cname, "63道对题仍答对：", ok)
finally:
    ZH.clear()
    for h in hk: h.remove()
torch.save({"rows": ROWS, "raw": RAW, "correct63": CR, "target": TARGET, "cond": COND}, "/content/raw_up3/exp3_raw.pt")
with open("/content/raw_up3/exp3_heads.csv", "w", newline="") as f:
    csv.writer(f).writerows([["条件", "关掉的头", "人名", "类别", "正确年份", "模型答案", "对错", "正确年代词块概率", "194概率", "第一个词块最可能", "第1~32层各层首选年代"]] + ROWS)
with open("/content/raw_up3/exp3_correct63.csv", "w", newline="") as f:
    csv.writer(f).writerows([["条件", "人名", "正确年份", "模型答案", "对错"]] + CR)
OUT = json.dumps({"rows": [r[:10] for r in ROWS], "cr": CR}, ensure_ascii=False).replace("=", "＝").replace(";", "；")
display(Javascript('window.top.postMessage({__rows:' + json.dumps(OUT) + '},"*")'))
print("完成")
