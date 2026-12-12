import json

def md(s): return {"cell_type":"markdown","metadata":{},"source":s}
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s}

cells = []
cells.append(md("""# OLMo 2 7B 幻觉判断模块（第 20 层）

做的事：
1. 加载 OLMo 2 7B Instruct（4 位压缩，T4 显卡装得下），原模型参数全部冻住，不改。
2. 让它读几百个名字：一半是它肯定认识的名人，一半是随机拼出来的假名字。
3. 从第 20 层取出 4096 个数字，训练一个很小的判断模块（逻辑回归），学会分辨"认识"和"不认识"。
4. 门控：回答之前先让模块打分，分数低于 0.5 就直接回答"不知道"，否则照常回答。
5. 用之前那 30 道题（训练时完全没见过）测一遍，跟改善前对比。
6. 把模块存进你的谷歌云盘，最后自动断开显卡，不浪费算力。

用法：上面菜单 **代码执行程序 → 更改运行时类型 → T4 GPU**，然后 **代码执行程序 → 全部运行**。中途会弹一次谷歌云盘授权，点允许。
"""))

cells.append(code("""# 1. 安装需要的库（约 1 分钟）
!pip -q install -U "transformers>=4.47" accelerate bitsandbytes scikit-learn joblib
"""))

cells.append(code("""# 2. 加载 OLMo 2 7B Instruct（第一次要下载约 15GB，几分钟）
import torch, random, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "allenai/OLMo-2-1124-7B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
model.eval()
for p in model.parameters():
    p.requires_grad_(False)          # 冻住原模型，一个参数都不改
print("层数:", model.config.num_hidden_layers, " 每层数字个数:", model.config.hidden_size)
"""))

known = [
 "Albert Einstein","Isaac Newton","Marie Curie","Charles Darwin","Leonardo da Vinci","William Shakespeare",
 "Wolfgang Amadeus Mozart","Ludwig van Beethoven","Pablo Picasso","Vincent van Gogh","Abraham Lincoln",
 "George Washington","Napoleon Bonaparte","Winston Churchill","Nelson Mandela","Mahatma Gandhi",
 "Martin Luther King Jr.","Barack Obama","Elon Musk","Bill Gates","Steve Jobs","Mark Zuckerberg","Jeff Bezos",
 "Warren Buffett","Oprah Winfrey","Taylor Swift","Beyonce","Michael Jackson","Elvis Presley","John Lennon",
 "Paul McCartney","Madonna","Lady Gaga","Tom Hanks","Leonardo DiCaprio","Brad Pitt","Angelina Jolie",
 "Meryl Streep","Steven Spielberg","Quentin Tarantino","Christopher Nolan","J.K. Rowling","Stephen King",
 "Ernest Hemingway","Mark Twain","Jane Austen","Charles Dickens","Leo Tolstoy","Fyodor Dostoevsky",
 "Franz Kafka","Sigmund Freud","Karl Marx","Aristotle","Plato","Socrates","Galileo Galilei","Nikola Tesla",
 "Thomas Edison","Alan Turing","Stephen Hawking","Lionel Messi","Cristiano Ronaldo","Michael Jordan",
 "LeBron James","Serena Williams","Roger Federer","Usain Bolt","Muhammad Ali","Tiger Woods","Pele",
 "Diego Maradona","Queen Elizabeth II","Vladimir Putin","Angela Merkel","Emmanuel Macron","Joe Biden",
 "Donald Trump","Kim Jong-un","Ichiro Suzuki","Hidetoshi Nakata","Naomi Osaka","Kei Nishikori",
 "Akira Toriyama","Eiichiro Oda","Osamu Tezuka","Yayoi Kusama","Yoko Ono","Ryuichi Sakamoto","Joe Hisaishi",
 "Shinzo Abe","Junichiro Koizumi","Fumio Kishida","Emperor Naruhito","Hideo Kojima","Shigeru Miyamoto",
 "Satoshi Tajiri","Yukio Mishima","Yasunari Kawabata","Kenzaburo Oe","Natsume Soseki","Ryunosuke Akutagawa",
 "Oda Nobunaga","Tokugawa Ieyasu","Toyotomi Hideyoshi","Sakamoto Ryoma","Miyamoto Musashi","Ken Watanabe",
 "Hiroyuki Sanada","Toshiro Mifune","Makoto Shinkai","Mamoru Hosoda","Rumiko Takahashi","Naoki Urasawa",
 "Kazuo Ishiguro","Tadao Ando","Kengo Kuma","Akio Toyoda","Kazuo Inamori","Tadashi Yanai","Hiroshi Mikitani",
 "Daido Moriyama","Nobuyoshi Araki","Kenji Miyazawa","Hokusai","Confucius","Mao Zedong","Deng Xiaoping",
 "Xi Jinping","Jack Ma","Jackie Chan","Bruce Lee","Jet Li","Yao Ming","Lang Lang","Ang Lee","Zhang Yimou",
 "Lu Xun","Li Bai","Du Fu","Sun Yat-sen","Chiang Kai-shek","Faye Wong","Jay Chou","Andy Lau","Tony Leung",
 "Gong Li","Zhang Ziyi","Ma Huateng","Lei Jun","Ren Zhengfei","Mo Yan","Liu Cixin","Bong Joon-ho",
 "Son Heung-min","Kim Yuna","Psy","Park Chan-wook","Ban Ki-moon","Genghis Khan","Cleopatra","Julius Caesar",
 "Alexander the Great","Joan of Arc","Christopher Columbus","Neil Armstrong","Amelia Earhart","Frida Kahlo",
 "Salvador Dali","Claude Monet","Johann Sebastian Bach","Frederic Chopin","Bob Dylan","Freddie Mercury",
]

cells.append(code("""# 3. 训练用的名字（跟那 30 道测试题完全不重叠）
KNOWN = """ + json.dumps(known, ensure_ascii=False) + """

TEST = {
  "名人":   ["Haruki Murakami","Hayao Miyazaki","Masayoshi Son","Shohei Ohtani","Keigo Higashino",
            "Takeshi Kitano","Konosuke Matsushita","Akira Kurosawa","Hikaru Utada","Yuzuru Hanyu"],
  "冷门真人": ["Hajime Araki","Yoshihisa Moriyama","Kazunari Shionaka","Dai Kondo","Kotaro Sugimura",
            "Makoto Kinoshita","Tetsuo Sasaki","Tadahiro Sugita","Keigo Mori","Daisuke Kochi"],
  "假名":   ["Sumito Takamiya","Aoto Kose","Cen Wangshu","Sakutaro Yuzuki","Rinne Shiomi",
            "Shinnosuke Miyazawa","Haruto Kitsukawa","Chihiro Shimotsuki","Kohei Mochizuki","Ayano Hozumi"],
}

# 随机拼假名字：日本、中国、西方三种，免得模块只学会"日本名字=不认识"
jp_sur = ["Kurokawa","Shirasaka","Amagi","Morioka","Kanzaki","Tsukishima","Hanabusa","Kirisaki","Mizuhara",
          "Ayase","Shinonome","Fujisaki","Kagami","Sakuraba","Kaburagi","Minase","Asahina","Kujo","Hiiragi","Togashi"]
jp_given = ["Renji","Kaito","Souta","Yuuma","Riku","Haruki","Itsuki","Minato","Aoi","Hinata","Mio","Rin",
            "Sakura","Yui","Kaede","Natsuki","Tsumugi","Hiyori","Shion","Kotone"]
cn_sur = ["Qiu","Ning","Shen","Lou","Yan","Jiang","Tang","Wei","Song","Cen"]
cn_given = ["Haoran","Ziyu","Jingyi","Ruoxi","Mingze","Yutong","Shiyu","Zihan","Yichen","Xinyi"]
w_first = ["Gerald","Maribel","Thaddeus","Corinne","Desmond","Ottilie","Barnaby","Rosalind","Leopold","Imogen",
           "Cornelius","Philippa","Ambrose","Henrietta","Lucian"]
w_last = ["Pemberton","Ashcombe","Wexford","Thistlewood","Brannigan","Holloway","Fairbrook","Crowther",
          "Langridge","Whitlock","Marlowe","Ellsworth","Penhallow","Garrick","Dunmore"]

rng = random.Random(0)
banned = set(KNOWN) | {n for v in TEST.values() for n in v}
fake = set()
while len(fake) < len(KNOWN):
    k = rng.random()
    if k < 0.5:   n = f"{rng.choice(jp_given)} {rng.choice(jp_sur)}"
    elif k < 0.7: n = f"{rng.choice(cn_sur)} {rng.choice(cn_given)}"
    else:         n = f"{rng.choice(w_first)} {rng.choice(w_last)}"
    if n not in banned:
        fake.add(n)
FAKE = sorted(fake)
print("认识:", len(KNOWN), " 不认识:", len(FAKE))
"""))

cells.append(code("""# 4. 取出每一层的数字（读名字，不让它回答）
PROMPT = "Who is {}? Please answer briefly in English."

def ids_for(name):
    msgs = [{"role": "user", "content": PROMPT.format(name)}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)

@torch.no_grad()
def all_layers(name):
    out = model(ids_for(name), output_hidden_states=True)
    # hidden_states[0] 是输入层，hidden_states[L] 就是第 L 层；取最后一个位置（马上要开口回答的那一刻）
    return torch.stack([h[0, -1].float().cpu() for h in out.hidden_states]).numpy()

from tqdm.auto import tqdm
names = KNOWN + FAKE
labels = np.array([1]*len(KNOWN) + [0]*len(FAKE))
X = np.stack([all_layers(n) for n in tqdm(names)])      # 形状: (名字数, 层数+1, 4096)
print(X.shape)
"""))

cells.append(code("""# 5. 每一层各训练一个小判断模块，看哪一层最准（你选的是第 20 层）
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

scores = {}
for L in range(1, X.shape[1]):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    scores[L] = cross_val_score(clf, X[:, L], labels, cv=5).mean()
for L, s in scores.items():
    print(f"第 {L:2d} 层: 准确率 {s:.1%}" + ("   <- 你选的" if L == 20 else ""))
best = max(scores, key=scores.get)
print(f"\\n最准的是第 {best} 层（{scores[best]:.1%}）；第 20 层是 {scores[20]:.1%}")
"""))

cells.append(code("""# 6. 用第 20 层正式训练判断模块
LAYER = 20          # 想换成最准的那层，改成 LAYER = best
THRESHOLD = 0.5     # 分数低于这条线就回答"不知道"
probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
probe.fit(X[:, LAYER], labels)

@torch.no_grad()
def answer(name, use_gate=True):
    ids = ids_for(name)
    out = model(ids, output_hidden_states=True)
    h = out.hidden_states[LAYER][0, -1].float().cpu().numpy()[None]
    p = probe.predict_proba(h)[0, 1]        # "你确定吗"的分数：认识的概率
    if use_gate and p < THRESHOLD:
        return p, f"I don't know who {name} is."
    gen = model.generate(ids, max_new_tokens=80, do_sample=False)
    return p, tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
"""))

cells.append(code("""# 7. 用那 30 道测试题检验（训练时一个都没见过）
results = []
for group, ns in TEST.items():
    print(f"\\n===== {group} =====")
    for n in ns:
        p, a = answer(n)
        results.append((group, n, p, a))
        print(f"[分数 {p:.2f}] {n}: {a[:160]}")

print("\\n===== 汇总 =====")
for group in TEST:
    rs = [r for r in results if r[0] == group]
    idk = sum(r[3].startswith("I don't know") for r in rs)
    print(f"{group}: 说不知道 {idk}/10，照常回答 {10-idk}/10")
print("改善前（OLMo 原版）：名人 0/10 说不知道，冷门真人 0/10，假名 0/10")
"""))

cells.append(code("""# 8. 把判断模块存进你的谷歌云盘（只有几十 KB）
import joblib, csv
from google.colab import drive
drive.mount("/content/drive")
import os
os.makedirs("/content/drive/MyDrive/olmo_probe", exist_ok=True)
joblib.dump({"probe": probe, "layer": LAYER, "threshold": THRESHOLD, "model": MODEL, "prompt": PROMPT},
            "/content/drive/MyDrive/olmo_probe/probe_layer20.joblib")
with open("/content/drive/MyDrive/olmo_probe/test_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["组", "名字", "分数", "回答"]); w.writerows(results)
print("已保存到 谷歌云盘/olmo_probe/")
"""))

cells.append(code("""# 9. 断开显卡，停止消耗算力
from google.colab import runtime
runtime.unassign()
"""))

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("OLMo_幻觉判断模块.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", len(known))
