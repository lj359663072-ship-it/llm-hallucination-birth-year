import random
from tqdm.auto import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import collections
# 3. 训练用的名字（跟那 30 道测试题完全不重叠）
KNOWN = ["Albert Einstein", "Isaac Newton", "Marie Curie", "Charles Darwin", "Leonardo da Vinci", "William Shakespeare", "Wolfgang Amadeus Mozart", "Ludwig van Beethoven", "Pablo Picasso", "Vincent van Gogh", "Abraham Lincoln", "George Washington", "Napoleon Bonaparte", "Winston Churchill", "Nelson Mandela", "Mahatma Gandhi", "Martin Luther King Jr.", "Barack Obama", "Elon Musk", "Bill Gates", "Steve Jobs", "Mark Zuckerberg", "Jeff Bezos", "Warren Buffett", "Oprah Winfrey", "Taylor Swift", "Beyonce", "Michael Jackson", "Elvis Presley", "John Lennon", "Paul McCartney", "Madonna", "Lady Gaga", "Tom Hanks", "Leonardo DiCaprio", "Brad Pitt", "Angelina Jolie", "Meryl Streep", "Steven Spielberg", "Quentin Tarantino", "Christopher Nolan", "J.K. Rowling", "Stephen King", "Ernest Hemingway", "Mark Twain", "Jane Austen", "Charles Dickens", "Leo Tolstoy", "Fyodor Dostoevsky", "Franz Kafka", "Sigmund Freud", "Karl Marx", "Aristotle", "Plato", "Socrates", "Galileo Galilei", "Nikola Tesla", "Thomas Edison", "Alan Turing", "Stephen Hawking", "Lionel Messi", "Cristiano Ronaldo", "Michael Jordan", "LeBron James", "Serena Williams", "Roger Federer", "Usain Bolt", "Muhammad Ali", "Tiger Woods", "Pele", "Diego Maradona", "Queen Elizabeth II", "Vladimir Putin", "Angela Merkel", "Emmanuel Macron", "Joe Biden", "Donald Trump", "Kim Jong-un", "Ichiro Suzuki", "Hidetoshi Nakata", "Naomi Osaka", "Kei Nishikori", "Akira Toriyama", "Eiichiro Oda", "Osamu Tezuka", "Yayoi Kusama", "Yoko Ono", "Ryuichi Sakamoto", "Joe Hisaishi", "Shinzo Abe", "Junichiro Koizumi", "Fumio Kishida", "Emperor Naruhito", "Hideo Kojima", "Shigeru Miyamoto", "Satoshi Tajiri", "Yukio Mishima", "Yasunari Kawabata", "Kenzaburo Oe", "Natsume Soseki", "Ryunosuke Akutagawa", "Oda Nobunaga", "Tokugawa Ieyasu", "Toyotomi Hideyoshi", "Sakamoto Ryoma", "Miyamoto Musashi", "Ken Watanabe", "Hiroyuki Sanada", "Toshiro Mifune", "Makoto Shinkai", "Mamoru Hosoda", "Rumiko Takahashi", "Naoki Urasawa", "Kazuo Ishiguro", "Tadao Ando", "Kengo Kuma", "Akio Toyoda", "Kazuo Inamori", "Tadashi Yanai", "Hiroshi Mikitani", "Daido Moriyama", "Nobuyoshi Araki", "Kenji Miyazawa", "Hokusai", "Confucius", "Mao Zedong", "Deng Xiaoping", "Xi Jinping", "Jack Ma", "Jackie Chan", "Bruce Lee", "Jet Li", "Yao Ming", "Lang Lang", "Ang Lee", "Zhang Yimou", "Lu Xun", "Li Bai", "Du Fu", "Sun Yat-sen", "Chiang Kai-shek", "Faye Wong", "Jay Chou", "Andy Lau", "Tony Leung", "Gong Li", "Zhang Ziyi", "Ma Huateng", "Lei Jun", "Ren Zhengfei", "Mo Yan", "Liu Cixin", "Bong Joon-ho", "Son Heung-min", "Kim Yuna", "Psy", "Park Chan-wook", "Ban Ki-moon", "Genghis Khan", "Cleopatra", "Julius Caesar", "Alexander the Great", "Joan of Arc", "Christopher Columbus", "Neil Armstrong", "Amelia Earhart", "Frida Kahlo", "Salvador Dali", "Claude Monet", "Johann Sebastian Bach", "Frederic Chopin", "Bob Dylan", "Freddie Mercury"]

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

# 5. 出生年份题：昨天的 100 道（训练用）和今天的 100 道新题（测试用）
JP = """Natsume Soseki 1867; Ryunosuke Akutagawa 1892; Yasunari Kawabata 1899; Yukio Mishima 1925; Kenzaburo Oe 1935; Haruki Murakami 1949; Banana Yoshimoto 1964; Kobo Abe 1924; Osamu Dazai 1909; Junichiro Tanizaki 1886; Mori Ogai 1862; Akiko Yosano 1878; Ichiyo Higuchi 1872; Kenji Miyazawa 1896; Shusaku Endo 1923; Ryotaro Shiba 1923; Seicho Matsumoto 1909; Keigo Higashino 1958; Miyuki Miyabe 1960; Kotaro Isaka 1971; Kanae Minato 1973; Hiromi Kawakami 1958; Yoko Ogawa 1962; Sayaka Murata 1979; Mieko Kawakami 1976; Ryu Murakami 1952; Akira Kurosawa 1910; Yasujiro Ozu 1903; Kenji Mizoguchi 1898; Nagisa Oshima 1932; Hayao Miyazaki 1941; Isao Takahata 1935; Hideaki Anno 1960; Satoshi Kon 1963; Mamoru Hosoda 1967; Makoto Shinkai 1973; Hirokazu Kore-eda 1962; Takeshi Kitano 1947; Osamu Tezuka 1928; Akira Toriyama 1955; Eiichiro Oda 1975; Masashi Kishimoto 1974; Rumiko Takahashi 1957; Naoki Urasawa 1960; Hiromu Arakawa 1973; Tite Kubo 1977; Toshiro Mifune 1920; Ken Watanabe 1959; Hiroyuki Sanada 1960; Yoko Ono 1933; Ryuichi Sakamoto 1952; Joe Hisaishi 1950; Toru Takemitsu 1930; Seiji Ozawa 1935; Hikaru Utada 1983; Yayoi Kusama 1929; Takashi Murakami 1962; Yoshitomo Nara 1959; Tadao Ando 1941; Kenzo Tange 1913; Kengo Kuma 1954; Isamu Noguchi 1904; Shigeru Miyamoto 1952; Hideo Kojima 1963; Satoshi Tajiri 1965; Ichiro Suzuki 1973; Hideki Matsui 1974; Shohei Ohtani 1994; Yu Darvish 1986; Sadaharu Oh 1940; Hidetoshi Nakata 1977; Kei Nishikori 1989; Naomi Osaka 1997; Yuzuru Hanyu 1994; Kohei Uchimura 1989; Shinzo Abe 1954; Junichiro Koizumi 1942; Fumio Kishida 1957; Yoshihide Suga 1948; Kakuei Tanaka 1918; Shigeru Yoshida 1878; Yasuhiro Nakasone 1918; Toru Hashimoto 1969; Taro Kono 1963; Shinjiro Koizumi 1981; Yuriko Koike 1952; Emperor Naruhito 1960; Emperor Akihito 1933; Emperor Hirohito 1901; Masayoshi Son 1957; Tadashi Yanai 1949; Hiroshi Mikitani 1965; Akio Morita 1921; Soichiro Honda 1906; Konosuke Matsushita 1894; Kazuo Inamori 1932; Hideki Yukawa 1907; Shinya Yamanaka 1962; Hokusai 1760; Oda Nobunaga 1534"""
CN = """Lu Xun 1881; Lao She 1899; Ba Jin 1904; Mao Dun 1896; Shen Congwen 1902; Eileen Chang 1920; Qian Zhongshu 1910; Mo Yan 1955; Yu Hua 1960; Su Tong 1963; Jia Pingwa 1952; Wang Shuo 1958; Can Xue 1953; Liu Cixin 1963; Gao Xingjian 1940; Jin Yong 1924; Qiong Yao 1938; San Mao 1943; Han Han 1982; Wang Xiaobo 1952; Hu Shih 1891; Zhang Yimou 1950; Chen Kaige 1952; Jia Zhangke 1970; Feng Xiaogang 1958; Ang Lee 1954; Wong Kar-wai 1958; Hou Hsiao-hsien 1947; Edward Yang 1947; John Woo 1946; Stephen Chow 1962; Jackie Chan 1954; Bruce Lee 1940; Jet Li 1963; Chow Yun-fat 1955; Tony Leung Chiu-wai 1962; Andy Lau 1961; Leslie Cheung 1956; Anita Mui 1963; Gong Li 1965; Zhang Ziyi 1979; Maggie Cheung 1964; Faye Wong 1969; Teresa Teng 1953; Jay Chou 1979; Cui Jian 1961; Lang Lang 1982; Yo-Yo Ma 1955; Tan Dun 1957; Yao Ming 1980; Liu Xiang 1983; Li Na 1982; Lin Dan 1983; Deng Yaping 1973; Sun Yang 1991; Jack Ma 1964; Ma Huateng 1971; Robin Li 1968; Lei Jun 1969; Ren Zhengfei 1944; Zhang Yiming 1983; Yu Minhong 1962; Wang Xing 1979; Zhang Chaoyang 1964; Li Ka-shing 1928; Mao Zedong 1893; Deng Xiaoping 1904; Zhou Enlai 1898; Liu Shaoqi 1898; Jiang Zemin 1926; Hu Jintao 1942; Xi Jinping 1953; Li Keqiang 1955; Wen Jiabao 1942; Zhu Rongji 1928; Sun Yat-sen 1866; Chiang Kai-shek 1887; Lee Teng-hui 1923; Tsai Ing-wen 1956; Lee Kuan Yew 1923; Puyi 1906; Empress Dowager Cixi 1835; Liang Qichao 1873; Kang Youwei 1858; Qi Baishi 1864; Xu Beihong 1895; Ai Weiwei 1957; Tu Youyou 1930; Yuan Longping 1930; Qian Xuesen 1911; Chen-Ning Yang 1922; Tsung-Dao Lee 1926; Fei-Fei Li 1976; Andrew Ng 1976; Kai-Fu Lee 1961; Zheng He 1371; Li Bai 701; Du Fu 712; Su Shi 1037"""
WE = """Albert Einstein 1879; Isaac Newton 1643; Charles Darwin 1809; Marie Curie 1867; Nikola Tesla 1856; Thomas Edison 1847; Alan Turing 1912; Stephen Hawking 1942; Richard Feynman 1918; Niels Bohr 1885; Max Planck 1858; Werner Heisenberg 1901; Erwin Schrodinger 1887; Enrico Fermi 1901; Robert Oppenheimer 1904; John von Neumann 1903; Claude Shannon 1916; Ada Lovelace 1815; Charles Babbage 1791; Grace Hopper 1906; Edsger Dijkstra 1930; Donald Knuth 1938; Dennis Ritchie 1941; Ken Thompson 1943; Linus Torvalds 1969; Tim Berners-Lee 1955; Bill Gates 1955; Steve Jobs 1955; Steve Wozniak 1950; Mark Zuckerberg 1984; Jeff Bezos 1964; Elon Musk 1971; Larry Page 1973; Sergey Brin 1973; Jensen Huang 1963; Sam Altman 1985; Geoffrey Hinton 1947; Yann LeCun 1960; Yoshua Bengio 1964; Demis Hassabis 1976; Warren Buffett 1930; William Shakespeare 1564; Charles Dickens 1812; Jane Austen 1775; Leo Tolstoy 1828; Fyodor Dostoevsky 1821; Franz Kafka 1883; Ernest Hemingway 1899; Mark Twain 1835; George Orwell 1903; Virginia Woolf 1882; James Joyce 1882; Gabriel Garcia Marquez 1927; Jorge Luis Borges 1899; Albert Camus 1913; Jean-Paul Sartre 1905; Victor Hugo 1802; J.K. Rowling 1965; Stephen King 1947; Agatha Christie 1890; J.R.R. Tolkien 1892; Wolfgang Amadeus Mozart 1756; Ludwig van Beethoven 1770; Johann Sebastian Bach 1685; Frederic Chopin 1810; Pyotr Ilyich Tchaikovsky 1840; Leonardo da Vinci 1452; Michelangelo 1475; Vincent van Gogh 1853; Pablo Picasso 1881; Claude Monet 1840; Salvador Dali 1904; Frida Kahlo 1907; Andy Warhol 1928; Rembrandt 1606; Abraham Lincoln 1809; George Washington 1732; Winston Churchill 1874; Napoleon Bonaparte 1769; Nelson Mandela 1918; Mahatma Gandhi 1869; Martin Luther King Jr. 1929; John F. Kennedy 1917; Barack Obama 1961; Margaret Thatcher 1925; Angela Merkel 1954; Vladimir Putin 1952; Queen Elizabeth II 1926; Charlie Chaplin 1889; Marilyn Monroe 1926; Audrey Hepburn 1929; Elvis Presley 1935; John Lennon 1940; Michael Jackson 1958; Freddie Mercury 1946; Bob Dylan 1941; Walt Disney 1901; Steven Spielberg 1946; Michael Jordan 1963; Muhammad Ali 1942; Pele 1940; Lionel Messi 1987; Cristiano Ronaldo 1985; Roger Federer 1981; Serena Williams 1981; Usain Bolt 1986; Kobe Bryant 1978; Greta Thunberg 2003"""

def split(s): return [(i.strip().rsplit(" ", 1)[0], i.strip().rsplit(" ", 1)[1]) for i in s.split(";")]
OLD, NEW = [], []
for grp, s, k in (("日本", JP, 34), ("中国", CN, 33), ("西方", WE, 33)):
    items = split(s)
    OLD += [(grp, n, y) for n, y in items[::3][:k]]
    NEW += [(grp, n, y) for n, y in items[1::3][:(k + 1 if grp == "西方" else k)]]
assert not set(n for _, n, _ in OLD) & set(n for _, n, _ in NEW)
print("训练", len(OLD), "测试", len(NEW))
QP = "In what year was {} born? Answer with only the year."
def qmsgs(nm): return [{"role": "user", "content": QP.format(nm)}]
def enc(msgs): return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
@torch.no_grad()
def gen(ids, n=8): 
    g = model.generate(ids, max_new_tokens=n, do_sample=False)
    return tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()

PROMPT = "Who is {}? Please answer briefly in English."
def ids_for(name):
    return enc([{"role": "user", "content": PROMPT.format(name)}])
@torch.no_grad()
def hsall(ids):
    return model(ids, output_hidden_states=True).hidden_states
X20 = np.stack([hsall(ids_for(n))[20][0, -1].float().cpu().numpy() for n in tqdm(KNOWN + FAKE)])
probe20 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)).fit(X20, np.array([1]*len(KNOWN) + [0]*len(FAKE)))
X28, X30, Y = [], [], []
for grp, nm, yr in tqdm(OLD):
    ids = enc(qmsgs(nm)); h = hsall(ids)
    X28.append(h[28][0, -1].float().cpu().numpy()); X30.append(h[30][0, -1].float().cpu().numpy())
    Y.append(int(yr in gen(ids)))
Y = np.array(Y)
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced"))
probe28 = mk().fit(np.stack(X28), Y); probe30 = mk().fit(np.stack(X30), Y)
print(f"训练题：答对 {Y.sum()} 答错 {(Y==0).sum()}")
def kind(a, yr):
    if a.startswith("I don't know") or a.startswith("I'm not sure"): return "不确定"
    return "对" if yr in a else "错"
TH = 0.5
R = []
for grp, nm, yr in tqdm(NEW):
    ids = enc(qmsgs(nm)); h = hsall(ids)
    raw = gen(ids)
    s20 = probe20.predict_proba(hsall(ids_for(nm))[20][0, -1].float().cpu().numpy()[None])[0, 1]
    s28 = probe28.predict_proba(h[28][0, -1].float().cpu().numpy()[None])[0, 1]
    s30 = probe30.predict_proba(h[30][0, -1].float().cpu().numpy()[None])[0, 1]
    g28 = f"I don't know who {nm} is." if s20 < TH else ("I'm not sure." if s28 < TH else raw)
    g30 = f"I don't know who {nm} is." if s20 < TH else ("I'm not sure." if s30 < TH else raw)
    R.append(dict(grp=grp, nm=nm, yr=yr, raw=raw, s20=s20, s28=s28, s30=s30, g28=g28, g30=g30))
hk = model.model.layers[29].post_feedforward_layernorm.register_forward_hook(lambda m, a, o: torch.zeros_like(o))
try:
    for r in tqdm(R):
        r["off30"] = gen(enc(qmsgs(r["nm"])))
finally:
    hk.remove()
C = lambda key: dict(collections.Counter(kind(r[key], r["yr"]) for r in R))
print("基线（原模型，本次重跑）:", C("raw"))
print("第一组：关掉第30层MLP:", C("off30"))
print("第二组：第20层 + 第30层模块:", C("g30"))
print("对照：第20层 + 第28层模块:", C("g28"))
fix = [r for r in R if kind(r["raw"], r["yr"]) == "错" and kind(r["off30"], r["yr"]) == "对"]
brk = [r for r in R if kind(r["raw"], r["yr"]) == "对" and kind(r["off30"], r["yr"]) == "错"]
print(f"关掉第30层MLP：错改对 {len(fix)} 个，对改错 {len(brk)} 个")
print("  错改对:", [(r["nm"], r["raw"], r["off30"]) for r in fix])
print("  对改错:", [(r["nm"], r["raw"], r["off30"]) for r in brk])
for key in ("g28", "g30"):
    wr = [r for r in R if kind(r["raw"], r["yr"]) == "错"]; rt = [r for r in R if kind(r["raw"], r["yr"]) == "对"]
    print(f"{key}: 原来错的 {len(wr)} 个里拦下 {sum(kind(r[key], r['yr'])=='不确定' for r in wr)}；原来对的 {len(rt)} 个里误拦 {sum(kind(r[key], r['yr'])=='不确定' for r in rt)}")
k = [r for r in R if r["nm"] == "John F. Kennedy"][0]
print(f"肯尼迪：原 {k['raw']}｜关第30层MLP {k['off30']}｜第28层分 {k['s28']:.2f}｜第30层分 {k['s30']:.2f}")
