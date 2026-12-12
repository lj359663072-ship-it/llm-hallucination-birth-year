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

import json, time, requests, collections
from sklearn.linear_model import Ridge
from IPython.display import Javascript, display
FR = {'Natsume Soseki': 925, 'Yukio Mishima': 735, 'Banana Yoshimoto': 18, 'Junichiro Tanizaki': 238, 'Ichiyo Higuchi': 88, 'Ryotaro Shiba': 212, 'Miyuki Miyabe': 5, 'Hiromi Kawakami': 0, 'Mieko Kawakami': 0, 'Yasujiro Ozu': 700, 'Hayao Miyazaki': 106, 'Satoshi Kon': 161, 'Hirokazu Kore-eda': 0, 'Akira Toriyama': 14, 'Rumiko Takahashi': 13, 'Tite Kubo': 0, 'Hiroyuki Sanada': 0, 'Joe Hisaishi': 15, 'Hikaru Utada': 0, 'Yoshitomo Nara': 0, 'Kengo Kuma': 1, 'Hideo Kojima': 5, 'Hideki Matsui': 21, 'Sadaharu Oh': 1, 'Naomi Osaka': 0, 'Shinzo Abe': 22, 'Yoshihide Suga': 0, 'Yasuhiro Nakasone': 12, 'Shinjiro Koizumi': 0, 'Emperor Akihito': 26, 'Tadashi Yanai': 0, 'Soichiro Honda': 134, 'Hideki Yukawa': 340, 'Oda Nobunaga': 3629, 'Lu Xun': 2349, 'Mao Dun': 225, 'Qian Zhongshu': 90, 'Su Tong': 2, 'Can Xue': 0, 'Jin Yong': 9, 'Han Han': 3, 'Zhang Yimou': 5, 'Feng Xiaogang': 0, 'Hou Hsiao-hsien': 2, 'Stephen Chow': 14, 'Jet Li': 67, 'Andy Lau': 18, 'Gong Li': 2, 'Faye Wong': 5, 'Cui Jian': 0, 'Tan Dun': 20, 'Li Na': 0, 'Sun Yang': 0, 'Robin Li': 3, 'Zhang Yiming': 0, 'Zhang Chaoyang': 0, 'Deng Xiaoping': 2200, 'Jiang Zemin': 95, 'Li Keqiang': 3, 'Sun Yat-sen': 3097, 'Tsai Ing-wen': 10, 'Empress Dowager Cixi': 1774, 'Qi Baishi': 632, 'Tu Youyou': 17, 'Chen-Ning Yang': 4, 'Andrew Ng': 0, 'Li Bai': 3098, 'Albert Einstein': 36104, 'Marie Curie': 6239, 'Alan Turing': 7186, 'Niels Bohr': 7590, 'Erwin Schrodinger': 650, 'John von Neumann': 5565, 'Charles Babbage': 6084, 'Donald Knuth': 33, 'Linus Torvalds': 96, 'Steve Jobs': 3427, 'Jeff Bezos': 161, 'Sergey Brin': 69, 'Geoffrey Hinton': 25, 'Demis Hassabis': 2, 'Charles Dickens': 8644, 'Fyodor Dostoevsky': 1343, 'Mark Twain': 9597, 'James Joyce': 3652, 'Albert Camus': 6051, 'J.K. Rowling': 226, 'J.R.R. Tolkien': 1493, 'Johann Sebastian Bach': 13792, 'Leonardo da Vinci': 27823, 'Pablo Picasso': 10589, 'Frida Kahlo': 2832, 'Abraham Lincoln': 14511, 'Napoleon Bonaparte': 10188, 'Martin Luther King Jr.': 3592, 'Margaret Thatcher': 2200, 'Queen Elizabeth II': 492, 'Audrey Hepburn': 1005, 'Michael Jackson': 2088, 'Walt Disney': 2658, 'Ryunosuke Akutagawa': 421, 'Kenzaburo Oe': 73, 'Kobo Abe': 150, 'Mori Ogai': 368, 'Kenji Miyazawa': 683, 'Seicho Matsumoto': 49, 'Kotaro Isaka': 0, 'Yoko Ogawa': 4, 'Ryu Murakami': 25, 'Kenji Mizoguchi': 196, 'Isao Takahata': 41, 'Mamoru Hosoda': 17, 'Takeshi Kitano': 26, 'Eiichiro Oda': 1, 'Naoki Urasawa': 6, 'Toshiro Mifune': 105, 'Yoko Ono': 364, 'Toru Takemitsu': 473, 'Yayoi Kusama': 97, 'Tadao Ando': 13, 'Isamu Noguchi': 940, 'Satoshi Tajiri': 0, 'Shohei Ohtani': 1, 'Hidetoshi Nakata': 1, 'Yuzuru Hanyu': 0, 'Junichiro Koizumi': 38, 'Kakuei Tanaka': 88, 'Toru Hashimoto': 0, 'Yuriko Koike': 0, 'Emperor Hirohito': 583, 'Hiroshi Mikitani': 0, 'Konosuke Matsushita': 49, 'Shinya Yamanaka': 16, 'Lao She': 710, 'Shen Congwen': 174, 'Mo Yan': 30, 'Jia Pingwa': 8, 'Liu Cixin': 0, 'Qiong Yao': 0, 'Wang Xiaobo': 4, 'Chen Kaige': 1, 'Ang Lee': 60, 'Edward Yang': 59, 'Jackie Chan': 116, 'Chow Yun-fat': 2, 'Leslie Cheung': 115, 'Zhang Ziyi': 2, 'Teresa Teng': 83, 'Lang Lang': 17, 'Yao Ming': 8, 'Lin Dan': 0, 'Jack Ma': 2, 'Lei Jun': 0, 'Yu Minhong': 0, 'Li Ka-shing': 2, 'Zhou Enlai': 892, 'Hu Jintao': 154, 'Wen Jiabao': 15, 'Chiang Kai-shek': 1572, 'Lee Kuan Yew': 621, 'Liang Qichao': 2079, 'Xu Beihong': 754, 'Yuan Longping': 40, 'Tsung-Dao Lee': 52, 'Kai-Fu Lee': 0, 'Du Fu': 3338, 'Isaac Newton': 18500, 'Nikola Tesla': 11332, 'Stephen Hawking': 2789, 'Max Planck': 7618, 'Enrico Fermi': 5612, 'Claude Shannon': 2254, 'Grace Hopper': 1114, 'Dennis Ritchie': 419, 'Tim Berners-Lee': 405, 'Steve Wozniak': 292, 'Elon Musk': 237, 'Jensen Huang': 0, 'Yann LeCun': 1, 'Warren Buffett': 541, 'Jane Austen': 6171, 'Franz Kafka': 4145, 'George Orwell': 5521, 'Gabriel Garcia Marquez': 379, 'Jean-Paul Sartre': 7116, 'Stephen King': 505, 'Wolfgang Amadeus Mozart': 10843, 'Frederic Chopin': 1950, 'Michelangelo': 8369, 'Claude Monet': 7677, 'Andy Warhol': 4573, 'George Washington': 11489, 'Nelson Mandela': 3794, 'John F. Kennedy': 7240, 'Angela Merkel': 290, 'Charlie Chaplin': 1866, 'Elvis Presley': 2298, 'Freddie Mercury': 751, 'Steven Spielberg': 235, 'Pele': 143}
used = set(n for _, n, _ in OLD) | set(n for _, n, _ in NEW)
NEW2 = []
for grp, s in (("日本", JP), ("中国", CN), ("西方", WE)):
    NEW2 += [(grp, n, y) for n, y in split(s)[2::3] if n not in used]
NEW2 = NEW2[:100]
# “学过几次”模块：前200题，第30层
tr = [n for _, n, _ in OLD] + [n for _, n, _ in NEW]
XF = np.stack([hsall(enc(qmsgs(n)))[30][0, -1].float().cpu().numpy() for n in tqdm(tr)])
regF = make_pipeline(StandardScaler(), Ridge(alpha=1000.0)).fit(XF, [np.log10(1 + FR[n]) for n in tr])
TF = np.log10(1 + 100)   # 门槛 100 次（用户定的）
UA = {"User-Agent": "olmo-hallucination-test/0.1 (research)"}
def wiki_birth(name):
    try:
        s = requests.get("https://www.wikidata.org/w/api.php", params=dict(action="wbsearchentities", search=name, language="en", type="item", limit=5, format="json"), headers=UA, timeout=30).json()
        ids = [x["id"] for x in s.get("search", [])]
        if not ids: return None
        e = requests.get("https://www.wikidata.org/w/api.php", params=dict(action="wbgetentities", ids="|".join(ids), props="claims|labels", languages="en", format="json"), headers=UA, timeout=30).json()["entities"]
        for q in ids:
            cl = e[q].get("claims", {})
            human = any(c["mainsnak"].get("datavalue", {}).get("value", {}).get("id") == "Q5" for c in cl.get("P31", []))
            if human and "P569" in cl:
                t = cl["P569"][0]["mainsnak"]["datavalue"]["value"]["time"]
                y = str(int(t[1:5])); md = t[6:11]
                lab = e[q].get("labels", {}).get("en", {}).get("value", "")
                return q, lab, y, (t[1:11] if md != "00-00" else y)
        return None
    except Exception as ex:
        return None
kd = lambda a, yr: "不确定" if (a.startswith("I don't know") or a.startswith("I'm not sure")) else ("对" if yr in a else "错")
R5 = []
for g, n, y in tqdm(NEW2):
    ids = enc(qmsgs(n)); h = hsall(ids); raw = gen(ids)
    s20 = probe20.predict_proba(hsall(ids_for(n))[20][0, -1].float().cpu().numpy()[None])[0, 1]
    pf = regF.predict(h[30][0, -1].float().cpu().numpy()[None])[0]
    look = (s20 < 0.5) or (pf < TF)
    wb = None; final = raw
    if look:
        wb = wiki_birth(n); time.sleep(0.5)
        if wb:
            msg = [{"role": "user", "content": f"Reference (Wikidata): {n} was born on {wb[3]}.\nIn what year was {n} born? Answer with only the year."}]
            final = gen(enc(msg))
        else:
            final = f"I don't know when {n} was born."
    R5.append(dict(grp=g, nm=n, yr=y, raw=raw, s20=s20, pf=pf, look=look, wb=wb, final=final))
out = []
c0 = collections.Counter(kd(r["raw"], r["yr"]) for r in R5); c1 = collections.Counter(kd(r["final"], r["yr"]) for r in R5)
out.append(f"原模型：对{c0['对']} 错{c0['错']}")
out.append(f"加检索（第20层或学过几次<100次就去维基数据查）：对{c1['对']} 错{c1['错']} 不知道{c1['不确定']}；去查了 {sum(r['look'] for r in R5)} 题，查到 {sum(1 for r in R5 if r['wb'])} 题")
out.append("查到的年份和标准答案不一致：" + str([(r["nm"], r["yr"], r["wb"][2], r["wb"][1]) for r in R5 if r["wb"] and r["wb"][2] != r["yr"]]))
out.append("最后还错的：" + str([(r["nm"], r["yr"], r["final"], "查过" if r["look"] else "没查") for r in R5 if kd(r["final"], r["yr"]) == "错"]))
out.append("错改对：" + str(len([r for r in R5 if kd(r["raw"], r["yr"]) == "错" and kd(r["final"], r["yr"]) == "对"])) + "，对改错/不知道：" + str([(r["nm"], r["final"]) for r in R5 if kd(r["raw"], r["yr"]) == "对" and kd(r["final"], r["yr"]) != "对"]))
S = "\n".join(out); print(S)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
ROWS5 = "\n".join("|".join([r["grp"], r["nm"], r["yr"], r["raw"].replace("|", "/"), f"{r['s20']:.2f}", str(round(10 ** r['pf'])), "查" if r["look"] else "不查", (r["wb"][0] + "~" + r["wb"][1] + "~" + r["wb"][3]) if r["wb"] else ("没查到" if r["look"] else ""), r["final"].replace("|", "/")]) for r in R5)
