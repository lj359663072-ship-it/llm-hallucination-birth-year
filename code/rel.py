# “相关度”：资料里“名字 (年份”里，正确年份占了多少（分母 = “名字 (” 后面跟同一个首位数字的次数）
ALL3 = [(g, n, y) for _, g, n, y in ALL] + list(NEW2)
CNTD = {}
def worker4():
    P = chr(40)
    for g, n, y in ALL3:
        r = qq(f"{n} {P}{y[0]}"); CNTD[n] = r[0] if r else -1; time.sleep(1)
TH4 = threading.Thread(target=worker4, daemon=True); TH4.start()
# 第三批也要第30层隐藏状态
for g, n, y in tqdm(NEW2):
    if n not in H:
        hs = hsall(enc(qmsgs(n))); H[n] = {L: hs[L][0, -1].float().cpu().numpy() for L in LAYERS}
for r in R3: CORR[r["nm"]] = int(r["yr"] in r["raw"])
print("started", len(H))
