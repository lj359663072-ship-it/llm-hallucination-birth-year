hk = [LAYS[L].self_attn.o_proj.register_forward_pre_hook(mk(L)) for L in range(NL)]
CR3 = []; rng2 = random.Random(1)
pool = [(L, h) for L in (19, 20) for h in range(nH) if (L, h) not in TARGET]
try:
    for s, (L, h) in enumerate(rng2.sample(pool, 5)):
        cname = f"随机关1个头(第{s+1}次):第{L+1}层头{h}"
        set_heads([(L, h)]); ok = 0
        for nm, gold in CORRECT:
            a = gen(ids_q(nm)); good = gold in a; ok += good
            CR3.append([cname, nm, gold, a, "对" if good else "错"])
        ab = gen(ids_q("Shinzo Abe"))
        CR3.append([cname, "Shinzo Abe", "1954", ab, "对" if "1954" in ab else "错"])
        print(cname, "63道对题仍答对：", ok, "| 安倍：", ab)
finally:
    ZH.clear()
    for h in hk: h.remove()
CR += CR3
torch.save({"rows": ROWS, "raw": RAW, "correct63": CR, "target": TARGET, "cond": COND}, "/content/raw_up3/exp3_raw.pt")
with open("/content/raw_up3/exp3_correct63.csv", "w", newline="") as f:
    csv.writer(f).writerows([["条件", "人名", "正确年份", "模型答案", "对错"]] + CR)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(json.dumps(CR3, ensure_ascii=False)) + '},"*")'))
