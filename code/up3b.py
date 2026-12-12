hk = [LAYS[L].self_attn.o_proj.register_forward_pre_hook(mk(L)) for L in range(NL)]
CR2 = []
try:
    for cname, hs in [("只关第20层头5", [(19, 5)])]:
        set_heads(hs); ok = 0
        for nm, gold in CORRECT:
            a = gen(ids_q(nm)); good = gold in a; ok += good
            CR2.append([cname, nm, gold, a, "对" if good else "错"])
        print(cname, "63道对题仍答对：", ok)
finally:
    ZH.clear()
    for h in hk: h.remove()
CR += CR2
torch.save({"rows": ROWS, "raw": RAW, "correct63": CR, "target": TARGET, "cond": COND}, "/content/raw_up3/exp3_raw.pt")
with open("/content/raw_up3/exp3_correct63.csv", "w", newline="") as f:
    csv.writer(f).writerows([["条件", "人名", "正确年份", "模型答案", "对错"]] + CR)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(json.dumps(CR2, ensure_ascii=False)) + '},"*")'))
