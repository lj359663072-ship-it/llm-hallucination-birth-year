rows = []
for i, r in enumerate(R):
    a = res[29]["abst"][i]; b = res[29]["swap"][i]
    rows.append(["今天测试", r["grp"], r["nm"], r["yr"], r["raw"], kind(r["raw"], r["yr"]), f'{r["s20"]:.2f}', f'{r["s28"]:.2f}', f'{r["s30"]:.2f}',
                 kind(r["g28"], r["yr"]), kind(r["g30"], r["yr"]), r["off30"], kind(r["off30"], r["yr"]),
                 r["mid29"].strip(), r["fin"].strip(), kind(a, r["yr"]), b, kind(b, r["yr"])])
for grp, nm, yr in tqdm(OLD):
    ids, ft, mid = compare(nm, [29])
    raw = gen(ids)
    a = raw if mid[29] == ft else "I'm not sure."
    b = raw if mid[29] == ft else force(ids, mid[29])
    rows.append(["昨天训练", grp, nm, yr, raw, kind(raw, yr), "", "", "", "", "", "", "", tok.decode([mid[29]]).strip(), tok.decode([ft]).strip(), kind(a, yr), b, kind(b, yr)])
print("ROWS", len(rows))
for x in rows: print("@" + "|".join(str(v).replace("|", "/") for v in x))
