import json as _j
@torch.no_grad()
def lens(nm, right, wrong):
    ids = enc(qmsgs(nm))
    out = model(ids, output_hidden_states=True)
    tr = tok(right, add_special_tokens=False)["input_ids"][0]
    tw = tok(wrong, add_special_tokens=False)["input_ids"][0] if wrong else None
    rows = []
    for L in range(1, len(out.hidden_states)):
        h = out.hidden_states[L][0, -1]
        if L < len(out.hidden_states) - 1: h = model.model.norm(h)
        p = torch.softmax(model.lm_head(h.to(model.lm_head.weight.dtype)).float(), -1)
        top = tok.decode([int(p.argmax())])
        rows.append([L, top, round(p[tr].item(), 4), round(p[tw].item(), 4) if tw is not None else None])
    print("@@", nm, "正确:", right, tok.decode([tr]), "错误:", wrong, tok.decode([tw]) if tw is not None else "", "最终回答:", gen(ids))
    print("\n".join(" ".join(f"{L}:{t.strip()[:6]}:{a:.2f}:{(b if b is not None else 0):.2f}" for L, t, a, b in rows[i:i+8]) for i in range(0, 32, 8)))
lens("John F. Kennedy", "1917", "1901")
lens("Stephen King", "1947", None)
