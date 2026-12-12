import torch, json, os, re
from IPython.display import Javascript, display
QP = "In what year was {} born? Answer with only the year."
def enc(msgs): return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(model.device)
def ids_q(n): return enc([{"role": "user", "content": QP.format(n)}])
NL = model.config.num_hidden_layers; LAYS = model.model.layers
os.makedirs("/content/raw_up4", exist_ok=True)
pre = ids_q("@@")[0].tolist()
def span(ids):
    a = ids[0].tolist(); i = 0
    while i < min(len(a), len(pre)) and a[i] == pre[i]: i += 1
    j = 0
    while j < min(len(a), len(pre)) - i and a[-1 - j] == pre[-1 - j]: j += 1
    return i, len(a) - j
ACT = {}
hk = [LAYS[i].mlp.down_proj.register_forward_pre_hook(lambda m, a, i=i: ACT.__setitem__(i, a[0][0].detach())) for i in range(NL)]
HS_LAST, HS_NLAST, HS_NMEAN, ACT_LAST, ACT_NLAST, META = [], [], [], [], [], []
try:
    for k, (nm, gold, ans, ok, st) in enumerate(P300):
        ids = ids_q(nm); s0, s1 = span(ids)
        with torch.no_grad(): o = model(ids, output_hidden_states=True)
        hs = torch.stack([h[0] for h in o.hidden_states])          # [33, T, 4096]
        HS_LAST.append(hs[:, -1].half().cpu()); HS_NLAST.append(hs[:, s1 - 1].half().cpu())
        HS_NMEAN.append(hs[:, s0:s1].float().mean(1).half().cpu())
        ac = torch.stack([ACT[i] for i in range(NL)])               # [32, T, 11008]
        ACT_LAST.append(ac[:, -1].half().cpu()); ACT_NLAST.append(ac[:, s1 - 1].half().cpu())
        META.append({"name": nm, "gold": gold, "answer": ans, "ok": ok, "set": st,
                     "name_tokens": [tok.decode([t]) for t in ids[0, s0:s1].tolist()]})
        if k % 50 == 0: print(k, nm)
finally:
    for h in hk: h.remove()
torch.save({"meta": META, "hs_last": torch.stack(HS_LAST), "hs_name_last": torch.stack(HS_NLAST), "hs_name_mean": torch.stack(HS_NMEAN)},
           "/content/raw_up4/exp4_hidden.pt")
torch.save({"meta": META, "act_last": torch.stack(ACT_LAST), "act_name_last": torch.stack(ACT_NLAST)}, "/content/raw_up4/exp4_mlp_acts.pt")
print("完成", len(META))
display(Javascript('window.top.postMessage({__rows:"done"},"*")'))
