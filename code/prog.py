d0 = sum(1 for v in CNT2.values() if v[0] is not None); d1 = sum(1 for v in CNT2.values() if v[1] is not None)
S = f"phase0 {d0}/200 phase1 {d1}/200 alive {TH2.is_alive()}"; print(S); display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
