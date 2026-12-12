S = "\n".join(f"{x}|{CNT3.get(x.split('|')[1], '')}" for x in ROWS3)
display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
print(len(CNT3))
