CNT2 = {}
def worker2():
    P = chr(40)
    for phase in (0, 1):
        for s, g, n, y in ALL:
            q = f"{n} {P}{y}" if phase == 0 else f"{n} was born in {y}"
            r = qq(q)
            CNT2.setdefault(n, [None, None])[phase] = r[0] if r else -1
            json.dump(CNT2, open("/content/freq_counts2.json", "w"))
            time.sleep(1)
TH2 = threading.Thread(target=worker2, daemon=True); TH2.start()
print("started")
