for a in ALL: CNT.setdefault(a[2], (-2, -2))
time.sleep(5)
def qq(q, **k):
    for t in range(6):
        try:
            r = requests.post('https://api.infini-gram.io/', json=dict(index='v4_olmo-mix-1124_llama', query_type='count', query=q, **k), timeout=120).json()
            if 'count' in r: return (r['count'], r.get('approx'))
        except Exception: pass
        time.sleep(5 * (t + 1))
    return None
T = []
for q, k in [('Yukio Mishima AND 1925', dict(max_clause_freq=500000, max_diff_tokens=30)),
             ('Yukio Mishima (1925', {}), ('Yukio Mishima AND 1925', {}),
             ('Shinzo Abe AND 1954', dict(max_clause_freq=500000, max_diff_tokens=30)),
             ('Shinzo Abe AND 1941', dict(max_clause_freq=500000, max_diff_tokens=30)),
             ('Natsume Soseki AND 1867', dict(max_clause_freq=500000, max_diff_tokens=30)),
             ('John F. Kennedy AND 1917', dict(max_clause_freq=500000, max_diff_tokens=30))]:
    T.append(f"{q} {k} => {qq(q, **k)}"); time.sleep(2)
S = "\n".join(T); print(S); display(Javascript('window.top.postMessage({__rows:' + json.dumps(S) + '},"*")'))
