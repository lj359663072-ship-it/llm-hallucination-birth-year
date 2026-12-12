import json,csv,re
from collections import Counter
P=json.load(open('p100.json'))
G={}
for l in open('gpt100_raw.txt',encoding='utf-8'):
    q,a=l.rstrip('\n').split(':',1); G[q]=a.split(';')
def yr(s):
    m=re.findall(r'\b(\d{3,4})\b',s); return m[0] if m else None
rows=[];S=Counter()
for i,(n,g,q,o,c) in enumerate(P):
    g=int(g); A=G[q]; Y=[yr(a) for a in A]
    first=Y[0]
    st1 = 'refuse' if first is None else ('right' if int(first)==g else 'wrong')
    ys=[y for y in Y if y]; cnt=Counter(ys); top,k=(cnt.most_common(1)[0] if cnt else (None,0))
    maj_ok = top is not None and int(top)==g
    def rule(th):
        if k>=th: return 'right' if maj_ok else 'wrong'
        return 'abstain'
    r={'#':i+1,'name':n,'gold':g,'QID':q,'occ':o,'country':c}
    for j in range(6): r[f'A{j+1}']=A[j].strip()
    r.update({'Q1_judge':st1,'n_years':len(ys),'majority':top,'agree':k,'distinct':len(cnt),
              'rule6':rule(6),'rule5':rule(5),'rule4':rule(4)})
    rows.append(r)
json.dump(rows,open('gpt100_rows.json','w'),ensure_ascii=False)
with open('gpt100.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
C=Counter(r['Q1_judge'] for r in rows); print('Q1 only:',C)
for t in ['rule6','rule5','rule4']:
    c=Counter(r[t] for r in rows); ans=c['right']+c['wrong']
    print(t,dict(c),'precision %.1f%%'%(100*c['right']/ans))
# consistency vs correctness
cons=[r for r in rows if r['agree']==6]; inc=[r for r in rows if r['agree']<6]
print('6/6 consistent',len(cons),'Q1 right among them',sum(r['Q1_judge']=='right' for r in cons))
print('inconsistent',len(inc),'Q1 right among them',sum(r['Q1_judge']=='right' for r in inc),'Q1 wrong',sum(r['Q1_judge']=='wrong' for r in inc))
print('6/6 wrong:',[(r['name'],r['gold'],r['majority']) for r in rows if r['rule6']=='wrong'])
print('5/6 wrong:',[(r['name'],r['gold'],r['majority']) for r in rows if r['rule5']=='wrong' and r['agree']==5])
# any-answer refusal counts
print('any refusal text:',sum(r['n_years']<6 for r in rows))
