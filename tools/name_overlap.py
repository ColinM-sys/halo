import json, re, collections, sys
def L(p): return [json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
ev=L("data/eval_public.jsonl")
names={}
for x in ev:
    q=x["messages"][0]["content"]
    if x["set"]=="humaneval":
        m=re.findall(r"def ([A-Za-z_][A-Za-z_0-9]*)\(", q)
        if m: names[m[-1]]=(x["set"],x["task_id"])
    else:
        m=re.search(r"assert\s+\(?\s*([A-Za-z_][A-Za-z_0-9]*)\(", q)
        if m: names[m.group(1)]=(x["set"],x["task_id"])
print("test function names:",len(names), "humaneval",sum(v[0]=="humaneval" for v in names.values()))
def txt(c): return c if isinstance(c,str) else " ".join(p.get("text","") for p in c if isinstance(p,dict))
rows=L("data/mix4.jsonl")
hits=collections.defaultdict(list)
for i,r in enumerate(rows):
    u=" ".join(txt(m["content"]) for m in r["messages"] if m["role"]=="user")
    if "def " not in u and "assert" not in u: continue
    found=set(re.findall(r"def ([A-Za-z_][A-Za-z_0-9]*)\(", u))|set(re.findall(r"assert\s+\(?\s*([A-Za-z_][A-Za-z_0-9]*)\(", u))
    for n in found:
        if n in names: hits[n].append(i)
print("test function names that also occur as a function name in a mix4 user turn:",len(hits), "rows involved:",len({i for v in hits.values() for i in v}))
bys=collections.Counter(names[n][0] for n in hits)
print("by set:",dict(bys))
# how close is the task text? token-set overlap between the training user turn and the test prompt
def toks(s): return set(re.findall(r"[a-z_]{3,}", s.lower()))
evq={ (x["set"],x["task_id"]): x["messages"][0]["content"] for x in ev}
close=[]
for n,idx in hits.items():
    tq=toks(evq[names[n]])
    for i in idx:
        u=" ".join(txt(m["content"]) for m in rows[i]["messages"] if m["role"]=="user")
        j=len(tq&toks(u))/max(1,len(tq|toks(u)))
        close.append((round(j,2),n,names[n][1],i))
close.sort(reverse=True)
print("most similar pairs (Jaccard of words, name, test id, row):")
for c in close[:14]: print("  ",c)
print("pairs with word overlap >= 0.6:",sum(c[0]>=0.6 for c in close)," >= 0.8:",sum(c[0]>=0.8 for c in close))
for j,n,tid,i in close[:3]:
    u=" ".join(txt(m["content"]) for m in rows[i]["messages"] if m["role"]=="user")
    print("---- TRAIN row",i,":",repr(u[:420])); print("     TEST",tid,":",repr(evq[names[n]][:420]))
print("=========== part 2")
he=[(c,n,t,i) for c,n,t,i in close if names[n][0]=="humaneval"]
print("humaneval name hits:",he)
for j,n,tid,i in he[:5]:
    u=" ".join(txt(m["content"]) for m in rows[i]["messages"] if m["role"]=="user")
    print("   TRAIN",i,repr(u[:260])); print("   TEST ",tid,repr(evq[names[n]][:260]))
involved={names[n] for n in hits}
strong={names[n] for c,n,t,i in close if c>=0.6}
def L2(p): return {(r["set"],r["task_id"]): r["result"]=="pass" for r in L(p)}
for tag in ("base","mix1","mix3","mix4"):
    g=L2("eval/%s/public_graded.jsonl"%tag)
    mb=[k for k in g if k[0]=="mbpp"]; hu=[k for k in g if k[0]=="humaneval"]
    print("%-5s MBPP all %d/%d | without the %d name-sharing problems %d/%d | on those %d: %d || HumanEval without %d name-sharing: %d/%d"%(
        tag,sum(g[k] for k in mb),len(mb), sum(k in involved for k in mb), sum(g[k] for k in mb if k not in involved), sum(k not in involved for k in mb),
        sum(k in involved for k in mb), sum(g[k] for k in mb if k in involved),
        sum(k in involved for k in hu), sum(g[k] for k in hu if k not in involved), sum(k not in involved for k in hu)))
# which training-file families hold these rows, and are they in pass8c or added later
p8=L("data/pass8c.jsonl"); k8={json.dumps(r["messages"],sort_keys=True,ensure_ascii=False) for r in p8}
inv_rows={i for v in hits.values() for i in v}
print("rows involved:",len(inv_rows),"of which in pass8c:",sum(json.dumps(rows[i]["messages"],sort_keys=True,ensure_ascii=False) in k8 for i in inv_rows))
print("strong pairs (>=0.6) test problems:",len(strong), sorted(t for s,t in strong)[:40])
