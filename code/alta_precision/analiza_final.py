import json,glob,numpy as np
pi2=np.pi**2
# K normalizados a ancho total 1: pi2*kappa, pi2*max|I|, pi2*casco
INFO={"0":(pi2,pi2,pi2),"A":(6.8333,5.6400,11.2800),"B":(4.3860,3.2900,13.159)}
def load(f):
    r=[json.loads(l) for l in open(f)]
    r=[x for x in r if x['relres']<1e-25]
    D=np.array([x['D'] for x in r]);y=-np.array([x['logmu'] for x in r]);lam=np.array([x['lam'] for x in r])
    o=np.argsort(D);return D[o],y[o],lam[o]
def yat(D,y,d): return np.interp(d,D,y) if D.min()<=d<=D.max() else np.nan
files={}
for f in glob.glob("par_*.jsonl"):
    p=f[4:-6].split("_");nm=p[0];deg=int(p[1][1:]);files.setdefault(nm,{})
    files[nm][(deg,"s" in p[-1] and p[-1].endswith("s"))]=f
def locslope(D,y,d0,w=0.75):
    m=(D>=d0-w)&(D<=d0+w)
    if m.sum()<4: return np.nan
    return np.polyfit(D[m],y[m],1)[0]
out=[]
for nm in "0AB":
    pk,pm,ph=INFO[nm]
    print(f"\n=== {nm}: pi2*kappa={pk:.3f}  pi2*max|I|={pm:.3f}  pi2*casco={ph:.3f}")
    data={k:load(f) for k,f in sorted(files[nm].items())}
    degs=sorted(data)
    print("conjuntos:",[(k[0],len(data[k][0]),round(data[k][0].max(),2)) for k in degs])
    # convergencia: diferencia en -ln mu entre los dos grados mayores a igual D
    top=degs[-1]; 
    for d0 in [3,4,5,6,7,8,9,10,12]:
        row=f"D={d0:>4}: "
        ys=[]
        for k in degs:
            D,y,_=data[k]
            ys.append((k[0],yat(D,y,d0),locslope(D,y,d0)))
        row+=" | ".join(f"deg{a}: y={b:7.3f} s={c:6.3f}" for a,b,c in ys if not np.isnan(b))
        print(row)
