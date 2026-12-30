import numpy as np, scipy, scipy.linalg as la, json, sys, subprocess
rng=np.random.default_rng(285)
cases=[]
def add(label,a,b,singular=False):
    cases.append((label,a,b,singular))
for n in (2,3,16,32,33,64,128):
    d=np.diff(np.eye(n),axis=0)
    k=d.T@d
    assert np.linalg.matrix_rank(k)==n-1 and np.all(k@np.ones(n)==0)
    for kind,b in [('zero',np.zeros(n)),('uniform',np.ones(n)),('balanced',d[0])]:
        add('free_'+kind,k,b,True)
    for s in (1e-120,1.,1e120):
        a=(k+np.diag([1.]+[0.]*(n-1)))*s
        b=rng.normal(size=n)*s
        add('grounded',a,b)
        add('exchange',a[::-1],b[::-1])
        add('dominant',a+np.eye(n)*3*s,b)
# Exact strain rows for unit triangle, E=2, nu=0, engineering shear.
B=np.array([[-1,0,1,0,0,0],[0,-1,0,0,0,1],[-1,-1,0,1,1,0]],float)
for fixed in ([0,1],[0,1,3]):
    K=B.T@np.diag([1,1,0.5])@B
    K[fixed,:]=0; K[:,fixed]=0; K[fixed,fixed]=1
    assert np.linalg.matrix_rank(K)==3+len(fixed)
    for load in (0.,1.):
        add('elastic_'+str(len(fixed)),K,np.eye(6)[4]*load,len(fixed)==2)
for n in (8,48):
    for _ in range(10):
        a=rng.normal(size=(n,n))
        a[-1]=a[0]
        add('duplicate',a,rng.normal(size=n),True)
payload=''.join(str(len(b))+' '+' '.join(map(str,np.r_[a.ravel(),b].tolist()))+'\n' for _,a,b,_ in cases)
results=subprocess.run([sys.argv[1]],input=payload,text=True,capture_output=True,check=True).stdout.splitlines()
assert len(results)==len(cases)
rows=[]
for (kind,a,b,sing),line in zip(cases,results):
    row=dict(case=kind,n=len(b),expected='singular' if sing else 'ok',actual=line.split()[0])
    if not sing and line.startswith('ok '):
        x=np.array(json.loads(line[3:])); y=la.solve(a,b,assume_a='gen')
        assert np.all(np.isfinite(x))
        den=np.abs(a)@np.abs(x)+np.abs(b)
        diff=np.abs(a@x-b)
        row['eta']=float(np.max(np.divide(diff,den,out=np.zeros_like(den),where=den!=0)))
        row['forward']=float(la.norm(x-y,np.inf)/max(1.,la.norm(y,np.inf)))
        assert row['eta']<1e-12 and row['forward']<1e-10
    rows.append(row)
print(json.dumps(dict(numpy=np.__version__,scipy=scipy.__version__,cases=rows),indent=2))
assert all(r['actual']==r['expected'] for r in rows)
print("Direct LU oracle",len(rows),"cases,",sum(r["actual"]=="singular" for r in rows),"typed refusals, max backward error",max(r.get('eta',0) for r in rows),"max normalized difference",max(r.get('forward',0) for r in rows))
