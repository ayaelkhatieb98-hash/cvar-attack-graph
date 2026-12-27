import numpy as np, experiments as E, scalable as SC
rows=[]
for sd in range(3):
    g,bud=E.mkgraph(400,1000+sd); P=SC.gen(g,30,sd); test=SC.gen(g,1000,777+sd)
    for rmin in (0.0,0.5):
        x,d,s,gp=E.solve(g,P,1.0,bud,tl=150,rmin=rmin)
        m=E.metr(g,x,d,test,1.0,rmin)
        print(f"g{sd} rmin={rmin} secs={s:.0f} gap={gp:.3f} arcs={int(x.sum())} dets={d} spend={m['spend']:.0f} total={m['total']:.0f} CVaR={m['CVaR']:.0f} worst={m['worst']:.0f}",flush=True)
