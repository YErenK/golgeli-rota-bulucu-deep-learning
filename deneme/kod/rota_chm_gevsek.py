import sys,json,math,os,numpy as np,networkx as nx
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import maximum_filter,zoom
Image.MAX_IMAGE_PIXELS=None
W=sys.argv[1]; Z,x0,y0,x1,y1=map(int,open(W+'/tekirova.txt').read().split()); n=2**Z; S=2
def px(lo,la): return ((lo+180)/360*n-x0)*256/S,((1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n-y0)*256/S
mp=156543.034*math.cos(math.radians(36.507))/n*S
im=Image.open(W+'/tekirova.png'); A=np.array(im)[::S,::S]; cov=A[...,3]>0; tree=np.load(W+'/agac.npy')[::S,::S]>.5; from scipy.ndimage import binary_opening; tree=binary_opening(tree,iterations=2) if .5>.5 else tree; H,Wd=tree.shape
E=json.load(open(W+'/tekirova.json',encoding='utf8'))['elements']; N={e['id']:(e['lon'],e['lat']) for e in E if e['type']=='node'}; ways=[e for e in E if e['type']=='way' and 'tags' in e]
bh=np.zeros((H,Wd),np.float32); L=Image.new('F',(Wd,H),0); d=ImageDraw.Draw(L); nb=0
for e in ways:
    if 'building' in e['tags']:
        q=[px(*N[i]) for i in e['nodes'] if i in N]
        try: h=float(e['tags'].get('height',float(e['tags'].get('building:levels',2))*3.2))
        except ValueError: h=6.4
        if len(q)>2: d.polygon(q,fill=h); nb+=1
bh=np.array(L); th=np.full((H,Wd),6.,np.float32); src='sabit 6 m'
if os.path.exists(W+'/chm.npz'):
    c=np.load(W+'/chm.npz'); a=maximum_filter(c['a'],5); R=6378137.; W2=2*math.pi*R; gx=((np.arange(Wd)*S/256+x0)/n-.5)*W2; gy=(.5-(np.arange(H)*S/256+y0)/n)*W2
    i=np.clip(((float(c['y0'])-gy)/float(c['s'])).astype(int),0,a.shape[0]-1); j=np.clip(((gx-float(c['x0']))/float(c['s'])).astype(int),0,a.shape[1]-1); th=np.clip(a[np.ix_(i,j)],3,20); raw=a[np.ix_(i,j)]; src='Meta haritasi, ortanca %.1f m, modelin agac dedigi yerde Meta 2 m alti: %%%.0f, Meta 3 m ustu yerde model agac diyor: %%%.0f'%(np.median(raw[tree&cov]),100*(raw[tree&cov]<2).mean(),100*tree[(raw>3)&cov].mean())
th=np.where(tree&(bh==0),th,0)
def sun(h,doy=196,la=36.507,lo=30.54):
    B=2*math.pi*(doy-81)/364; eq=9.87*math.sin(2*B)-7.53*math.cos(B)-1.5*math.sin(B); dec=math.radians(23.45*math.sin(2*math.pi*(284+doy)/365)); ha=math.radians(15*(h-3+lo/15+eq/60-12)); p=math.radians(la)
    el=math.asin(math.sin(p)*math.sin(dec)+math.cos(p)*math.cos(dec)*math.cos(ha)); az=math.atan2(-math.sin(ha)*math.cos(dec),math.cos(p)*math.sin(dec)-math.sin(p)*math.cos(dec)*math.cos(ha)); return el,az%(2*math.pi)
def shade(hm,el,az):
    o=hm>0; mx=hm.max()/math.tan(el); k=1
    while k*mp<=mx:
        dx,dy=int(round(-math.sin(az)*k)),int(round(math.cos(az)*k)); r=np.zeros_like(hm); r[max(dy,0):H+min(dy,0),max(dx,0):Wd+min(dx,0)]=hm[max(-dy,0):H+min(-dy,0),max(-dx,0):Wd+min(-dx,0)]; o|=r>k*mp*math.tan(el); k+=1
    return o
no={'motorway','trunk','construction','proposed','raceway'}; segs=[]
for e in ways:
    if e['tags'].get('highway') and e['tags']['highway'] not in no:
        for a,b in zip(e['nodes'],e['nodes'][1:]):
            if a in N and b in N: segs.append((a,b,px(*N[a]),px(*N[b])))
def graph(sh):
    g=nx.Graph()
    for a,b,p,q in segs:
        l=math.dist(p,q)*mp
        if l<.1: continue
        t=np.linspace(0,1,max(2,int(l/1.5)+1)); X,Y=p[0]+(q[0]-p[0])*t,p[1]+(q[1]-p[1])*t; ux,uy=(q[1]-p[1])/l*mp,-(q[0]-p[0])/l*mp; best=0
        I=[(np.clip((Y+o*uy/mp).astype(int),-1,H),np.clip((X+o*ux/mp).astype(int),-1,Wd)) for o in(-3,0,3)]
        if any((i<0).any() or (i>=H).any() or (j<0).any() or (j>=Wd).any() for i,j in I) or not cov[I[1]].all(): continue
        best=max(sh[I[0]].mean(),sh[I[2]].mean(),sh[I[1]].mean()); g.add_edge(a,b,l=l,s=l*(1-best))
    for u,v,k in g.edges(data=True): k['c']=k['l']+3*k['s']
    return g.subgraph(max(nx.connected_components(g),key=len)).copy()
tot=lambda g,r,k: sum(g[a][b][k] for a,b in zip(r,r[1:]))
print('kapsamdaki bina',nb,'agac yuksekligi:',src,'| izgara m',round(mp,2)); rng=np.random.default_rng(1); keep=None
for h in (11,14,16.5):
    el,az=sun(h); sb=shade(bh,el,az); sa=sb|shade(th,el,az); gb,ga=graph(sb),graph(sa); T=sum(k['l'] for *_,k in ga.edges(data=True)); fb=1-sum(k['s'] for *_,k in gb.edges(data=True))/T; fa=1-sum(k['s'] for *_,k in ga.edges(data=True))/T
    V=sorted(ga); R=[]
    for _ in range(4000):
        a,b=(V[i] for i in rng.integers(0,len(V),2)); D=math.dist(px(*N[a]),px(*N[b]))*mp
        if not 300<D<1200: continue
        r1=nx.shortest_path(ga,a,b,weight='l'); r2=nx.shortest_path(ga,a,b,weight='c'); r3=nx.shortest_path(gb,a,b,weight='c'); R.append((tot(ga,r1,'l'),tot(ga,r1,'s'),tot(ga,r2,'l'),tot(ga,r2,'s'),tot(ga,r3,'l'),tot(ga,r3,'s'),a,b))
        if len(R)>=300: break
    Q=np.array([r[:6] for r in R]); df=Q[:,3]<Q[:,1]-20
    print(f'saat {h}: gunes yuksekligi {math.degrees(el):.0f} yon {math.degrees(az):.0f} | yol {T/1000:.1f} km, golgeli: yalniz bina %{100*fb:.0f}, bina+agac %{100*fa:.0f} | {len(R)} rota: kisa yol {Q[:,0].mean():.0f} m gunes {Q[:,1].mean():.0f} m -> golgeli yol {Q[:,2].mean():.0f} m gunes {Q[:,3].mean():.0f} m; yalniz bina bilen rota gunes {Q[:,5].mean():.0f} m ({Q[:,4].mean():.0f} m); belirgin iyilesen rota %{100*df.mean():.0f}')
    if h==14: keep=(sa,ga,R,Q)
sa,ga,R,Q=keep; gain=(Q[:,1]-Q[:,3])/Q[:,0]; k=np.argsort(gain)[int(.9*len(gain))]; a,b=R[k][6:]; r1=nx.shortest_path(ga,a,b,weight='l'); r2=nx.shortest_path(ga,a,b,weight='c')
print('ornek rota (iyi %10 icinden):',np.round(Q[k][:4]))
V=A[...,:3].astype(np.float32); V[sa&cov]=V[sa&cov]*.45+np.array([20,40,110])*.55; J=Image.fromarray(V.astype('uint8')); d=ImageDraw.Draw(J)
for r,c in((r1,(255,60,40)),(r2,(60,255,90))): d.line([px(*N[i]) for i in r],fill=c,width=9,joint='curve')
for i,c in((a,'white'),(b,'yellow')): x,y=px(*N[i]); d.ellipse([x-16,y-16,x+16,y+16],fill=c,outline='black',width=4)
P=np.array([px(*N[i]) for i in r1+r2]); x,y=P.min(0)-170; u,v=P.max(0)+170; J.crop((max(0,int(x)),max(0,int(y)),min(Wd,int(u)),min(H,int(v)))).save(W+'/rota_chm_gevsek.png')
M=A[...,:3].copy(); M[tree&cov]=(M[tree&cov]*.4+np.array([255,0,200])*.6).astype('uint8'); yy,xx=1300,1000; Image.fromarray(np.hstack([A[yy:yy+700,xx:xx+700,:3],M[yy:yy+700,xx:xx+700]])).save(W+'/agac_chm_gevsek.png')
