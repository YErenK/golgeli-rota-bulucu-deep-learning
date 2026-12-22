import sys,json,math,numpy as np,networkx as nx
from PIL import Image,ImageDraw,ImageFont
W,FL,DRAW=sys.argv[1],float(sys.argv[2]),sys.argv[3]=='1'; la0,lo0,la1,lo1=39.7640,30.5050,39.7800,30.5300; R=6378137.; mp=.6; k0=math.cos(math.radians(39.772))
X=lambda lo:math.radians(lo)*R; Y=lambda la:R*math.log(math.tan(math.pi/4+math.radians(la)/2)); Wd,H=int((X(lo1)-X(lo0))*k0/mp),int((Y(la1)-Y(la0))*k0/mp); px=lambda lo,la:((X(lo)-X(lo0))*k0/mp,(Y(la1)-Y(la))*k0/mp)
E=json.load(open(W+'/osm.json',encoding='utf8'))['elements']; N={e['id']:(e['lon'],e['lat']) for e in E if e['type']=='node'}; P={i:px(*v) for i,v in N.items()}; ways=[e for e in E if e['type']=='way' and 'tags' in e]
L=Image.new('F',(Wd,H),0); d=ImageDraw.Draw(L)
for e in ways:
    if 'building' in e['tags']:
        try: h=float(e['tags'].get('building:levels',FL))*3.2
        except ValueError: h=FL*3.2
        q=[P[i] for i in e['nodes'] if i in P]; len(q)>2 and d.polygon(q,fill=h)
bh=np.array(L); c=np.load(W+'/chm2_genis.npz'); a=c['a']; i=np.clip(((float(c['y0'])-(Y(la1)-np.arange(H)*mp/k0))/float(c['s'])).astype(int),0,a.shape[0]-1); j=np.clip((((X(lo0)+np.arange(Wd)*mp/k0)-float(c['x0']))/float(c['s'])).astype(int),0,a.shape[1]-1); t=a[np.ix_(i,j)]; th=np.where((t>=3)&(bh==0),t,0).astype(np.float32)
def sun(h,doy=196,la=39.772,lo=30.5175):
    g=2*math.pi/365*(doy-1+(h-12)/24); eq=229.18*(.000075+.001868*math.cos(g)-.032077*math.sin(g)-.014615*math.cos(2*g)-.040849*math.sin(2*g)); dec=.006918-.399912*math.cos(g)+.070257*math.sin(g)-.006758*math.cos(2*g)+.000907*math.sin(2*g)-.002697*math.cos(3*g)+.00148*math.sin(3*g); ha=math.radians(15*(h-3+lo/15+eq/60-12)); p=math.radians(la)
    return math.asin(math.sin(p)*math.sin(dec)+math.cos(p)*math.cos(dec)*math.cos(ha)),math.atan2(-math.sin(ha)*math.cos(dec),math.cos(p)*math.sin(dec)-math.sin(p)*math.cos(dec)*math.cos(ha))%(2*math.pi)
def shade(hm,el,az):
    o=hm>0; k=1; m=hm.max()/math.tan(el)
    while k*mp<=m:
        dx,dy=int(round(-math.sin(az)*k)),int(round(math.cos(az)*k)); r=np.zeros_like(hm); r[max(dy,0):H+min(dy,0),max(dx,0):Wd+min(dx,0)]=hm[max(-dy,0):H+min(-dy,0),max(-dx,0):Wd+min(-dx,0)]; o|=r>k*mp*math.tan(el); k+=1
    return o
no={'motorway','trunk','construction','proposed','raceway'}; G=[]
for e in ways:
    if e['tags'].get('highway') and e['tags']['highway'] not in no:
        off=6 if e['tags']['highway'] in('primary','secondary','tertiary') else 3.5
        for u,v in zip(e['nodes'],e['nodes'][1:]):
            if u in P and v in P:
                p,q=P[u],P[v]; l=math.dist(p,q)*mp
                if l<.1: continue
                s=np.linspace(0,1,max(2,int(l/1.5)+1)); x,y=p[0]+(q[0]-p[0])*s,p[1]+(q[1]-p[1])*s; ux,uy=(q[1]-p[1])/l*mp,-(q[0]-p[0])/l*mp; I=[((y+o*uy/mp).astype(int),(x+o*ux/mp).astype(int)) for o in(-off,off)]
                if all((i>=0).all() and (i<H).all() and (j>=0).all() and (j<Wd).all() for i,j in I): G.append((u,v,l,I))
def graph(sh):
    g=nx.Graph()
    for u,v,l,I in G: s=l*(1-max(sh[k].mean() for k in I)); g.add_edge(u,v,l=l,s=s,c=l+3*s)
    return g.subgraph(max(nx.connected_components(g),key=len)).copy()
tot=lambda g,r,k:sum(g[a][b][k] for a,b in zip(r,r[1:])); S={}; print(f'== kat varsayimi {FL:.0f}, agac alani %{100*(th>0).mean():.1f}, bina alani %{100*(bh>0).mean():.1f}')
for h in (9,11,13,15,17,19):
    el,az=sun(h); sb=shade(bh,el,az); sa=sb|shade(th,el,az); g=graph(sa); gb=graph(sb); V=sorted(g); rng=np.random.default_rng(2); Q=[]
    while len(Q)<200:
        u,v=(V[i] for i in rng.integers(0,len(V),2)); D=math.dist(P[u],P[v])*mp
        if 500<D<1500: r1=nx.shortest_path(g,u,v,weight='l'); r2=nx.shortest_path(g,u,v,weight='c'); Q.append((tot(g,r1,'l'),tot(g,r1,'s'),tot(g,r2,'l'),tot(g,r2,'s'),u,v))
    q=np.array([x[:4] for x in Q]); T=sum(k['l'] for *_,k in g.edges(data=True)); f=lambda g:100*(1-sum(k['s'] for *_,k in g.edges(data=True))/T); S[h]=(sa,g,Q,q)
    print(f'saat {h}: gunes {math.degrees(el):.0f} derece, 10 m agacin golgesi {10/math.tan(el):.0f} m | yol {T/1000:.0f} km golgeli bina %{f(gb):.0f} bina+agac %{f(g):.0f} | kisa {q[:,0].mean():.0f} m gunes {q[:,1].mean():.0f} -> golgeli {q[:,2].mean():.0f} m gunes {q[:,3].mean():.0f}')
if DRAW:
    hs=(9,13,17); best=None
    for x in S[13][2]:
        u,v=x[4:]; rs=[nx.shortest_path(S[h][1],u,v,weight='c') for h in hs]; sh=nx.shortest_path(S[13][1],u,v,weight='l'); es=[{frozenset(z) for z in zip(r,r[1:])} for r in rs]; L_=lambda A:sum(S[13][1][min(e)][max(e)]['l'] for e in A); dif=min(L_(es[0]^es[1]),L_(es[1]^es[2]),L_(es[0]^es[2])); gain=min(tot(S[h][1],sh,'s')-tot(S[h][1],r,'s') for h,r in zip(hs,rs))
        if gain>60 and (best is None or dif>best[0]): best=(dif,u,v,rs,sh)
    _,u,v,rs,sh=best; Z=np.array([P[i] for r in rs+[sh] for i in r]); a0=np.maximum(Z.min(0)-90,0).astype(int); a1=np.minimum(Z.max(0)+90,(Wd,H)).astype(int); F=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',30); f2=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',23); pan=[]
    for h,r in zip(hs,rs):
        sa,g=S[h][:2]; M=np.full((H,Wd,3),(250,240,205),np.uint8); M[sa]=(150,160,190); M[th>0]=(90,160,90); M[bh>0]=(205,120,95); im=Image.fromarray(M); d=ImageDraw.Draw(im)
        d.line([P[i] for i in sh],fill=(215,30,30),width=6); d.line([P[i] for i in r],fill=(0,90,255),width=8,joint='curve')
        for i,col in((u,'white'),(v,'yellow')): x,y=P[i]; d.ellipse([x-13,y-13,x+13,y+13],fill=col,outline='black',width=3)
        im=im.crop((*a0,*a1)); s=620/im.width; im=im.resize((620,int(im.height*s))); B=Image.new('RGB',(640,im.height+100),'white'); B.paste(im,(10,90)); d=ImageDraw.Draw(B); d.text((12,8),f'Saat {h:02d}:00',fill='black',font=F); d.text((12,50),f"güneşte: kırmızı {tot(g,sh,'s'):.0f} m, mavi {tot(g,r,'s'):.0f} m (yol {tot(g,sh,'l'):.0f} / {tot(g,r,'l'):.0f} m)",fill='black',font=f2); pan.append(B)
    O=Image.new('RGB',(sum(p.width for p in pan),pan[0].height),'white'); x=0
    for p in pan: O.paste(p,(x,0)); x+=p.width
    O.save(W+'/eskisehir_saat.png'); print('resim',O.size)
