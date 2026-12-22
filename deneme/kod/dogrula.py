import sys,json,math,urllib.request,numpy as np
from PIL import Image,ImageDraw
Image.MAX_IMAGE_PIXELS=None; W=sys.argv[1]
def s1(h,doy,la,lo):
    B=2*math.pi*(doy-81)/364; eq=9.87*math.sin(2*B)-7.53*math.cos(B)-1.5*math.sin(B); dec=math.radians(23.45*math.sin(2*math.pi*(284+doy)/365)); return el(h,eq,dec,la,lo)
def s2(h,doy,la,lo):
    g=2*math.pi/365*(doy-1+(h-12)/24); eq=229.18*(.000075+.001868*math.cos(g)-.032077*math.sin(g)-.014615*math.cos(2*g)-.040849*math.sin(2*g)); dec=.006918-.399912*math.cos(g)+.070257*math.sin(g)-.006758*math.cos(2*g)+.000907*math.sin(2*g)-.002697*math.cos(3*g)+.00148*math.sin(3*g); return el(h,eq,dec,la,lo)
def el(h,eq,dec,la,lo):
    ha=math.radians(15*(h-3+lo/15+eq/60-12)); p=math.radians(la); e=math.asin(math.sin(p)*math.sin(dec)+math.cos(p)*math.cos(dec)*math.cos(ha)); a=math.atan2(-math.sin(ha)*math.cos(dec),math.cos(p)*math.sin(dec)-math.sin(p)*math.cos(dec)*math.cos(ha)); return math.degrees(e),math.degrees(a)%360
D=[(abs(s1(h,d,39.77,30.52)[0]-s2(h,d,39.77,30.52)[0]),abs((s1(h,d,39.77,30.52)[1]-s2(h,d,39.77,30.52)[1]+180)%360-180)) for d in range(1,366,7) for h in np.arange(8,18,.5) if s2(h,d,39.77,30.52)[0]>10]; print('bizim formul ile NOAA formulu en buyuk fark: yukseklik %.1f derece, yon %.1f derece'%tuple(np.max(D,0)))
try:
    j=json.load(urllib.request.urlopen('https://api.sunrise-sunset.org/json?lat=39.77&lng=30.52&date=2026-07-15&formatted=0',timeout=40))['results']; print('dis kaynak (UTC): ogle',j['solar_noon'],'batis',j['sunset']); H=np.arange(4,23,1/120); e=[s2(h,196,39.77,30.52)[0] for h in H]; f=lambda x:'%02d:%02d'%(int(x),int(x%1*60)); print('bizim (TSI): ogle',f(H[int(np.argmax(e))]),'batis',f([h for h,v in zip(H,e) if v>-.83][-1]))
except Exception as x: print('dis kaynak HATA',x)
R=[r for r in json.load(open(W+'/oam/liste.json',encoding='utf8'))['results'] if 'Tekirova' in r['title']][0]; print('cekim',r'',R['acquisition_start'],R['acquisition_end'],'kamera',(R.get('properties') or {}).get('sensor'),R.get('platform'))
Z,x0,y0,x1,y1=map(int,open(W+'/tekirova.txt').read().split()); n=2**Z; I=np.array(Image.open(W+'/tekirova.png')); cov=I[...,3]>0; A=I[...,:3].astype(np.float32); lum=A.mean(2); mp=156543.034*math.cos(math.radians(36.507))/n
E=json.load(open(W+'/tekirova.json',encoding='utf8'))['elements']; N={e['id']:(e['lon'],e['lat']) for e in E if e['type']=='node'}
px=lambda lo,la:(((lo+180)/360*n-x0)*256,((1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n-y0)*256)
L=Image.new('1',(I.shape[1],I.shape[0]),0); d=ImageDraw.Draw(L); [d.polygon([px(*N[i]) for i in e['nodes'] if i in N],fill=1) for e in E if e['type']=='way' and 'building' in e.get('tags',{})]; bld=np.array(L)
sm=A.sum(2)+1; exg=(2*A[...,1]-A[...,0]-A[...,2])/sm; can=(exg>.06)&(lum>45)&cov   # gunes alan yaprak
def ring(m,excl,r,sub):
    o=[]
    for t in range(0,360,10):
        dx,dy=int(round(r/mp*math.sin(math.radians(t)))),int(round(-r/mp*math.cos(math.radians(t)))); k=np.roll(m,(dy,dx),(0,1))&~excl&cov&sub; o.append((lum[k]<60).mean())
    o=np.array(o); v=(o*np.exp(1j*np.radians(np.arange(0,360,10)))).sum(); return np.degrees(np.angle(v))%360,o
al=np.ones_like(cov); orch=np.zeros_like(cov); h,w=cov.shape; orch[int(.30*h):int(.62*h),int(.21*w):int(.30*w)]=1
for nm,m,sub,rs in(('meyve bahcesi agaclari',can,orch,(1.5,2.5)),('binalar',bld,al,(3,5))):
    for r in rs: a,o=ring(m,m,r,sub); print(f'{nm} {r} m: golge yonu {a:.0f} derece, en koyu yon {int(np.argmax(o))*10}, koyu oran {o.max():.2f}/{o.min():.2f}')
for hh in np.arange(9,18.01,1): e,a=s2(hh,148,36.507,30.54); print(f'saat {hh:.0f}: hesaplanan golge yonu {(a+180)%360:.0f}, gunes yuksekligi {e:.0f}',end=' | ')
print(); y,x=int(.42*h),int(.235*w); Image.fromarray(I[y:y+420,x:x+420,:3]).resize((840,840)).save(W+'/bahce.png')
