import sys,json,math,os,time,numpy as np
from scipy.ndimage import maximum_filter
W=sys.argv[1]; R=6378137.; t0=time.time()
T=[(e['lon'],e['lat']) for e in json.load(open(W+'/agac_genis.json',encoding='utf8'))['elements'] if e['type']=='node']; T=np.array(T); print('haritada elle islenmis agac',len(T))
mx=np.radians(T[:,0])*R; my=R*np.log(np.tan(np.pi/4+np.radians(T[:,1])/2)); rng=np.random.default_rng(0); an=rng.random(len(T)*5)*2*np.pi; k=1/math.cos(math.radians(39.77))
far=(np.tile(mx,5)+30*k*np.cos(an),np.tile(my,5)+30*k*np.sin(an))
d=np.hypot(far[0][:,None]-mx,far[1][:,None]-my).min(1)/k; far=(far[0][d>12],far[1][d>12])
cells=len(set(zip((mx//(200*k)).astype(int),(my//(200*k)).astype(int)))); print('kac ayri 200 m karede',cells,'| karsilastirma noktasi',len(far[0]))
for n in ('chm2_genis','chm1_genis'):
    p=f'{W}/{n}.npz'
    while not os.path.exists(p) and time.time()-t0<420: time.sleep(2)
    if not os.path.exists(p): print(n,'gelmedi'); continue
    for _ in range(30):
        try: c=np.load(p); a=c['a']; break
        except Exception: time.sleep(1)
    M=maximum_filter(a,7); f=lambda x,y:M[np.clip(((float(c['y0'])-y)/float(c['s'])).astype(int),0,a.shape[0]-1),np.clip(((x-float(c['x0']))/float(c['s'])).astype(int),0,a.shape[1]-1)]
    q,r=f(mx,my),f(*far); print(n,'3 m icinde >=2 m bitki: agacta %%%.0f, 30 m yanda %%%.0f | >=3 m: agacta %%%.0f, yanda %%%.0f | agaclarda ortanca boy %.1f m'%(100*(q>=2).mean(),100*(r>=2).mean(),100*(q>=3).mean(),100*(r>=3).mean(),np.median(q)))
