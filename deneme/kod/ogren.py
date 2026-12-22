import sys,glob,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as G
Image.MAX_IMAGE_PIXELS=None
W=sys.argv[1]; rng=np.random.default_rng(0)
def F(a):
    a=a.astype(np.float32)/255; s=a.sum(2)+1e-3; L=a.mean(2); c=[a[...,0],a[...,1],a[...,2],(2*a[...,1]-a[...,0]-a[...,2])/s,(a[...,0]-a[...,2])/s]
    o=c+[G(x,g) for g in(2,6,16) for x in c]+[np.sqrt(np.maximum(G(L*L,g)-G(L,g)**2,0)) for g in(1.5,4,10)]
    return np.stack(o,-1)
def rd(p): return np.array(Image.open(p).convert('RGB')),np.array(Image.open(p[:-4]+'_m.png'))>0
tr=sorted(p for p in glob.glob(W+'/tcd/train_*.png') if not p.endswith('_m.png')); te=sorted(p for p in glob.glob(W+'/tcd/test_*.png') if not p.endswith('_m.png'))
X=[];Y=[]
for p in tr:
    a,m=rd(p); i=rng.integers(0,m.size,7000); X.append(F(a).reshape(-1,23)[i]); Y.append(m.ravel()[i])
X=np.concatenate(X);Y=np.concatenate(Y).astype(np.float32); mu,sd=X.mean(0),X.std(0)+1e-6; X=((X-mu)/sd).astype(np.float32); print('egitim foto',len(tr),'test foto',len(te),'piksel',len(X),'agac orani',Y.mean().round(3))
d=[23,64,32,1]; P=[p for i in range(3) for p in (rng.normal(0,np.sqrt(2/d[i]),(d[i],d[i+1])).astype(np.float32),np.zeros(d[i+1],np.float32))]; M=[0*p for p in P];V=[0*p for p in P]; t=0
def fw(x):
    h1=np.maximum(x@P[0]+P[1],0); h2=np.maximum(h1@P[2]+P[3],0); return h1,h2,(h2@P[4]+P[5])[:,0]
for ep in range(14):
    for b in np.array_split(rng.permutation(len(X)),len(X)//2048):
        x,y=X[b],Y[b]; h1,h2,z=fw(x); g=((1/(1+np.exp(-np.clip(z,-30,30)))-y)/len(b))[:,None]; g2=(g@P[4].T)*(h2>0); g1=(g2@P[2].T)*(h1>0)
        D=[x.T@g1,g1.sum(0),h1.T@g2,g2.sum(0),h2.T@g,g.sum(0)]; t+=1; lr=2e-3*(1-ep/14)+1e-4
        for k in range(6): M[k]=.9*M[k]+.1*D[k]; V[k]=.999*V[k]+.001*D[k]**2; P[k]-=lr*(M[k]/(1-.9**t))/(np.sqrt(V[k]/(1-.999**t))+1e-8)
def pr(a): f=F(a); s=f.shape[:2]; z=np.concatenate([fw(((q-mu)/sd).astype(np.float32))[2] for q in np.array_split(f.reshape(-1,23),max(1,f.size//23//400000))]); return G(1/(1+np.exp(-np.clip(z.reshape(s),-30,30))),1.5)
I=U=ok=n=0; eI=eU=0
for p in te:
    a,m=rd(p); q=pr(a)>.5; I+=(q&m).sum();U+=(q|m).sum();ok+=(q==m).sum();n+=m.size; b=a.astype(float); e=(2*b[...,1]-b[...,0]-b[...,2])/(b.sum(2)+1)>.06; eI+=(e&m).sum();eU+=(e|m).sum()
print('TEST (yeni yerler) IoU',round(I/U,3),'dogruluk',round(ok/n,3),'| sadece yesillik kurali IoU',round(eI/eU,3))
T=np.array(Image.open(W+'/tekirova.png')); H=T.shape[0]; out=np.zeros(T.shape[:2],np.float32)
for y in range(0,H,800):
    a,b=max(0,y-60),min(H,y+860); out[y:y+800]=pr(T[a:b,:,:3])[y-a:y-a+800]
out[T[...,3]==0]=0; np.save(W+'/agac.npy',out); print('Tekirova agac orani',((out>.5).sum()/(T[...,3]>0).sum()).round(3))
