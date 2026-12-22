import sys,struct,zlib,math,io,urllib.request,numpy as np,concurrent.futures as cf
from PIL import Image
W,out,la0,lo0,la1,lo1=sys.argv[1],sys.argv[2],*map(float,sys.argv[3:7]); R=6378137.; mx=lambda lo:math.radians(lo)*R; my=lambda la:R*math.log(math.tan(math.pi/4+math.radians(la)/2))
def key(la,lo,z=10): n=2**z; x=int((lo+180)/360*n); y=int((1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n); return ''.join(str(((x>>i)&1)+2*((y>>i)&1)) for i in range(z-1,-1,-1))
X0,X1,Y0,Y1=mx(lo0),mx(lo1),my(la0),my(la1); S=None
def one(k):
    U=f'https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/{k}.tif'
    def rd(o,n):
        for t in range(3):
            try: return urllib.request.urlopen(urllib.request.Request(U,headers={'Range':f'bytes={o}-{o+n-1}'}),timeout=90).read()
            except Exception as e: err=e
        raise err
    h=rd(0,65536); E='<' if h[:2]==b'II' else '>'; big=struct.unpack(E+'H',h[2:4])[0]==43; off=struct.unpack(E+('Q' if big else 'I'),h[8:16] if big else h[4:8])[0]; b=rd(off,8192); n=struct.unpack(E+('Q' if big else 'H'),b[:8 if big else 2])[0]; p=8 if big else 2; sz=20 if big else 12; T={}
    for i in range(n):
        e=b[p+i*sz:p+(i+1)*sz]; tag,t=struct.unpack(E+'HH',e[:4]); T[tag]=(t,struct.unpack(E+('Q' if big else 'I'),e[4:12] if big else e[4:8])[0],e[12:] if big else e[8:])
    def val(tag,d=None):
        if tag not in T: return d
        t,c,r=T[tag]; f={3:'H',4:'I',12:'d',16:'Q',1:'B'}[t]; N=struct.calcsize(E+f)*c
        if N>len(r): r=rd(struct.unpack(E+('Q' if big else 'I'),r)[0],N)
        return struct.unpack(E+f*c,r[:N])
    w,H,comp,pred,bits,fmt=val(256)[0],val(257)[0],val(259)[0],val(317,(1,))[0],val(258)[0],val(339,(1,))[0]; s=val(33550); tp=val(33922); tiled=322 in T
    tw,th=(val(322)[0],val(323)[0]) if tiled else (w,val(278)[0]); of,bc=(val(324),val(325)) if tiled else (val(273),val(279)); print(k,w,H,'kare',tw,th,'sik',comp,'tahmin',pred,'bit',bits,fmt,'olcek',round(s[0],3),flush=True)
    c0,c1=max(0,int((X0-tp[3])/s[0])),min(w,int((X1-tp[3])/s[0])); r0,r1=max(0,int((tp[4]-Y1)/s[1])),min(H,int((tp[4]-Y0)/s[1])); nx=math.ceil(w/tw); dt={(8,1):'u1',(32,3):E+'f4',(16,1):E+'u2',(16,3):E+'f2'}[(bits,fmt)]
    if c1<=c0 or r1<=r0: return None
    def dec(d):
        if comp in(8,32946): a=np.frombuffer(zlib.decompress(d),dt); a=a[:len(a)//tw*tw].reshape(-1,tw); return np.cumsum(a,1,dtype=a.dtype) if pred==2 else a
        if comp==1: return np.frombuffer(d,dt).reshape(-1,tw)
        tg=[(256,4,tw),(257,4,th),(258,3,bits),(259,3,comp),(262,3,1),(273,4,0),(277,3,1),(278,4,th),(279,4,len(d)),(317,3,pred),(339,3,fmt)]; o=8+2+12*len(tg)+4; q=b'II*\0'+struct.pack('<IH',8,len(tg))+b''.join(struct.pack('<HHII',a,t,1,o if a==273 else v) for a,t,v in tg)+b'\0'*4+d; return np.array(Image.open(io.BytesIO(q)))
    J=[(j,i) for j in range(r0//th,(r1-1)//th+1) for i in range(c0//tw,(c1-1)//tw+1) if bc[j*nx+i]]; A=np.zeros((r1-r0,c1-c0),np.float32)
    def g(ji): k=ji[0]*nx+ji[1]; return ji,dec(rd(of[k],bc[k]))
    with cf.ThreadPoolExecutor(6) as ex:
        for (j,i),a in ex.map(g,J):
            y,x=j*th,i*tw; a0,a1,b0,b1=max(y,r0),min(y+a.shape[0],r1),max(x,c0),min(x+tw,c1); A[a0-r0:a1-r0,b0-c0:b1-c0]=a[a0-y:a1-y,b0-x:b1-x]
    return A,tp[3]+c0*s[0],tp[4]-r0*s[1],s[0]
P=[one(k) for k in sorted({key(a,o) for a in(la0,la1) for o in(lo0,lo1)})]; P=[p for p in P if p]; s=P[0][3]; x0=min(p[1] for p in P); y0=max(p[2] for p in P); M=np.zeros((int((y0-Y0)/s)+3,int((X1-x0)/s)+3),np.float32)
for a,x,y,_ in P: r,c=round((y0-y)/s),round((x-x0)/s); v=a[:M.shape[0]-r,:M.shape[1]-c]; M[r:r+v.shape[0],c:c+v.shape[1]]=v
M[~np.isfinite(M)|(M>200)|(M<0)]=0; np.savez(f'{W}/{out}.npz',a=M,x0=x0,y0=y0,s=s); print(out,M.shape,'en yuksek',M.max(),'3 m ustu oran',(M>=3).mean().round(4))
