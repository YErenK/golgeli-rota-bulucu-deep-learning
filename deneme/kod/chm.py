import sys,struct,zlib,math,urllib.request,numpy as np
W=sys.argv[1]; U='https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/122103011.tif'
def rd(o,n): return urllib.request.urlopen(urllib.request.Request(U,headers={'Range':f'bytes={o}-{o+n-1}'}),timeout=90).read()
h=rd(0,65536); E='<' if h[:2]==b'II' else '>'; big=struct.unpack(E+'H',h[2:4])[0]==43
off=struct.unpack(E+('Q' if big else 'I'),h[8:16] if big else h[4:8])[0]; b=rd(off,8192) if off+8192>len(h) else h[off:off+8192]
n=struct.unpack(E+('Q' if big else 'H'),b[:8 if big else 2])[0]; p=8 if big else 2; sz=20 if big else 12; ty={1:'B',2:'c',3:'H',4:'I',5:'II',12:'d',16:'Q',13:'I'}; T={}
for i in range(n):
    e=b[p+i*sz:p+(i+1)*sz]; tag,t=struct.unpack(E+'HH',e[:4]); c=struct.unpack(E+('Q' if big else 'I'),e[4:12] if big else e[4:8])[0]; T[tag]=(t,c,e[12:] if big else e[8:])
def val(tag):
    t,c,r=T[tag]; s=struct.calcsize(E+ty[t]); N=s*c
    if N>len(r): r=rd(struct.unpack(E+('Q' if big else 'I'),r)[0],N)
    return struct.unpack(E+ty[t]*c,r[:N])
g=lambda t,d=None: val(t)[0] if t in T else d
w,hh,tw,th,comp,bits,pred,fmt=g(256),g(257),g(322),g(323),g(259),g(258),g(317,1),g(339,1); sc=val(33550); tp=val(33922); print('boyut',w,hh,'kare',tw,th,'sikistirma',comp,'bit',bits,'tahmin',pred,'bicim',fmt,'olcek',sc[:2],'kose',tp[3:5])
R=6378137.0; mx=lambda lo:math.radians(lo)*R; my=lambda la:R*math.log(math.tan(math.pi/4+math.radians(la)/2))
c0,c1=int((mx(30.5300)-tp[3])/sc[0]),int((mx(30.5480)-tp[3])/sc[0]); r0,r1=int((tp[4]-my(36.5150))/sc[1]),int((tp[4]-my(36.4990))/sc[1])

if 324 in T: of,bc=val(324),val(325)
else: of,bc=val(273),val(279); tw,th=w,g(278)
print('seritler',len(of),'satir',th,'dt',bits,fmt); nx=math.ceil(w/tw); A=np.zeros((r1-r0,c1-c0),np.float32); dt={(8,1):'u1',(32,3):E+'f4',(16,1):E+'u2'}[(bits,fmt)]
def lzw(d):
    out=bytearray(); tab=[]; 
    def rs(): return [bytes([i]) for i in range(256)]+[b'',b'']
    tab=rs(); nb=9; buf=0; k=0; prev=None
    for x in d:
        buf=(buf<<8)|x; k+=8
        while k>=nb:
            c=(buf>>(k-nb))&((1<<nb)-1); k-=nb; buf&=(1<<k)-1
            if c==256: tab=rs(); nb=9; prev=None; continue
            if c==257: return bytes(out)
            s=tab[c] if c<len(tab) else prev+prev[:1]
            out+=s
            if prev is not None: tab.append(prev+s[:1])
            prev=s
            nb=12 if len(tab)>=2047 else 11 if len(tab)>=1023 else 10 if len(tab)>=511 else 9
    return bytes(out)
for j in range(r0//th,(r1-1)//th+1):
    for i in range(c0//tw,(c1-1)//tw+1):
        k=j*nx+i
        if not bc[k]: continue
        d=rd(of[k],bc[k]); d=zlib.decompress(d) if comp in(8,32946) else lzw(d) if comp==5 else d
        a=np.frombuffer(d,dt); a=a[:tw*(len(a)//tw)].reshape(-1,tw)
        if pred==2: a=np.cumsum(a,1,dtype=a.dtype)
        a=a.astype(np.float32); y,x=j*th,i*tw; a0,a1,b0,b1=max(y,r0),min(y+len(a),r1),max(x,c0),min(x+tw,c1); A[a0-r0:a1-r0,b0-c0:b1-c0]=a[a0-y:a1-y,b0-x:b1-x]
np.savez(W+'/chm.npz',a=A,x0=tp[3]+c0*sc[0],y0=tp[4]-r0*sc[1],s=sc[0]); print('kesit',A.shape,'en yuksek agac',A.max(),'3 m ustu oran',(A>3).mean().round(3))
