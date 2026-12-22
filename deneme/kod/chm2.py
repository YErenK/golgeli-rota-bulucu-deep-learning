import sys,struct,zlib,math,urllib.request,numpy as np
W,out,la0,lo0,la1,lo1=sys.argv[1],sys.argv[2],*map(float,sys.argv[3:7]); R=6378137.; mx=lambda lo:math.radians(lo)*R; my=lambda la:R*math.log(math.tan(math.pi/4+math.radians(la)/2))
def key(la,lo,z=9): n=2**z; x=int((lo+180)/360*n); y=int((1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n); return ''.join(str(((x>>i)&1)+2*((y>>i)&1)) for i in range(z-1,-1,-1))
k={key(a,o) for a in(la0,la1) for o in(lo0,lo1)}; print('quadkey',k); assert len(k)==1
U=f'https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{k.pop()}.tif'
def rd(o,n): return urllib.request.urlopen(urllib.request.Request(U,headers={'Range':f'bytes={o}-{o+n-1}'}),timeout=200).read()
h=rd(0,65536); E='<' if h[:2]==b'II' else '>'; big=struct.unpack(E+'H',h[2:4])[0]==43; off=struct.unpack(E+('Q' if big else 'I'),h[8:16] if big else h[4:8])[0]; b=rd(off,8192)
n=struct.unpack(E+('Q' if big else 'H'),b[:8 if big else 2])[0]; p=8 if big else 2; sz=20 if big else 12; T={}
for i in range(n):
    e=b[p+i*sz:p+(i+1)*sz]; tag,t=struct.unpack(E+'HH',e[:4]); T[tag]=(t,struct.unpack(E+('Q' if big else 'I'),e[4:12] if big else e[4:8])[0],e[12:] if big else e[8:])
def val(tag):
    t,c,r=T[tag]; f={3:'H',4:'I',12:'d',16:'Q'}[t]; N=struct.calcsize(E+f)*c
    if N>len(r): r=rd(struct.unpack(E+('Q' if big else 'I'),r)[0],N)
    return struct.unpack(E+f*c,r[:N])
w=val(256)[0]; assert val(278)[0]==1 and val(259)[0]==8; pred=val(317)[0] if 317 in T else 1; s=val(33550); tp=val(33922); of,bc=val(273),val(279)
c0,c1,r0,r1=int((mx(lo0)-tp[3])/s[0]),int((mx(lo1)-tp[3])/s[0]),int((tp[4]-my(la1))/s[1]),int((tp[4]-my(la0))/s[1]); lo,hi=min(of[r0:r1]),max(o+c for o,c in zip(of[r0:r1],bc[r0:r1])); print('tek parca MB',round((hi-lo)/1e6,1)); D=rd(lo,hi-lo); A=np.zeros((r1-r0,c1-c0),np.float32)
for r in range(r0,r1):
    a=np.frombuffer(zlib.decompress(D[of[r]-lo:of[r]-lo+bc[r]]),'u1'); a=np.cumsum(a,dtype='u1') if pred==2 else a; A[r-r0]=a[c0:c1]
np.savez(f'{W}/{out}.npz',a=A,x0=tp[3]+c0*s[0],y0=tp[4]-r0*s[1],s=s[0]); print(out,A.shape,'3 m ustu oran',(A>=3).mean().round(3),'en yuksek',A.max())
