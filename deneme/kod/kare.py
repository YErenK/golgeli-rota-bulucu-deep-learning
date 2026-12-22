import sys,math,io,urllib.request,concurrent.futures as cf
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
W=sys.argv[1]; Z=19; T='https://tiles.openaerialmap.org/60bf4af2ded1430005e42aed/0/60bf4af2ded1430005e42aee/%d/%d/%d'
def f(lo,la): n=2**Z; return (lo+180)/360*n,(1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n
x0,y0=map(int,f(30.5315,36.5138)); x1,y1=map(int,f(30.5464,36.5003))
def g(a):
    for _ in range(3):
        try: return a,urllib.request.urlopen(urllib.request.Request(T%(Z,*a),headers={'User-Agent':'ogrenci-projesi-deneme'}),timeout=40).read()
        except Exception as e: err=e
    return a,None
J=[(x,y) for x in range(x0,x1+1) for y in range(y0,y1+1)]; S=Image.new('RGBA',((x1-x0+1)*256,(y1-y0+1)*256)); bad=0
with cf.ThreadPoolExecutor(8) as p:
    for (x,y),b in p.map(g,J):
        if not b: bad+=1; continue
        S.paste(Image.open(io.BytesIO(b)).convert('RGBA'),((x-x0)*256,(y-y0)*256))
S.save(W+'/tekirova.png'); open(W+'/tekirova.txt','w').write(f'{Z} {x0} {y0} {x1} {y1}')
print('kare',len(J),'eksik',bad,'boyut',S.size,'m/piksel',round(156543.034*math.cos(math.radians(36.507))/2**Z,3)); q=S.convert('RGB'); q.thumbnail((1100,1100)); q.save(W+'/tekirova_kucuk.jpg')
