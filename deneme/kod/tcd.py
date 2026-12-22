import sys,json,io,urllib.request,concurrent.futures as cf
from PIL import Image
W=sys.argv[1]
def get(u): return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'ogrenci-projesi-deneme'}),timeout=90).read()
J=[]
for sp,offs in(('train',range(0,4000,400)),('test',range(0,400,80))):
    for o in offs:
        try: d=json.loads(get(f'https://datasets-server.huggingface.co/rows?dataset=restor%2Ftcd&config=default&split={sp}&offset={o}&length=8'))
        except Exception as e: print(sp,o,'HATA',e); continue
        if not J: print('alanlar',[f['name'] for f in d['features']],'toplam',d.get('num_rows_total'))
        for r in d['rows']: J.append((sp,r['row_idx'],r['row']['image']['src'],r['row']['annotation']['src']))
def g(j):
    try: a=Image.open(io.BytesIO(get(j[2]))).convert('RGB'); m=Image.open(io.BytesIO(get(j[3]))).convert('L')
    except Exception as e: return 0
    a.resize((853,853),Image.BILINEAR).save(f'{W}/tcd/{j[0]}_{j[1]}.png'); m.resize((853,853),Image.NEAREST).save(f'{W}/tcd/{j[0]}_{j[1]}_m.png'); return 1   # 10 cm -> 24 cm
with cf.ThreadPoolExecutor(6) as p: print('agac ornegi',sum(p.map(g,J)),'/',len(J))
