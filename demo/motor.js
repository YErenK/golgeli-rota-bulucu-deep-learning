/* Gölge motoru: güneş konumu, yol örnek noktalarında gölge, kenar güneş oranları, Dijkstra.
 *
 * Python tarafının (src/golge/gunes.py, golge.py, graf.py) birebir JS karşılığıdır; tests/test_golge.py ikisini
 * karşılaştırır. Birebir uyuşma için korunan ayrıntılar:
 *  - round(): Python yarımları çifte yuvarlar (banker's rounding), Math.round yukarı; pyRound bunu taklit eder.
 *  - Aynı (dx, dy) kayması iki kez denenmez; eşik k ile değil hypot(dx, dy)·mp·tan(yükseklik) ile hesaplanır.
 *  - NumPy float32 boy dizisini Python float eşikle float32'de karşılaştırır: eşik Math.fround ile float32'ye çevrilir.
 *  - Bina ve ağaç ayrı ayrı taranır (her biri kendi en yüksek değeriyle sınırlı menzil), sonuç VEYA'lanır.
 * Tarayıcıda window.Motor, Node'da module.exports olarak kullanılır.
 */
(function (kok) {
  "use strict";
  const RAD = Math.PI / 180;
  const EN_DUSUK = 3 * RAD;   // golge.EN_DUSUK_YUKSEKLIK: güneş bundan alçaksa doğrudan güneş yok
  const EN_UZUN_M = 150;      // golge.EN_UZUN_GOLGE_M

  // ---------- güneş konumu (gunes.py, NOAA yaklaşık formülleri)
  function yilinGunu(y, a, g) { return (Date.UTC(y, a - 1, g) - Date.UTC(y, 0, 1)) / 86400000 + 1; }

  /** Yerel saat (Türkiye: UTC+3) için [yükseklik, azimut] radyan; azimut kuzeyden saat yönünde. */
  function gunesKonumu(y, ay, gun, saat, dk, sn, lat, lon, utcFark = 3) {
    const doy = yilinGunu(y, ay, gun);
    const saatUtc = saat + dk / 60 + sn / 3600 - utcFark;
    const g = 2 * Math.PI / 365 * (doy - 1 + (saatUtc - 12) / 24);
    const eq = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g)
      - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
    const dec = (0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g)
      + 0.000907 * Math.sin(2 * g) - 0.002697 * Math.cos(3 * g) + 0.00148 * Math.sin(3 * g));
    const gunesSaati = saatUtc + lon / 15 + eq / 60;
    const ha = 15 * (gunesSaati - 12) * RAD;
    const p = lat * RAD;
    const sinEl = Math.sin(p) * Math.sin(dec) + Math.cos(p) * Math.cos(dec) * Math.cos(ha);
    const el = Math.asin(Math.max(-1, Math.min(1, sinEl)));
    const T = 2 * Math.PI;
    let az = Math.atan2(-Math.sin(ha) * Math.cos(dec), Math.cos(p) * Math.sin(dec) - Math.sin(p) * Math.cos(dec) * Math.cos(ha));
    az = ((az % T) + T) % T;  // Python'un % işleci gibi: sonuç hep [0, 2π)
    return [el, az];
  }

  // ---------- ışın kaydırma adımları (golge.golge_maskesi'nin döngüsü)
  function pyRound(x) {  // Python round(): yarımlarda çift sayıya
    const f = Math.floor(x), d = x - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  /** Güneş yönünde denenecek piksel kaymaları ve eşikleri. hmax: rasterdaki en yüksek boy (m). */
  function adimlar(el, az, mp, hmax, W, H) {
    const dx = [], dy = [], esik = [];
    if (el < EN_DUSUK || hmax <= 0) return { dx, dy, esik };
    const tanEl = Math.tan(el), menzil = Math.min(hmax / tanEl, EN_UZUN_M);
    const sx = Math.sin(az), sy = -Math.cos(az);
    let px = null, py = null;
    for (let k = 1; k * mp <= menzil; k++) {
      const x = pyRound(sx * k), y = pyRound(sy * k);
      if (Math.abs(x) >= W || Math.abs(y) >= H) break;  // kayma haritadan büyük
      if (x !== px || y !== py) {
        px = x; py = y;
        dx.push(x); dy.push(y); esik.push(Math.fround(Math.hypot(x, y) * mp * tanEl));
      }
    }
    return { dx, dy, esik };
  }

  /** Raster: { idx: Uint8Array|Uint16Array (W·H palet indeksi), pal: Float32Array (boy, m), hmax } */
  function raster(idx, pal) {
    let hmax = 0; for (const v of pal) if (v > hmax) hmax = v;
    return { idx, pal, hmax };
  }

  /** Örnek noktaları gölgeler: golge[i] = 1 ise ornek[i] pikseli bu rasterın gölgesinde (ya da engelin üstünde). */
  function ornekGolgele(R, ornek, W, H, ad, golge) {
    const { idx, pal } = R, dx = ad.dx, dy = ad.dy, es = ad.esik, m = dx.length;
    for (let i = 0; i < ornek.length; i++) {
      if (golge[i]) continue;
      const p = ornek[i];
      if (pal[idx[p]] > 0) { golge[i] = 1; continue; }   // engelin kendi pikseli (golge_maskesi: yukseklik > 0)
      const y = (p / W) | 0, x = p - y * W;
      for (let j = 0; j < m; j++) {
        const nx = x + dx[j], ny = y + dy[j];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;   // Python dilimleri harita dışını atlar
        if (pal[idx[ny * W + nx]] > es[j]) { golge[i] = 1; break; }
      }
    }
    return golge;
  }

  /** Bina + (varsa) ağaç gölgesi, örnek noktalarında. */
  function ornekGolgesi(bina, agac, ornek, iz, el, az) {
    const golge = new Uint8Array(ornek.length);
    if (el < EN_DUSUK) return golge.fill(1);
    for (const R of agac ? [bina, agac] : [bina])
      ornekGolgele(R, ornek, iz.W, iz.H, adimlar(el, az, iz.mp, R.hmax, iz.W, iz.H), golge);
    return golge;
  }

  /** Kenar güneş oranları (graf.YolAgi.gunes_orani). mod "golge": iki kaldırımın gölgelisi (min), "gunes": güneşlisi (max). */
  function kenarOranlari(golge, baslangic, mod = "golge") {
    const G = baslangic.length, E = G / 2, f = new Float64Array(E);
    for (let e = 0; e < E; e++) {
      let t = [0, 0];
      for (let s = 0; s < 2; s++) {
        const a = baslangic[2 * e + s], b = 2 * e + s + 1 < G ? baslangic[2 * e + s + 1] : golge.length;
        let gunes = 0; for (let i = a; i < b; i++) gunes += 1 - golge[i];
        t[s] = b > a ? gunes / (b - a) : 0;  // boş grup olmaz (graf.py her tarafa en az 2 nokta koyar); yine de NaN üretme
      }
      f[e] = mod === "gunes" ? Math.max(t[0], t[1]) : Math.min(t[0], t[1]);
    }
    return f;
  }

  // ---------- harita gölge katmanı (yaklaşık: f×f blokta en yüksek engel, kaba ızgarada aynı kaydırma)
  function kabaBoy(bina, agac, W, H, f) {
    const w = Math.floor(W / f), h = Math.floor(H / f), b = new Float32Array(w * h);
    for (let y = 0; y < h * f; y++) for (let x = 0; x < w * f; x++) {
      const p = y * W + x, q = ((y / f) | 0) * w + ((x / f) | 0);
      const v = Math.max(bina.pal[bina.idx[p]], agac ? agac.pal[agac.idx[p]] : 0);
      if (v > b[q]) b[q] = v;
    }
    let hmax = 0; for (const v of b) if (v > hmax) hmax = v;
    return { b, w, h, f, hmax };
  }
  /** Döner: Uint8Array (w·h), 1 = zeminde gölge. */
  function katmanGolgesi(K, mp, el, az) {
    const { b, w, h } = K, g = new Uint8Array(w * h);
    if (el < EN_DUSUK) { for (let i = 0; i < g.length; i++) g[i] = b[i] <= 0 ? 1 : 0; return g; }  // gündüzle aynı ölçüt: yalnız tamamen zemin bloklar
    const ad = adimlar(el, az, mp * K.f, K.hmax, w, h);
    for (let j = 0; j < ad.dx.length; j++) {
      const dx = ad.dx[j], dy = ad.dy[j], es = ad.esik[j], o = dy * w + dx;
      for (let y = Math.max(-dy, 0); y < h - Math.max(dy, 0); y++) {
        let i = y * w + Math.max(-dx, 0);
        for (let x = Math.max(-dx, 0); x < w - Math.max(dx, 0); x++, i++) if (!g[i] && b[i + o] > es) g[i] = 1;
      }
    }
    for (let i = 0; i < g.length; i++) g[i] = g[i] && b[i] <= 0 ? 1 : 0;   // çatı/taç değil, zemin
    return g;
  }

  // ---------- graf ve Dijkstra (ikili yığın)
  function grafKur(N, U, V) {
    const E = U.length, derece = new Uint32Array(N + 1);
    for (let e = 0; e < E; e++) { derece[U[e] + 1]++; derece[V[e] + 1]++; }
    for (let i = 0; i < N; i++) derece[i + 1] += derece[i];
    const komsu = new Uint32Array(2 * E), kenar = new Uint32Array(2 * E), dol = derece.slice(0, N);
    for (let e = 0; e < E; e++) {
      komsu[dol[U[e]]] = V[e]; kenar[dol[U[e]]++] = e;
      komsu[dol[V[e]]] = U[e]; kenar[dol[V[e]]++] = e;
    }
    return { N, derece, komsu, kenar };
  }
  function dijkstra(G, kaynak, hedef, agirlik) {
    const { N, derece, komsu, kenar } = G;
    const dist = new Float64Array(N).fill(Infinity), once = new Int32Array(N).fill(-1), oncek = new Int32Array(N).fill(-1);
    const yig = [[0, kaynak]]; dist[kaynak] = 0;
    const it = a => { yig.push(a); let i = yig.length - 1;
      while (i > 0) { const p = (i - 1) >> 1; if (yig[p][0] <= yig[i][0]) break; [yig[p], yig[i]] = [yig[i], yig[p]]; i = p; } };
    const al = () => { const ust = yig[0], son = yig.pop();
      if (yig.length) { yig[0] = son; let i = 0;
        for (;;) { const l = 2 * i + 1, r = l + 1; let m = i;
          if (l < yig.length && yig[l][0] < yig[m][0]) m = l; if (r < yig.length && yig[r][0] < yig[m][0]) m = r;
          if (m === i) break; [yig[m], yig[i]] = [yig[i], yig[m]]; i = m; } }
      return ust; };
    while (yig.length) {
      const [d, x] = al(); if (d > dist[x]) continue; if (x === hedef) break;
      for (let k = derece[x]; k < derece[x + 1]; k++) {
        const y = komsu[k], e = kenar[k], nd = d + agirlik(e);
        if (nd < dist[y]) { dist[y] = nd; once[y] = x; oncek[y] = e; it([nd, y]); }
      }
    }
    if (!isFinite(dist[hedef])) return null;
    const yol = []; for (let x = hedef; x !== kaynak; x = once[x]) yol.push(oncek[x]);
    return yol.reverse();
  }

  const Motor = { EN_DUSUK, gunesKonumu, pyRound, adimlar, raster, ornekGolgele, ornekGolgesi, kenarOranlari,
                  kabaBoy, katmanGolgesi, grafKur, dijkstra };
  if (typeof module !== "undefined" && module.exports) module.exports = Motor; else kok.Motor = Motor;
})(typeof window !== "undefined" ? window : globalThis);
