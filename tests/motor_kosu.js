// tests/test_golge.py için yardımcı: demo/motor.js'i Node'da demo verisiyle çalıştırır.
// Girdi (stdin, JSON): { veri: "demo/veri", bolge, istekler: [{ kaynak, tarih: "YYYY-MM-DD", saat: "HH:MM" }] }
// Çıktı (stdout, JSON): her istek için { el, az, f: [kenar güneş oranları (gölge modu)], fg: [güneş modu] }
"use strict";
const fs = require("fs"), path = require("path"), zlib = require("zlib");
const Motor = require(path.join(__dirname, "..", "demo", "motor.js"));

const girdi = JSON.parse(fs.readFileSync(0, "utf8"));
const kok = path.resolve(girdi.veri);
const jsonOku = (dosya, bas) => { const t = fs.readFileSync(dosya, "utf8"); return JSON.parse(t.slice(t.indexOf(bas) + bas.length).replace(/;\s*$/, "")); };
const V = jsonOku(path.join(kok, `${girdi.bolge}.js`), "window.VERI = ");
const iz = V.izgara;
const ac = s => new Uint8Array(zlib.inflateSync(Buffer.from(s, "base64")));
const u32 = b => new Uint32Array(b.buffer, b.byteOffset, b.byteLength / 4);
const ornek = u32(ac(iz.ornek)), baslangic = u32(ac(iz.baslangic));
const rasterOku = (dosya, ad) => {
  const k = jsonOku(path.join(kok, "..", dosya), `[${JSON.stringify(ad)}] = `);
  const ham = ac(k.veri), pb = Buffer.from(k.pal, "base64");
  const idx = k.tip === "u8" ? ham : new Uint16Array(ham.buffer, ham.byteOffset, ham.byteLength / 2);
  return Motor.raster(idx, new Float32Array(pb.buffer.slice(pb.byteOffset, pb.byteOffset + pb.byteLength)));
};
const bina = rasterOku(iz.bina, "bina"), agaclar = {};
const sonuc = girdi.istekler.map(r => {
  const kd = V.kaynaklar.find(k => k.ad === r.kaynak);
  if (!kd) throw new Error("kaynak yok: " + r.kaynak);
  if (kd.raster && !agaclar[r.kaynak]) agaclar[r.kaynak] = rasterOku(kd.raster, r.kaynak);
  const [y, a, g] = r.tarih.split("-").map(Number), [sa, dk] = r.saat.split(":").map(Number);
  const [el, az] = Motor.gunesKonumu(y, a, g, sa, dk, 0, iz.lat, iz.lon);
  const golge = Motor.ornekGolgesi(bina, kd.raster ? agaclar[r.kaynak] : null, ornek, iz, el, az);
  return { el, az, f: Array.from(Motor.kenarOranlari(golge, baslangic, "golge")),
           fg: Array.from(Motor.kenarOranlari(golge, baslangic, "gunes")) };
});
process.stdout.write(JSON.stringify(sonuc));
