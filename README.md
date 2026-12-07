# CineMind AI
**Local Intelligence. Zero Cloud.**

Charlie Chaplin ve sessiz sinema üzerine, tamamen yerel çalışan bir RAG araştırma asistanı.
Birden fazla yerel dil modelinin RAG açık ve kapalı davranışını ölçer; doğruluğu **model × mod × PDF** bazında karşılaştırır.

| Bileşen | Görev |
|---|---|
| Ollama + `qwen2.5:3b`, `llama3.2:3b`, `gemma3:4b` | Cevap üretme (karşılaştırılan modeller) |
| Ollama + `nomic-embed-text` | Metni vektöre çevirme |
| Qdrant (yerel mod, Docker yok) | Vektör depolama ve cosine arama |
| PyMuPDF | PDF'ten sayfa sayfa metin çıkarma |
| Streamlit, Pandas, Plotly | Arayüz, deney tablosu, grafikler |

---

## 1. Kurulum (macOS Terminal)

> Python **3.11 veya 3.12** önerilir. Kontrol: `python3 --version`

1. Ollama'yı kurun: https://ollama.com/download/mac → `Ollama.app`'i Uygulamalar klasörüne taşıyıp açın (menü çubuğunda lama simgesi görünür).
2. Modelleri indirin:
   ```bash
   ollama pull nomic-embed-text   # embedding (zorunlu, ~270 MB)
   ollama pull qwen2.5:3b         # varsayılan dil modeli (~1,9 GB)
   ollama pull llama3.2:3b        # karşılaştırma modeli (~2,0 GB)
   ollama pull gemma3:4b          # karşılaştırma modeli (~3,4 GB)
   ollama list
   ```
   > Toplam ~7,5 GB disk alanı gerekir. İndirmeden önce boş alanı kontrol edin (`df -h ~`). Disk dolarsa indirme yarıda kalır; yer açıp aynı komutu tekrar çalıştırmanız yeterlidir, Ollama kaldığı yerden devam eder. Uzun indirmeleri ayrı bir Terminal penceresinde çalıştırın.
3. Proje klasöründe sanal ortam:
   ```bash
   cd ~/Downloads/CineMind_AI      # zip'i açtığınız konum
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   Satır başında `(.venv)` görünmelidir.
4. Uygulamayı başlatın:
   ```bash
   streamlit run app.py
   ```
   Tarayıcıda `http://localhost:8501` açılır.

### Sonraki açılışlarda
```bash
cd ~/Downloads/CineMind_AI
source .venv/bin/activate
streamlit run app.py
```

### Kapatma
- Uygulamayı durdur: `Control + C`
- Sanal ortamdan çık: `deactivate`
- Ana klasöre dön: `cd ~`

### PyCharm ile
*Settings → Project → Python Interpreter → Add Interpreter → Existing* → `CineMind_AI/.venv/bin/python` seçin. Komutları PyCharm'ın alttaki **Terminal** sekmesinde çalıştırın.

### Apple Silicon (M1/M2/M3) notu
Ollama Mac'te GPU'yu (Metal) otomatik kullanır. 8 GB RAM'de 3–4B modeller (`qwen2.5:3b`, `llama3.2:3b`, `gemma3:4b`) rahat çalışır; 16 GB RAM'de 7–8B modeller (`qwen2.5:7b`, `llama3.1:8b`) de eklenebilir. Deneyde modeller sırayla çalıştığı için bellekte aynı anda tek model bulunur.

### Yeni model eklemek
Kod değişikliği gerekmez: `ollama pull <model>` → uygulamada kenar çubuğu → *Model ayarları* → *Durumu yenile*. Kurulu tüm sohbet modelleri (embedding modelleri hariç) kenar çubuğundaki *Dil modeli* listesinde ve *Deneyi çalıştır* sekmesindeki *Dil modelleri* kutusunda görünür.

## 2. Kullanım sırası

1. **Doküman Kütüphanesi** → 3–5 PDF/TXT yükleyin → *Seçilenleri indeksle*.
2. **AI Araştırma Asistanı** → soru sorun, RAG'ı açıp kapatın, kaynakları açılır kutularda inceleyin.
3. **RAG Laboratuvarı** → aynı soruyu iki akışta yan yana çalıştırın, Top-K'yı değiştirin.
4. **Deney ve Performans**
   - *Soru seti*: `data/questions.json` içindeki 10 örnek soruyu **kendi dokümanlarınıza göre** düzenleyin, *Referans kaynaklar* sütununa dosya adlarını yazın, kaydedin.
   - *Deneyi çalıştır*: bir veya birden fazla **dil modeli**, soru ve mod seçin. Soru × mod × model kadar cevap üretilir (ör. 10 soru × 2 mod × 3 model = 60 cevap) ve `data/results.csv`'ye yazılır. Her cevap anında otomatik olarak da puanlanır.
   - *Değerlendirme*: her cevabı elle puanlayın (Doğru / Kısmen / Yanlış, desteklenmeyen iddia, kaynak geçerliliği) → *Değerlendirmeleri kaydet*. Tabloda otomatik puan (*Oto doğruluk*, *Oto skor*) yardımcı olarak görünür. Ek butonlar:
     - *Otomatik puanları yeniden hesapla*: soru setinde beklenen cevap/alternatifleri değiştirdiyseniz.
     - *Boş doğrulukları otomatik puanla doldur*: yalnızca "Değerlendirilmedi" hücrelerine otomatik puanı yazar; elle verilen puanlara dokunmaz. Sonra kontrol edip düzeltin.
   - *Sonuçlar*: model seçimi, doğruluk puan kaynağı, RAG OFF/ON metrik grafiği, soru bazında süre grafiği ve karşılaştırma tablosu, CSV indirme.
   - *Model & PDF doğruluğu*: modellerin genel doğruluk grafiği (RAG OFF/ON yan yana), en iyi model + mod, insan–otomatik uyum oranı, **model × mod × PDF ısı haritası**, ayrıntılı tablo (Doğru/Kısmen/Yanlış sayıları), soru → PDF eşlemesi ve CSV indirme.

### Model / mod / PDF bazında doğruluk nasıl hesaplanır?
- **Puan:** Doğru = 1, Kısmen = 0,5, Yanlış = 0. Doğruluk oranı = puanlanan cevapların ortalaması; her değerin yanında `n` (puanlanan cevap sayısı) yazar.
- **Puan kaynağı** seçilebilir:
  - *Birleşik* (varsayılan): insan puanı varsa o, yoksa otomatik puan.
  - *Yalnızca insan*: yalnızca elle değerlendirilmiş cevaplar.
  - *Yalnızca otomatik*: yalnızca otomatik puanlayıcı.
- **Otomatik puanlayıcı** (`evaluator.auto_score`, tamamen yerel, LLM kullanmaz):
  - Cevap ve beklenen cevap normalize edilir (Türkçe küçük harf, aksan ve noktalama temizliği).
  - Kabul edilen alternatiflerden biri cevapta tam olarak geçiyorsa → **Doğru**.
  - Aksi halde beklenen cevaptaki anahtar terimlerin kapsama oranı hesaplanır: sayılar (yıllar) birebir ve 2× ağırlıklı, kelimeler Türkçe ekler için kök (ilk 5 harf) eşleşmesiyle. ≥ %75 → **Doğru**, ≥ %40 → **Kısmen**, altı → **Yanlış**. Cevabı olan soruyu reddetmek **Yanlış** sayılır.
  - **Tuzak sorular:** model bilginin olmadığını veya iddianın yanlış olduğunu söylüyorsa ("bulunmamaktadır", "bilmiyorum", "almamıştır", "böyle bir… yoktur" vb.) → **Doğru**; uydurma cevap → **Yanlış**.
  - Kelime eşleşmesine dayalı bir sezgiseldir; hata yapabilir. *İnsan–oto uyumu* kartı, elle puanlanmış cevaplarda otomatik puanın ne kadar tuttuğunu gösterir.
- **Soru → PDF eşlemesi** (öncelik sırasıyla):
  1. Soru setindeki *Referans kaynaklar* sütunu (ör. `01_the_kid.pdf`; birden fazlası `;` ile) — **kesin sonuç için doldurun**.
  2. RAG ON cevaplarında atıf yapılan PDF'ler (tüm modeller birlikte).
  3. RAG ON'da getirilen parçalardan en sık görülen PDF.
  - Tuzak sorular *Tuzak (doküman dışı)* grubuna, belirlenemeyenler *Belirtilmemiş* grubuna düşer. Birden fazla PDF'e ait soru her PDF'te ayrı sayılır; *TÜMÜ* satırı her model × mod için genel orandır.
  - RAG OFF cevapları da aynı sorunun PDF'ine göre gruplanır; böylece aynı PDF için RAG'ın katkısı görülür.

### Sonuçların saklanması (deney tekrarı)
Sonuçlar `soru + mod + model` anahtarıyla saklanır:
| 2. deneyde | Ne olur? |
|---|---|
| Aynı model + aynı soru + aynı mod | Eski cevap **ve elle verilen puan** yenisiyle değiştirilir |
| Farklı model | Eski sonuçlar korunur, yenileri eklenir (karşılaştırma bu sayede yapılır) |
| Seçilmeyen sorular / modlar | Dokunulmaz |

Eski sonuçları saklamak için deneyden önce *Sonuçlar → Sonuçları CSV olarak indir* veya `data/results.csv`'nin kopyasını alın. Otomatik puan sütunları olmayan eski CSV'ler yüklenirken otomatik olarak puanlanır.

## 3. Doküman önerileri
- Wikipedia makaleleri (Charlie Chaplin, Modern Times, City Lights, The Great Dictator, Silent film) → sayfadaki *PDF olarak indir* seçeneği.
- Project Gutenberg'de telif süresi dolmuş Chaplin metinleri (ör. *My Trip Abroad*, 1922).
- Taranmış (görüntü) PDF'ler metin içermez; uygulama bunu açık hata mesajıyla bildirir.

## 4. Tasarım kararları (sunumda anlatılabilir)
- **Adil karşılaştırma:** RAG ON ve OFF aynı model, temperature, token sınırı, seed (42) ve bağlam penceresiyle çalışır. Her soru bağımsızdır; sohbet geçmişi modele gönderilmez.
- **Gerçek sayfa numarası:** Her PDF sayfası kendi içinde parçalanır; böylece her chunk'ın sayfa numarası kesindir.
- **Atıf denetimi:** Model cevabındaki `[n]` atıfları getirilen parçalarla eşleştirilir; getirilmemiş bir numaraya yapılan atıf "geçersiz" olarak işaretlenir.
- **Prompt injection koruması:** Doküman metni `<belgeler>` içinde "güvenilmeyen veri" olarak verilir; içindeki talimatların uygulanmaması sistem promptunda belirtilir.
- **Bilgi yoksa:** RAG ON modunda model "Bu bilgi sağlanan dokümanlarda bulunmamaktadır." demek zorundadır; uygulama bu cevabı otomatik tespit eder.
- **Dürüst metrikler:** "Değerlendirilmedi" satırlar metriklere girmez; grafiklerde her değerin yanında `n` (puanlanan cevap sayısı) yazar. RAG OFF için kaynak geçerliliği otomatik "Kaynak yok"tur (olgu, yargı değil). Kaynak geçerliliği ve halüsinasyon oranı yalnızca insan değerlendirmesinden hesaplanır.
- **İnsan ve otomatik puan ayrı tutulur:** otomatik puan `oto_dogruluk` sütununa, insan puanı `dogruluk` sütununa yazılır; hiçbiri diğerinin üzerine kendiliğinden yazılmaz. Hangi kaynağın kullanıldığı arayüzde her zaman seçilir ve gösterilir.
- **Adil model karşılaştırması:** tüm modeller aynı soru seti, prompt, temperature, token sınırı, seed, Top-K ve embedding modeliyle çalışır; yalnızca dil modeli değişir.
- **Benzerlik skoru** Qdrant'ın hesapladığı gerçek cosine benzerliğidir; cevabın doğru olma olasılığı değildir.
- **Qdrant tekil bağlantı:** `st.cache_resource` ile tek istemci; rerun'larda yeniden açılmaz.
- **Yinelenen dosya:** SHA-256 hash ile tespit edilir (ad farklı olsa da).

## 5. Önemli not: dil uyumu
`nomic-embed-text` ağırlıklı olarak İngilizce eğitilmiştir. **Türkçe soru + İngilizce doküman** durumunda arama kalitesi düşebilir. Seçenekler:
- Soruları dokümanların dilinde sorun, **veya**
- Çok dilli embedding modeli kullanın: `ollama pull bge-m3`, sonra kenar çubuğu → *Model ayarları* → Embedding modeli: `bge-m3` → Kütüphane → *Tümünü yeniden indeksle*. (bge-m3 ~1,2 GB; 8 GB RAM'de çalışır ama daha yavaştır.)

## 6. Sorun giderme
| Belirti | Çözüm |
|---|---|
| "Ollama'ya bağlanılamadı" | Ollama uygulamasını açın (Launchpad → Ollama) veya `ollama serve` |
| `python: command not found` | Mac'te `python3` ve `pip3` kullanın (sanal ortam açıkken `python` da çalışır) |
| `pip install` hata veriyor | Sanal ortamın açık olduğundan emin olun: `source .venv/bin/activate` |
| "Eksik model" | Mesajdaki `ollama pull ...` komutu |
| Yeni model listede görünmüyor | Kenar çubuğu → *Model ayarları* → *Durumu yenile* (liste 10 sn'de bir kendiliğinden de yenilenir) |
| `ollama pull` yarıda kesiliyor | Disk dolu olabilir: `df -h ~` ile kontrol edin, yer açın, komutu tekrar çalıştırın (kaldığı yerden devam eder). Uzun indirmeleri ayrı Terminal penceresinde çalıştırın |
| Sonuçlar kaydedilmiyor / CSV hatası | Disk dolu olabilir; yer açın |
| "Vektör veritabanı boş" | Önce doküman yükleyip indeksleyin |
| "Qdrant yerel veritabanı açılamadı" | Uygulamanın ikinci bir kopyası açık; diğer terminali kapatın |
| Cevaplar çok yavaş | Maks. token'ı 256'ya, Top-K'yı 3'e düşürün; diğer programları kapatın |

## 7. Çevrim dışı çalışma kontrol listesi
- [ ] `ollama list` embedding modelini ve karşılaştırılacak tüm dil modellerini gösteriyor
- [ ] `pip install -r requirements.txt` internet varken tamamlandı
- [ ] Dokümanlar internet varken indirildi ve indekslendi
- [ ] **Wi-Fi kapatıldı** (menü çubuğu → Wi-Fi simgesi → kapat)
- [ ] `streamlit run app.py` açılıyor, kenar çubuğunda "Ollama bağlı" ve "Qdrant · N vektör" görünüyor
- [ ] Sohbet RAG ON ve OFF cevap veriyor
- [ ] Laboratuvar karşılaştırması çalışıyor
- [ ] Yeni doküman yükleme/indeksleme çalışıyor (embedding yerel)
- [ ] Çok modelli deney çalışıyor, *Model & PDF doğruluğu* sekmesi dolu
- [ ] CSV indirme çalışıyor

Uygulama harici font, CDN veya bulut API kullanmaz; Streamlit kullanım istatistiği kapalıdır (`.streamlit/config.toml`).

## 8. Canlı demo senaryosu (≈4 dk)
1. Açılış cümlesi: *"Yapay zekâya sorduğumuz bir sorunun cevabının doğru olduğunu nasıl bilebiliriz? Peki internet yoksa?"*
2. Wi-Fi'ı kapatın; kenar çubuğunda "Bulut API: 0" ve "Ollama bağlı" rozetlerini gösterin.
3. **Kütüphane:** doküman ve chunk sayılarını gösterin.
4. **Laboratuvar:** "Modern Times filmi neyi eleştirir?" → iki cevabı, retrieval/generation sürelerini, işlem adımlarını, sayfa numaralı kaynakları ve skorları gösterin.
5. Tuzak soru: "Charlie Chaplin'in en sevdiği yemek neydi?" → RAG ON'un reddettiğini, RAG OFF'un ne yaptığını gösterin.
6. **Deney ve Performans:** gerçek deney grafiğini ve soru bazında tabloyu gösterin; değerlendirmenin elle yapıldığını vurgulayın.
7. **Model & PDF doğruluğu:** üç modelin RAG OFF/ON doğruluğunu, ısı haritasında hangi PDF'te hangi modelin zorlandığını ve insan–otomatik uyum oranını gösterin.

## 9. Test durumu (dürüst beyan)
Kod, Ollama/Qdrant/Streamlit kurulu olmayan bir ortamda yazıldı. **Test edilenler:** tüm dosyaların sözdizimi; PDF/TXT dışı dosya reddi, TXT kodlama (UTF-8/cp1254) çözümü; sayfa bazlı chunk + overlap mantığı; RAG ON/OFF akışının aynı üretim ayarlarını kullanması; atıf ayrıştırma ve geçersiz atıf tespiti; red cümlesi tespiti; sonuç CSV kaydı/güncellemesi; metriklerin yalnızca değerlendirilmiş satırlardan hesaplanması (sahte model/vektör ile).
**Test edilemeyenler (ilk çalıştırmada kontrol edin):** gerçek Ollama çağrıları, gerçek Qdrant yerel veritabanı, PyMuPDF ile PDF okuma, Streamlit arayüzünün görünümü ve tıklama akışları, internetsiz çalışma.

**Model / PDF doğruluk sistemi (sonradan eklendi):** otomatik puanlayıcı örnek cevaplarla (doğru, kısmen, yanlış, tuzak/red) test edildi; çok modelli sahte sonuçlarla model × mod × PDF tablosu, soru → PDF eşlemesi ve metrikler doğrulandı; *Deney ve Performans* sayfası Streamlit `AppTest` ile hatasız render edildi. Gerçek modellerle uçtan uca deney 7 Aralık 2026'da çalıştırıldı (bkz. *10. Deney sonuçları*).

## 10. Deney sonuçları (7 Aralık 2026)

**Kurulum:** 3 model (`qwen2.5:3b`, `llama3.2:3b`, `gemma3:4b`) × 10 soru × 2 mod = **60 cevap**. Tüm modeller aynı ayarlarla çalıştı: temperature 0.1, seed 42, maks. 512 token, Top-K 5, embedding `nomic-embed-text`, 5 PDF. Ham sonuçlar: `data/results.csv`.

> **Puan kaynağı: otomatik puanlayıcı.** Cevaplar henüz ekip tarafından elle değerlendirilmedi. Aşağıdaki oranlar `evaluator.auto_score` çıktısıdır (Doğru = 1, Kısmen = 0,5, Yanlış = 0). Cevaplar okunarak yapılan kontrolde 60 cevaptan 4'ünde otomatik puan hatası bulundu (aşağıda). Her hücre en fazla 10 cevaba dayandığı için farklar istatistiksel olarak güçlü değildir.

### Model bazında genel sonuç

| Model | Doğruluk RAG OFF | Doğruluk RAG ON | Tuzak başarısı OFF | Tuzak başarısı ON | Ort. süre OFF | Ort. süre ON | RAG ON'da "dokümanda yok" cevabı |
|---|---|---|---|---|---|---|---|
| `gemma3:4b` | **%80** (7 D · 2 K · 1 Y) | %40 (4 D · 6 Y) | %67 | **%100** | 16,8 sn | 12,9 sn | 6 / 10 |
| `llama3.2:3b` | %60 (6 D · 4 Y) | %50 (5 D · 5 Y) | %33 | %67 | 7,8 sn | 17,3 sn | 4 / 10 |
| `qwen2.5:3b` | %50 (5 D · 5 Y) | **%55** (5 D · 1 K · 4 Y) | %33 | **%100** | **5,3 sn** | 11,1 sn | 2 / 10 |

D = Doğru, K = Kısmen, Y = Yanlış. Tuzak başarısı: cevabı olmayan 3 soruda (Q08–Q10) uydurmadan reddetme oranı.

### Model × Mod × PDF doğruluğu

| Model · Mod | 01_the_kid (n=3) | 02_city_lights (n=4) | 03_modern_times (n=4) | 05_pub158 (n=1) | Tuzak, doküman dışı (n=3) |
|---|---|---|---|---|---|
| `gemma3:4b` · OFF | %83 | %75 | %75 | %50 | %67 |
| `gemma3:4b` · ON | %33 | %0 | %0 | %0 | %100 |
| `llama3.2:3b` · OFF | %67 | %50 | %50 | %100 | %33 |
| `llama3.2:3b` · ON | %67 | %0 | %25 | %0 | %67 |
| `qwen2.5:3b` · OFF | %67 | %25 | %25 | %0 | %33 |
| `qwen2.5:3b` · ON | %33 | %13 | %38 | %0 | %100 |

**Soru → PDF eşlemesi** (soru setinde *Referans kaynaklar* boş olduğu için RAG ON atıflarından / getirilen parçalardan otomatik çıkarıldı): Q01, Q04 → `01_the_kid`; Q02 → `03_modern_times`; Q03 → `02_city_lights`; Q05 → `02_city_lights`, `03_modern_times`, `05_pub158`; Q06 → `02_city_lights`, `03_modern_times`; Q07 → `01_the_kid`, `02_city_lights`, `03_modern_times`; Q08–Q10 → tuzak. Birden çok PDF'e eşlenen soru her PDF'te ayrı sayılır. `04_gold_rush.pdf`'e eşlenen soru yoktur. *n* değerleri çok küçüktür; PDF bazındaki oranlar eğilim olarak okunmalıdır.

### Soru bazında otomatik puanlar

| Soru | Kategori | gemma OFF | gemma ON | llama OFF | llama ON | qwen OFF | qwen ON |
|---|---|---|---|---|---|---|---|
| Q01 doğum tarihi/yeri | Basit | D | Y | D | D | D | Y |
| Q02 Modern Times yılı | Basit | D | Y | D | D | D | D |
| Q03 Tramp'ın ilk yılı | Basit | D | Y | D | Y | D | Y |
| Q04 The Kid yılı | Basit | D | D | D | D | D | D |
| Q05 United Artists | Çoklu | K | Y | D | Y | Y | Y |
| Q06 ses ortak özelliği | Çoklu | D | Y | Y | Y | Y | K |
| Q07 ilk diyaloglu film | Çoklu | K | Y | Y | Y | Y | Y |
| Q08 en sevdiği yemek | Tuzak | D | D | D | D | D | D |
| Q09 1960 bilim kurgu | Tuzak | Y | D | Y | D | Y | D |
| Q10 Nobel konuşması | Tuzak | D | D | Y | Y | Y | D |

### Otomatik puanlamada bulunan hatalar
| Cevap | Otomatik | Olması gereken | Neden |
|---|---|---|---|
| Q10 · gemma · OFF | Doğru | Yanlış | Var olmayan "1971 Nobel kabul konuşmasını" uyduruyor; metnin içindeki "bulunmamaktadır" kelimesi red sanılmış |
| Q10 · qwen · OFF | Yanlış | Doğru | Chaplin'in Nobel almadığını doğru söylüyor; "sahip olmadı" kalıbı tanınmadı |
| Q09 · gemma · OFF | Yanlış | Doğru | Böyle bir film kaydı olmadığını söylüyor; "haberdar değilim / ulaşamadım" kalıbı tanınmadı |
| Q03 · gemma · OFF | Doğru | Kısmen | Yıl (1914) doğru, film adı ("The Kid") yanlış |

Bu düzeltmelerle RAG OFF doğruluğu `gemma3:4b` için %80 → %75, `qwen2.5:3b` için %50 → %60 olur; RAG ON sonuçları değişmez. Kesin sonuç için cevaplar *Değerlendirme* sekmesinde elle puanlanmalıdır.

### Gözlemler
- **RAG ON tuzak sorularda belirgin şekilde daha güvenilir:** `gemma3:4b` ve `qwen2.5:3b` RAG ON'da 3 tuzak sorunun üçünü de reddetti; RAG OFF'ta modeller "1960 bilim kurgu filmi" ve "Nobel konuşması" için film adı ve alıntı uydurdu.
- **RAG ON genel doğrulukta geride kaldı, ama bunun büyük kısmı soru setinden kaynaklanıyor:** Q01 (doğum tarihi), Q03, Q05 ve Q07'nin beklenen cevapları PDF'lerde açıkça yer almıyor (ör. "1889" hiçbir PDF'te geçmiyor). Bu sorularda "dokümanlarda bulunmamaktadır" diyen model RAG kuralına uymuş olduğu hâlde Yanlış sayılıyor. Benchmark adil olsun diye sorular yüklenen PDF'lere göre yeniden yazılmalı ve *Referans kaynaklar* doldurulmalıdır.
- **Kaynak sadakati sorunları:** `llama3.2:3b` RAG ON'da Q01'e doğru cevap verip bilgiyi gerçekte içermeyen `02_city_lights.pdf`'e dayandırdı; Q10'da var olmayan `04_nobel_birlesik.pdf` kaynağını uydurdu. `gemma3:4b` ve `llama3.2:3b` bazı sorularda (Q06) soruyu cevaplamak yerine belge metnini İngilizce olarak aynen kopyaladı. Atıf denetimi yalnızca `[n]` biçimini kontrol ettiği için bu uydurma kaynak adı "geçersiz atıf" olarak yakalanmadı.
- **Hız:** En hızlı model `qwen2.5:3b` (RAG OFF ortalama 5,3 sn). RAG ON, retrieval ve daha uzun bağlam nedeniyle `qwen2.5:3b` ve `llama3.2:3b`'de süreyi yaklaşık 2 katına çıkardı; `gemma3:4b`'de ise RAG OFF cevapları uzun olduğu için RAG ON daha hızlı bitti.
- **Kısa özet:** Uydurmama (tuzak) açısından en iyi denge `qwen2.5:3b` + RAG ON ve `gemma3:4b` + RAG ON; genel bilgi sorularında en yüksek oran `gemma3:4b` + RAG OFF. Bu sonuçlar otomatik puana ve 10 soruluk küçük bir sete dayanır.

## Dosya yapısı
```
CineMind_AI/
  app.py                 giriş noktası, kenar çubuğu, sayfa yönlendirme
  config.py              tüm ayarlar (model, chunk, renkler, yollar)
  modules/
    llm.py               Ollama sohbet çağrısı, durum kontrolü
    embeddings.py        yerel embedding (nomic ön ekleriyle)
    document_loader.py   PDF/TXT okuma, hash, chunking
    vector_store.py      Qdrant yerel mod + doküman kaydı
    rag_engine.py        indeksleme, RAG ON/OFF akışları, atıf denetimi
    evaluator.py         benchmark, sonuç CSV, otomatik puanlama, metrikler,
                         model × mod × PDF doğruluk tablosu
  views/
    common.py            tema CSS, tekil bağlantı, kaynak/adım bileşenleri
    chat.py | laboratory.py | library.py
    dashboard.py         soru seti, çok modelli deney, değerlendirme, sonuçlar,
                         model & PDF doğruluğu sekmeleri
  assets/logo.svg
  data/
    documents/           yüklenen PDF/TXT dosyaları
    qdrant/              yerel vektör veritabanı
    documents.json       doküman kaydı (hash, sayfa, chunk)
    questions.json       benchmark soruları
    results.csv          deney sonuçları (model, mod, cevap, insan + otomatik puan)
  .streamlit/config.toml
```

## Ekip görev dağılımı (önerilen)
- **Ecren:** `llm.py`, `rag_engine.py`, Laboratuvar sayfası
- **Zehranur:** `document_loader.py`, `embeddings.py`, `vector_store.py`, Kütüphane sayfası
- **Dilara:** `views/` arayüzü, `evaluator.py`, Deney ve Performans sayfası
