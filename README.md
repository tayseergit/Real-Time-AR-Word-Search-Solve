# Real-Time AR Word Search Solver

تطبيق واقع معزز لحل ألغاز الكلمات (Word Search) بخوارزميات الرؤية الحاسوبية الكلاسيكية فقط (`Python` + `OpenCV` + `NumPy`) دون أي تعلم آلي أو OCR جاهز. `Pillow` تُستخدم فقط لرسم قوالب ونصوص الحروف العربية.

## التثبيت والتشغيل

يتطلب `Python 3.10+`:

```powershell
python -m pip install -r requirements.txt
python -m ar_wordsearch --source 0 --words words.txt
```

- `--source`: رقم كاميرا (`0`, `1`)، بث `http`/`rtsp`، ملف فيديو، صورة، أو مجلد صور.
- `--words`: ملف الكلمات (`.txt`).
- `--level`: `t1`–`t5` (الافتراضي `t5`).
- `--lang`: `auto` | `en` | `ar` (الافتراضي `auto`).
- `--mode`: `classic` | `wasla` (الافتراضي `classic`).
- `--backend`: `auto` | `dshow` | `msmf` | `any` (الافتراضي `auto`).
- `--max-width`: أكبر بُعد لبث الكاميرا (الافتراضي `1280`).
- خيارات إضافية: `--mirror`، `--square`، `--debug`، `--resume-last`.

**أزرار التحكم:** `p` إيقاف/استئناف | `s` حفظ لقطة | `r` إعادة التتبّع | `d` تبديل Debug | `n` تبديل المسار (في `wasla`) | `q` خروج.

## المراحل

- **T1 (المعالجة المسبقة):** سحب الفريمات، تصغير، ترشيح (`Gaussian`/`Median`/`Bilateral`)، وعتبة (`Adaptive`/`Otsu`).
- **T2 (كشف الشبكة):** كشف الزوايا الأربع وتعديل المنظور إلى شبكة مستقيمة.
- **T3 (OCR والبحث):** مطابقة قوالب + ميزات هندسية، وبحث في 8 اتجاهات مع اختيار الدوران.
- **T4 (التتبّع والمتانة):** 5 حالات (`SEARCH → LOCK → READ → TRACK → LOST`) عبر `Lucas-Kanade + RANSAC` مع تحمّل الإضاءة والـ occlusion.
- **T5 (الواقع المعزز):** تنعيم الحركة وإسقاط الحل مع قناع إخفاء (occlusion mask).
- **T6 (من الصفر — `NumPy` فقط):** `ar_wordsearch/from_scratch/` (Homography، Warp، ZNCC/SSD، Morphology & Connected Components).
- **B1 (العربية):** قراءة الحروف العربية المنفصلة (28 حرفًا) بفصل جسم الحرف عن النقاط ودعم RTL.
- **B2 (وصلة / Free-Path):** بحث متعرّج في 8 اتجاهات عبر `Trie + Backtracking` ورسم polyline.

## أمثلة تشغيل 

```powershell
# عربي
python -m ar_wordsearch --source data/arabic --words data/arabic/words_ar.txt --lang ar

# وصلة 
python -m ar_wordsearch --source data/wasla --words data/wasla/words_wasla_10x10.txt --mode wasla

```
