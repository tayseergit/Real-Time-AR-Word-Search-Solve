# AR Word Search

المشروع ينفّذ تطبيق الواقع المعزز لحل ألغاز الكلمات (Word Search) بخوارزميات الرؤية الحاسوبية الكلاسيكية فقط (`Python` + `OpenCV` + `NumPy`) عبر المراحل الأساسية `T1`–`T5` بالإضافة إلى المهمة الاختيارية `T6` (إعادة بناء الخوارزميات الأساسية من الصفر بـ `NumPy` فقط).

## الإعداد والتشغيل

افتح Anaconda Prompt داخل مجلد المشروع وفعّل البيئة:

```bat
conda activate opencv_test
python -m ar_wordsearch --source 0 --level t1
```

القيمة `0` تعني كاميرا اللابتوب. يمكن تجربة `--source 1` إذا كانت الكاميرا متصلة برقم آخر. يقبل `--source` أيضًا مسار ملف فيديو أو مجلد صور. يطلب التطبيق دقة كاميرا `1280×720` ويحافظ عليها كاملة افتراضيًا (يمكن تمرير `--square` لقصها إلى مربع من الوسط اختياريًا). الدقة الفعلية تعتمد على ما تعيده الكاميرا.

في PowerShell، إذا لم يعمل أمر `conda`، استخدم مفسّر البيئة مباشرة من مجلد المشروع:

```powershell
& "C:\Users\LENOVO\miniconda3\envs\opencv_test\python.exe" -m ar_wordsearch --source 0 --level t1
```

المفاتيح أثناء تشغيل الكاميرا:

- `p` للإيقاف المؤقت أو الاستئناف.
- `s` لحفظ صورة الكاميرا الأصلية في `snapshots/`.
- `q` للخروج.

## ضبط T1 مباشرة على الكاميرا

```bat
python -m ar_wordsearch --source 0 --level t1 --debug
```

يضيف `--debug` نافذة شرائط للتحكم بعرض النسخة المصغّرة، ونوع المرشح وحجم نواته، وقيمة Bilateral sigma، وطريقة العتبة. يمكن ضبط `Block size` و`C` عند اختيار Adaptive. يتغيّر عرض `Binary` فور تحريك الشرائط. عند الضغط على `s` في هذا الوضع تُحفظ الصورة الأصلية والنتيجة الثنائية وملف JSON بإعدادات المعالجة في `snapshots/`.

لبدء الكاميرا بإعدادات آخر **مقارنة يدوية محفوظة** في `results/t1/`:

```bat
python -m ar_wordsearch --source 0 --level t1 --debug --resume-last
```

يقرأ `--resume-last` أحدث ملف JSON للمقارنة، ويضبط الشرائط على قيمه. ملف `comparison.csv` لا يُستخدم لاستعادة الإعدادات. الضجيج وطمس الحركة في أداة المقارنة تأثيران مصطنعان للتجارب، ولا يُطبَّقان على بث الكاميرا.

## المقارنة اليدوية على الصور المحفوظة

```bat
python -m ar_wordsearch.experiments --source snapshots
```

تعرض النافذة الصورة الأصلية، ونسختها بعد إضافة الضجيج أو طمس الحركة، وصورتها بعد المرشح، ونتيجة العتبة. شرائط التحكم تشمل Gaussian وMedian وBilateral، وحجم النواة، وBilateral sigma، وAdaptive وOtsu، وقوة الضجيج، وطول طمس الحركة وزاويته. يمكن تعديل القيم على الصورة نفسها لرؤية الفرق مباشرة.

- `n` للانتقال إلى الصورة التالية و`b` للعودة إلى السابقة.
- `s` لحفظ الصورة بعد المرشح والنتيجة الثنائية وملف JSON للقياسات والإعدادات في `results/t1/`.
- `q` للخروج.

قيمة `PSNR` تقارن الصورة الرمادية بعد المرشح بصورة اللقطة الأصلية قبل إضافة التشويش المصطنع. `filter_ms` هو زمن المرشح وحده، و`processing_ms` هو زمن المرشح والعتبة معًا. لا تقيس هذه الأرقام دقة قراءة الحروف، لأن قارئ الحروف لم يُنفّذ بعد.

## مقارنة جميع اللقطات دفعة واحدة

```bat
python -m ar_wordsearch.experiments --source data --batch --output results/t1
```

يطبّق هذا الأمر المرشحات الثلاثة (`Gaussian`, `Median`, `Bilateral`) والعتبتين (`Adaptive`, `Otsu`) على كل صورة في أربع حالات: الأصلية، الضجيج المصطنع، طمس الحركة المصطنع، والإضاءة غير المتجانسة. يقيس `PSNR` ووسيط الزمن وأثر كل مرشح/عتبة على كشف الشبكة ودقة قراءة الحروف (`OCR`) وعدد الكلمات المكتشفة، وينفّذ `sweep` لطول طمس الحركة (`1..17 px`)، ويحفظ `results/t1/comparison.csv` و`results/t1/summary.json` وصورة المقارنة `results/t1/otsu_vs_adaptive_uneven.png`. القيم الافتراضية هي `--noise-sigma 20` و`--motion-length 9` و`--motion-angle 0`، ويمكن تغييرها في الأمر (وكذلك تمرير `--source snapshots` بعد التقاط لقطات الكاميرا الحية).

لاختبار T1 على كاميرا حية، ضع الورقة في وسط المربع وجرّب مسافات ودورانات وإضاءات مختلفة. راقب وضوح الحروف في `Binary` وFPS على الفيديو، واحفظ لقطات تمثل الحالات التي تريد مراجعتها. خيار `--level` يقبل `t1` و`t2` و`t3` و`t4` و`t5` (الافتراضي الآن هو `t5` للتطبيق المتكامل).

## تشغيل مرحلة T2 (كشف الشبكة والتحويل المنظوري)

```bat
python -m ar_wordsearch --source 0 --level t2
```

أو على مجلد الصور/الأمثلة:

```bat
python -m ar_wordsearch --source data --level t2
```

تعرض T2 الزوايا الأربع المرتّبة (`1:TL` إلى `4:BL`) ومراكز الخلايا على الفيديو الأصلي، وتفتح نافذة `Warped Grid` للشبكة المستقيمة بخلايا مربعة، وتعرض `No grid detected` عند عدم وجود شبكة صالحة.

لتشغيل تقييم T2 (الدوران، الإمالة، الخطوط الداخلية، الرفض) وحفظه في `results/t2/`:

```bat
python -m ar_wordsearch.eval_t2 --tests-dir "C:\Users\Pro\Desktop\Tests" --output results/t2
```

لتشغيل اختبارات الوحدة (Unit Tests) لجميع المراحل `T1`–`T6`:

```bat
python -m unittest discover -s tests -v
```

## تشغيل مرحلة T3 (قراءة الحروف ومحرك البحث)

```bat
python -m ar_wordsearch --source data --words data/words.txt --level t3
```

أو على الكاميرا الحية:

```bat
python -m ar_wordsearch --source 0 --words data/words.txt --level t3
```

تقرأ T3 كل خلية باستعمال `Connected Components` و`Template Matching` (4 خطوط OpenCV مع ميزات هندسية ثانوية مثل عدد الثقوب ونسبة الأبعاد والتناظر)، وتعيد أفضل 3 مرشحين لكل خلية، وتختار اتجاه الشبكة من الدورانات الأربعة بناءً على عدد الكلمات المكتشفة في الاتجاهات الثمانية (بحث دقيق ثم بحث متسامح للخلايا منخفضة الثقة).

لتشغيل تقييم T3 وتوليد `Confusion Matrix` وتحليل الأخطاء في `results/t3/`:

```bat
python -m ar_wordsearch.eval_t3
```

ولتقييم نحو 10 لقطات حية محفوظة من الكاميرا في `snapshots/`:

```bat
python -m ar_wordsearch.eval_t3 --snapshots snapshots --words words.txt
```

## تشغيل مرحلة T4 (التتبّع والمتانة)

```bat
python -m ar_wordsearch --source 0 --words data/words.txt --level t4
```

أو على مجلد الصور/الأمثلة:

```bat
python -m ar_wordsearch --source data --words data/words.txt --level t4
```

تنظّم T4 عمل النظام في خمس حالات صريحة تُعرض على الشاشة (`SEARCH → LOCK → READ → TRACK → LOST`)، وتتبع الورقة باستعمال `Lucas-Kanade Optical Flow + RANSAC Homography` دون إعادة الكشف الكامل أو القراءة في كل إطار (مع التصويت الزمني، ورفض `Motion Blur`، وتطبيع الإضاءة بـ `Background Normalization + CLAHE`، وتحمّل `Occlusion` حتى 25%+، وكشف استبدال الورقة). اضغط `r` لإعادة تعيين التتبّع يدوياً إلى `SEARCH`.

لتشغيل تجارب وقياسات T4 وحفظها في `results/t4/`:

```bat
python -m ar_wordsearch.eval_t4
```

## تشغيل التطبيق المتكامل T5 (الواقع المعزز النهائي)

```bat
python -m ar_wordsearch --source 0 --words words.txt
```

أو على مجلد الصور/الأمثلة أو ملف فيديو:

```bat
python -m ar_wordsearch --source data --words data/words.txt
```

الخيارات والمفاتيح في الوضع النهائي (`--level t5` هو الافتراضي):

- `--mirror` لعكس صورة الكاميرا أفقياً عند استخدام كاميرات ويب تعكس الصورة.
- `--square` لقص إطار الكاميرا إلى مربع مركزي (معطّل افتراضيًا للحفاظ على `1280×720`).
- `--debug` لإظهار النوافذ التشخيصية (`Binary` و`Warped Grid`) وتفاصيل التتبّع وشرائط ضبط T1.
- `d` لتبديل وضع الـ Debug أثناء التشغيل.
- `r` لإعادة تعيين التتبّع ومنعّم الـ Pose إلى `SEARCH`.
- `p` للإيقاف المؤقت، `s` لحفظ لقطة، `q` للخروج.

لتشغيل تقييم T5 وحفظ النتائج وصور العرض التوضيحية في `results/t5/`:

```bat
python -m ar_wordsearch.eval_t5
```

## المهمة الاختيارية T6 (الخوارزميات الأساسية من الصفر بـ NumPy فقط)

تقع وحدات T6 المعزولة داخل `ar_wordsearch/from_scratch/` دون أي استدعاء لـ `OpenCV` أو `SciPy` أو مكتبات تعلم الآلة:

- `homography.py`: `Hartley Coordinate Normalization` + `DLT (SVD)` + `RANSAC`.
- `warp.py`: `Inverse Perspective Warping` مع `Bilinear Interpolation` باستخدام `NumPy Vectorization` دون أي حلقات على البكسلات.
- `template_matching.py`: `NCC` (`ccoeff_normed` و`ccorr_normed`) بالإضافة إلى `SSD` للمقارنة تحت تغيّر الإضاءة.
- `morphology.py`: `Erosion` و`Dilation` و`Opening` و`Closing` و`Connected Components Labeling` (4- و8-connectivity) مع الإحصاءات ومراكز الكتل.

لتشغيل تقييم T6 ومقارنته مع `OpenCV` على الألغاز الكلاسيكية:

```bat
python -m ar_wordsearch.eval_t6 --tests-dir "C:\Users\Pro\Desktop\Tests" --output results/t6
```

الأجوبة النظرية القصيرة للمناقشة الفردية موجودة في `T6_THEORY.md`.

## المهمة الإضافية B1 (دعم الحروف العربية)

تدعم `B1` ألغاز الحروف العربية المنفصلة (`28` حرفًا) وملفات الكلمات `UTF-8` بقراءة من اليمين إلى اليسار مع البحث في الاتجاهات الثمانية، وتستخدم `Pillow` للرسم فقط (كما سمح الأستاذ) مع تصنيف كلاسيكي من خطوتين (فصل جسم الحرف عن النقاط بـ `Connected Components` ثم مطابقة الجسم بـ `Template Matching` وحسم الحرف من عدد النقاط وموضعها):

```bat
python -m ar_wordsearch --source data/arabic --words data/arabic/words_ar.txt --lang ar
```

أو على الكاميرا الحية (يُكتشف `--lang auto` تلقائيًا من ملف الكلمات):

```bat
python -m ar_wordsearch --source 0 --words data/arabic/words_ar.txt
```

لتوليد/تقييم بيانات `B1` ومصفوفة الالتباس (`28×28`) وتحليل فقدان النقاط ومخطط الفصل في `results/b1/`:

```bat
python -m ar_wordsearch.eval_b1 --output results/b1
```

## المهمة الإضافية B2 (الكلمات المنعطفة بأسلوب وصلة / Free-Path)

تعمّم `B2` محرك البحث والرسم لدعم الكلمات المنعطفة بين الخلايا الثماني المجاورة دون إعادة استخدام أي خلية باستعمال `Trie + Backtracking`، مع عرض مسار واحد لكل كلمة ورسم `Polyline` مع أسهم اتجاه ورقمي البداية والنهاية (`1` و`N`) وإسقاطه على الورقة بالواقع المعزز، ودعم التنقل بين المسارات البديلة بالمفتاح `n`:

```bat
python -m ar_wordsearch --source data/wasla --words data/wasla/words_wasla_10x10.txt --mode wasla
```

أو على الكاميرا الحية:

```bat
python -m ar_wordsearch --source 0 --words data/wasla/words_wasla_10x10.txt --mode wasla
```

لتشغيل تقييم `B2` (زمن البحث على `16×16` وعشر كلمات، والتدوير الرباعي، وتجارب الأوراق المنعطفة) وحفظ النتائج والصور في `results/b2/`:

```bat
python -m ar_wordsearch.eval_b2 --tests-dir "C:\Users\Pro\Desktop\Tests" --output results/b2
```

