# التدريب الحقيقي للصوت في VoxForge Studio

## لماذا الناتج السابق كان طنيناً؟

الخادم المنشور على Render يعمل بـ **CPU فقط**، والدوال القديمة في
`backend/models/pipeline/trainer.py` و `synthesizer.py` كانت **محاكاة تعليمية**:

- `trainer.py` يحسب منحنى_loss و MOS بمعادلات جاهزة ثم ينام 0.05 ثانية لكل عصر.
- `synthesizer.py` يجمع 8 توافقيات جيبية (sine waves) ولا يقرأ النص فعلياً.

لذلك كان التدريب ينتهي خلال ثانية، وكان الملف الناتج نغمة/طنيناً بدرجة صوت قريبة من عيّنتك.

## المسار الحقيقي (XTTS-v2)

### 1) المتطلبات
- عيّنات صوت **بموافقة صريحة** من صاحب الصوت، مجموعها 120 ثانية على الأقل (يُفضّل 10–30 دقيقة).
- GPU سحابي: Colab/Kaggle (T4 مجاني غالباً) أو RunPod/Vast. لا يمكن تدريب نموذج حقيقي بسرعة على CPU.
- للاستنتاج المحلي: Python 3.10–3.14 (3.12 لديك مناسب).

### 2) التدريب على Colab
1. افتح `scripts/XTTS_Finetune_Colab.ipynb` في Google Colab وفعّل GPU:
   `Runtime → Change runtime type → T4 GPU`.
2. نفّذ الخلية الأولى (تثبيت `coqui-tts` و `faster-whisper`).
3. ارفع ملفات الصوت في الخلية الثانية.
4. في الخلية الثالثة اضبط `LANG = 'ar'` و `EPOCHS = 10` ثم شغّل التدريب.
   يستغرق عادةً 20–60 دقيقة. الخلية تستخدم `scripts/train_xtts.py` الذي:
   - يفرّغ الصوت ويكتب النص تلقائياً بـ faster-whisper،
   - يضبط XTTS GPT encoder على مقاطعك،
   - ينتج `voxforge_xtts_ar.zip` يحوي `voice_profile.json` و`best_model.pth` و`config.json` و`vocab.json` و`reference.wav`.
5. نزّل ملف ZIP.

> إذا لم تدفع التغييرات إلى GitHub بعد، ارفع `scripts/train_xtts.py` يدوياً إلى Colab واستخدم المسار `/content/train_xtts.py`.

### 3) استيراد النموذج في التطبيق
من تبويب **التدريب والنماذج** ارفع ملف ZIP عبر زر «رفع نموذج XTTS حقيقي (ZIP)».

> على Render المجاني بيانات الخادم والنماذج تُحفظ في `/tmp` وتُمحى عند إعادة التشغيل (`render.yaml`). استخدم خطة مع Persistent Disk، أو شغّل الخادم محلياً إذا أردت بقاء النموذج.

أو عبر curl:
```bash
curl -F "file=@voxforge_xtts_ar.zip" \
  http://localhost:8000/api/projects/<PROJECT_ID>/model/import
```

سيتحقق السيرفر من سلامة الملف ومساراته، ثم يحدّث المشروع إلى `status: ready` ويجعل التوليد يستخدم XTTS بدل المذبذب.

### 4) التوليد محلياً
ثبّت الاعتماديات الاختيارية:
```bash
pip install -r backend/requirements-xtts.txt
uvicorn app.main:app --reload --port 8000   # من مجلد backend
```
ثم افتح واجهة التطبيق واكتب النص. **تنبيه:** على CPU قد يستغرق توليد جملة قصيرة 30–120 ثانية. للسرعة Real-time استخدم GPU.

### واجهة برمجية مفيدة
- `GET /api/health` → `xtts_available` يخبرك إن كانت المكتبة مثبتة.
- `POST /api/projects/{id}/model/import` → استيراد ZIP.
- `GET /api/projects/{id}/model/download` → يعيد ZIP للنموذج الحقيقي.
- كل استجابة توليد تحوي `engine`: `xtts` (كلام حقيقي) أو `mock` (طنين تجريبي).

## ملاحظات أخلاقية
النسخ الحقيقي للصوت حساس. ابقَ على بوابة الموافقة `consent` مفعّلة، ولا تستخدم النموذج مع أصوات أشخاص آخرين دون إذن موثّق.
