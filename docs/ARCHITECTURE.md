# البنية المعمارية للنظام واختيارات التعلم الآلي (ML Architecture & System Design)

## 1. معماريات التعلم الآلي المدعومة

| المعمارية | المكونات | زمن التدريب التقريبي (10 دقائق صوت) | متطلبات GPU (VRAM) | الاستخدام الأمثل |
| :--- | :--- | :--- | :--- | :--- |
| **SV2TTS** (الافتراضي) | GE2E Speaker Encoder + Tacotron 2 + HiFi-GAN | 15–30 دقيقة | 8 GB+ (T4 / RTX 3060) | استنساخ سريع بنبرة دقيقة (Zero/Few-shot + Fine-tune) |
| **Glow-TTS + HiFi-GAN** | Flow-based Acoustic Model + HiFi-GAN v1 | 20–40 دقيقة | 12 GB+ (RTX 3080 / A10G) | توليد أسرع بـ 5x مع استقرار عالٍ في النطق |
| **VITS End-to-End** | Conditional VAE + Adversarial Training + HiFi-GAN | 45–90 دقيقة | 16 GB+ (A10G / V100 / A100) | أعلى جودة طبيعية (MOS ~4.3+) ونبرة عاطفية غنية |

---

## 2. مواصفات البيانات والمعالجة المسبقة (Data Preprocessing)

- **التنسيقات المدعومة:** `WAV`, `MP3`, `FLAC`, `OGG`, `M4A`
- **معدل العينة المستهدف:** `22,050 Hz` (للتوليد والـ Vocoder) و `16,000 Hz` (لاستخراج بصمة المتحدث GE2E)
- **القنوات:** أحادي القناة (Mono, 16-bit PCM)
- **خطوات المعالجة:**
  1. إعادة أخذ العينات (Resampling) وتحويلها إلى Mono.
  2. إزالة الصمت (Voice Activity Detection - Energy/RMS VAD) وتقطيع المقاطع بين `1.5s` و `12s`.
  3. تطبيع شدة الصوت (Peak / LUFS Normalization إلى `-20 dBFS`).
  4. حساب نسبة الإشارة إلى الضوضاء (**SNR**) ورفض أو تحذير العينات ذات الضوضاء العالية (`SNR < 15 dB`).
  5. استخراج **80-band Mel-Spectrogram** و **256-dimensional Speaker Embedding (d-vector)**.

---

## 3. متطلبات العتاد (Hardware & GPU)

- **الحد الأدنى للاستنتاج (Inference - CPU):** 4 vCPU، 8 GB RAM (زمن توليد ~1.5x من طول المقطع).
- **الموصى به للتدريب (Fine-Tuning - GPU):**
  - NVIDIA GPU مع CUDA 12.1+ (T4 16GB، RTX 3090/4090 24GB، أو A100 40GB).
  - قرص SSD بسعة 50 GB+ لتخزين نقاط التحقق (Checkpoints) المشفرة.

---

## 4. واجهات برمجة التطبيقات (REST & WebSocket API)

### REST Endpoints
- `GET /api/health` — حالة الخدمة، توفر GPU، وحالة التشفير.
- `GET /api/architecture` — قائمة معماريات ML ومواصفاتها.
- `POST /api/projects` — إنشاء مشروع صوتي جديد.
- `GET /api/projects` — عرض جميع المشاريع وحالتها.
- `POST /api/projects/{id}/consent` — توثيق موافقة صاحب الصوت (مطلوب قبل التدريب والتوليد).
- `POST /api/projects/{id}/samples` — رفع عينة صوتية، معالجتها، وحفظها مشفرة.
- `POST /api/projects/{id}/train` — بدء مهمة تدريب (Fine-tuning) غير متزامنة.
- `GET /api/jobs/{job_id}` — متابعة حالة التدريب ومقاييس الجودة (Loss, Cosine Similarity, MOS Estimate).
- `POST /api/projects/{id}/synthesize` — توليد مقطع صوتي جديد مع فحص إساءة الاستخدام.
- `GET /api/projects/{id}/model/download` — تنزيل حزمة النموذج المدرب.
- `GET /api/audit` & `GET /api/alerts` — سجلات الاستخدام وتنبيهات إساءة الاستخدام.

### WebSocket Endpoints
- `WS /ws/jobs/{job_id}` — بث مباشر لتقدم التدريب (Epoch, Loss, Speaker Similarity, Status).
