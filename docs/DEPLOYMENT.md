# دليل النشر والتشغيل (Deployment Guide)

## 1. النشر المحلي أو على خادم خاص عبر Docker Compose

```bash
# 1. نسخ متغيرات البيئة وتوليد مفتاح التشفير
cp .env.example .env

# 2. تشغيل الخدمات (CPU)
docker compose up -d --build

# أو للتشغيل مع دعم NVIDIA GPU:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

---

## 2. النشر عبر GitHub Actions و GitHub Packages (GHCR)

يحتوي المستودع على 4 مسارات عمل جاهزة في `.github/workflows/`:

1. **`ci.yml`**: يعمل تلقائياً عند كل `push` أو `pull_request`:
   - تشغيل اختبارات الخلفية (`pytest`).
   - فحص أنواع TypeScript وبناء الواجهة (`npm run build`).
   - التحقق من بناء صور Docker.
2. **`cd-ghcr.yml`**: يعمل عند الدفع إلى `main`:
   - بناء صور `voxforge-backend` و `voxforge-frontend` ورفعها إلى **GitHub Container Registry** (`ghcr.io/<owner>/<repo>/backend:latest`).
3. **`pages.yml`**: يعمل عند الدفع إلى `main`:
   - بناء تطبيق React ونشره تلقائياً على **GitHub Pages**.
   - يمكنك ضبط `VITE_API_URL` في GitHub Repository Variables ليشير إلى رابط الخلفية المستضافة (مثل Cloud Run / Fly.io / EC2 GPU).
4. **`train-gpu.yml`**: مسار عمل يدوي (`workflow_dispatch`) لتشغيل التدريب على **Self-Hosted GPU Runner**:
   - قم بإعداد خادم GPU كـ Self-Hosted Runner بالوسوم `[self-hosted, gpu]`.
   - أطلق التدريب من تبويب **Actions -> GPU Training Pipeline**.

---

## 3. النشر السحابي للخلفية (Cloud Backend)

يمكنك تشغيل صورة Docker المنشورة على GHCR في أي مزود سحابي يدعم GPU (مثل AWS EC2 `g5.xlarge`، GCP Cloud Run/GCE، RunPod، أو Lambda Labs):

```bash
docker pull ghcr.io/<OWNER>/<REPO>/backend:latest
docker run -d -p 8000:8000 \
  -e VOXFORGE_ENCRYPTION_KEY="<YOUR_FERNET_KEY>" \
  -e VOXFORGE_ALERT_WEBHOOK_URL="<OPTIONAL_SLACK_DISCORD_WEBHOOK>" \
  -v voxforge_data:/app/data \
  ghcr.io/<OWNER>/<REPO>/backend:latest
```
