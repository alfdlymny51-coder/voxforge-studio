# VoxForge Studio — Voice Cloning & Speech Synthesis Platform

<div align="center">

**منصة متكاملة لتدريب نماذج استنساخ الصوت ومحاكاته بأعلى جودة مع الامتثال الأخلاقي والخصوصية**

[![CI](https://github.com/<OWNER>/<REPO>/actions/workflows/ci.yml/badge.svg)](https://github.com/<OWNER>/<REPO>/actions/workflows/ci.yml)
[![GHCR](https://github.com/<OWNER>/<REPO>/actions/workflows/cd-ghcr.yml/badge.svg)](https://github.com/<OWNER>/<REPO>/actions/workflows/cd-ghcr.yml)
[![Pages](https://github.com/<OWNER>/<REPO>/actions/workflows/pages.yml/badge.svg)](https://github.com/<OWNER>/<REPO>/actions/workflows/pages.yml)

</div>

---

## نظرة عامة (Overview)

**VoxForge Studio** هو تطبيق ويب متكامل (Full-Stack) يتيح للمستخدمين:
1. **إنشاء مشاريع صوتية** والتحقق الإلزامي من **موافقة صاحب الصوت (Speaker Consent Verification)**.
2. **رفع عينات صوتية** ومعالجتها مسبقاً (إزالة الصمت، توحيد التردد `22.05 kHz`، فحص نسبة الإشارة إلى الضوضاء `SNR`) مع **تشفير كامل أثناء التخزين (Fernet AES-128 + HMAC-SHA256)**.
3. **اختيار معمارية التعلم الآلي (ML Architecture)** وتخصيص معاملات التدريب (Epochs, Learning Rate, Batch Size) مع متابعة حية عبر **WebSocket**.
4. **توليد الصوت (Voice Synthesis)** بالتحكم في السرعة، النبرة (Pitch)، درجة الإبداع (Temperature)، وجودة المصوت (Vocoder)، مع تشغيل مباشر وتنزيل ملفات `WAV`.
5. **مراقبة الاستخدام والإنذار المبكر للاستخدام المسيء** عبر سجلات تدقيق غير قابلة للتعديل (Audit Logs) وكاشف محتوى عالي الخطورة.

---

## هيكلية المستودع (Repository Structure)

```text
abbasdeep/
├── backend/                  # FastAPI + WebSocket + Encryption + Audit & Abuse Guardrails
│   ├── app/
│   │   ├── main.py           # API & WebSocket entry point
│   │   ├── config.py         # Environment & security settings
│   │   ├── database.py       # SQLite persistence (projects, consents, jobs, audit, alerts)
│   │   ├── security.py       # Fernet encryption at rest & SHA-256 consent hashing
│   │   ├── guardrails.py     # Abuse detection, risk scoring & webhook alerting
│   │   └── schemas.py        # Pydantic v2 request/response models
│   ├── tests/                # Pytest suite (API, encryption, consent gate, abuse guardrails)
│   ├── Dockerfile            # Production CPU container
│   ├── Dockerfile.gpu        # Production CUDA 12.1 GPU container
│   └── requirements.txt
├── models/                   # ML Pipeline (Preprocessing, Speaker Encoder, Fine-Tuning, Vocoder)
│   ├── pipeline/
│   │   ├── preprocess.py     # Resampling, VAD silence trimming, LUFS/peak norm, SNR
│   │   ├── speaker_encoder.py# GE2E / d-vector 256-dim speaker embedding extraction
│   │   ├── trainer.py        # SV2TTS / Glow-TTS / VITS fine-tuning & quality evaluation
│   │   └── synthesizer.py    # Acoustic synthesis + HiFi-GAN vocoder + audio watermarking
│   └── configs/
│       └── architectures.yaml# Model specs, GPU VRAM requirements, hyperparameters
├── frontend/                 # React 19 + TypeScript + Vite Studio UI
│   ├── src/
│   │   ├── App.tsx           # Main Studio workspace (Projects, Consent, Train, Synthesize, Audit)
│   │   ├── api.ts            # Typed REST + WebSocket client
│   │   └── types.ts          # Shared TypeScript interfaces
│   ├── Dockerfile            # Multi-stage Nginx static server
│   └── nginx.conf
├── .github/workflows/        # GitHub Actions CI/CD
│   ├── ci.yml                # Automated tests, typecheck, lint & Docker build validation
│   ├── cd-ghcr.yml           # Publish backend & frontend images to GitHub Packages (GHCR)
│   ├── pages.yml             # Deploy Frontend UI to GitHub Pages
│   └── train-gpu.yml         # Self-hosted GPU runner training & model artifact pipeline
├── docs/
│   ├── ARCHITECTURE.md       # ML architectures, GPU specs, REST/WebSocket API contract
│   ├── DEPLOYMENT.md         # Local, Docker Compose, Cloud & GitHub Pages/Packages guide
│   └── ETHICS_AND_PRIVACY.md # Consent protocol, encryption & anti-abuse policy
├── scripts/
│   ├── deploy.sh             # One-command Docker Compose deployment
│   └── setup-github.ps1      # PowerShell script to create & push GitHub repo via gh CLI
├── docker-compose.yml        # Full-stack local/cloud deployment
└── docker-compose.gpu.yml    # GPU-accelerated deployment override
```

---

## تدريب صوت حقيقي (Real Training)

> التدريب المدمج في `backend/models/pipeline/trainer.py` هو **محاكاة تعليمية** على CPU ولا ينتج كلاماً حقيقياً (الناتج طنين). للتدريب الفعلي استخدم دليل [Real Training](docs/REAL_TRAINING.md): دفتر Colab على GPU + XTTS-v2، ثم ارفع ملف ZIP للنموذج من تبويب التدريب عبر `POST /api/projects/{id}/model/import`.

## التشغيل السريع (Quick Start)

### 1. عبر Docker Compose (الموصى به)
```bash
docker compose up --build
```
- **الواجهة الأمامية (Frontend):** `http://localhost:3000`
- **واجهة برمجة التطبيقات (Backend API Docs):** `http://localhost:8000/docs`

### 2. التشغيل المحلي للمطورين (Local Development)

**الخلفية (Backend):**
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # على ويندوز: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**الواجهة الأمامية (Frontend):**
```bash
cd frontend
npm install
npm run dev
```

---

## الرفع على GitHub وتفعيل النشر التلقائي

لأن المستودع جاهز مع ملفات **GitHub Actions**، يمكنك رفعه مباشرة عبر:
```powershell
gh auth login
.\scripts\setup-github.ps1 -RepoName voxforge-studio
```
بعد الرفع:
1. ستعمل **GitHub Actions** تلقائياً لاختبار الكود وبناء صور Docker ورفعها إلى **GitHub Packages (`ghcr.io`)**.
2. سيتم نشر الواجهة على **GitHub Pages** على الرابط: `https://<USERNAME>.github.io/<REPO>/`.
3. راجع [دليل النشر التفصيلي](docs/DEPLOYMENT.md) لربط الواجهة بخادم الـ GPU السحابي.
