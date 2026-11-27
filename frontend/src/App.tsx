import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  AudioWaveform,
  CheckCircle2,
  Cpu,
  Download,
  FileAudio,
  Globe,
  Lock,
  Mic,
  Play,
  Plus,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { api, apiUrl, wsUrl } from "./api";
import type {
  AbuseAlert,
  ArchitectureSpec,
  AuditLog,
  Project,
  SynthesisResult,
  TrainingJob,
} from "./types";

type Lang = "ar" | "en";
type Tab = "samples" | "train" | "synthesize" | "compliance";

const TEXT = {
  ar: {
    title: "VoxForge Studio",
    subtitle: "منصة استنساخ الصوت والمحاكاة الأخلاقية",
    projects: "المشاريع الصوتية",
    newProject: "مشروع جديد",
    projectName: "اسم المشروع",
    speakerName: "اسم المتحدث",
    create: "إنشاء المشروع",
    consentTitle: "التحقق الإلزامي من موافقة صاحب الصوت",
    consentPhraseDefault: "أقر وأوافق على استخدام بصمتي الصوتية لتدريب نموذج ذكاء اصطناعي داخل VoxForge Studio.",
    signerName: "الاسم الكامل للموقّع",
    consentAgree: "أؤكد حصولي على موافقة صريحة وموثقة من صاحب الصوت.",
    verifyConsent: "توثيق الموافقة وتشفير الإثبات",
    samplesTitle: "رفع العينات الصوتية (مشفرة بـ Fernet AES)",
    uploadSample: "رفع ملف صوتي (WAV / MP3 / FLAC)",
    trainTitle: "إعدادات المعمارية والتدريب (Fine-Tuning)",
    startTrain: "بدء التدريب",
    downloadModel: "تنزيل النموذج المدرب (.voxmodel)",
    importModel: "رفع نموذج XTTS حقيقي (ZIP)",
    mockNotice: "تنبيه: التدريب المدمج في هذا السيرفر تجريبي (محاكاة) ولا ينتج كلاماً حقيقياً. للتدريب الفعلي استخدم دفتر Colab ثم ارفع ملف ZIP هنا. استنتاج XTTS على CPU بطيء جداً.",
    realEngine: "محرك حقيقي (XTTS-v2)",
    mockEngine: "محرك تجريبي (طنين فقط)",
    synthTitle: "توليد الصوت والمعاينة",
    synthText: "النص المراد تحويله إلى صوت",
    generate: "توليد الصوت",
    downloadWav: "تنزيل ملف WAV",
    auditTitle: "سجلات الاستخدام وتنبيهات إساءة الاستخدام",
    tabSamples: "العينات والموافقة",
    tabTrain: "التدريب والنماذج",
    tabSynth: "توليد الصوت",
    tabCompliance: "الخصوصية والتدقيق",
  },
  en: {
    title: "VoxForge Studio",
    subtitle: "Ethical Voice Cloning & Speech Synthesis",
    projects: "Voice Projects",
    newProject: "New Project",
    projectName: "Project Name",
    speakerName: "Speaker Name",
    create: "Create Project",
    consentTitle: "Mandatory Speaker Consent Verification",
    consentPhraseDefault: "I explicitly consent to my voice being cloned on VoxForge Studio for authorized use.",
    signerName: "Signer Full Name",
    consentAgree: "I confirm explicit, documented consent from the voice owner.",
    verifyConsent: "Verify & Encrypt Consent",
    samplesTitle: "Audio Samples (Encrypted at Rest)",
    uploadSample: "Upload Audio Sample (WAV / MP3 / FLAC)",
    trainTitle: "ML Architecture & Fine-Tuning",
    startTrain: "Start Fine-Tuning",
    downloadModel: "Download Trained Model (.voxmodel)",
    importModel: "Upload real XTTS model (ZIP)",
    mockNotice: "Notice: built-in training on this server is an educational mock and cannot produce real speech. Use the Colab notebook, then upload the ZIP here. XTTS inference on CPU is very slow.",
    realEngine: "Real engine (XTTS-v2)",
    mockEngine: "Demo engine (tone only)",
    synthTitle: "Voice Synthesis & Preview",
    synthText: "Text to synthesize",
    generate: "Generate Speech",
    downloadWav: "Download WAV",
    auditTitle: "Usage Audit Logs & Abuse Alerts",
    tabSamples: "Samples & Consent",
    tabTrain: "Train & Models",
    tabSynth: "Synthesize",
    tabCompliance: "Privacy & Audit",
  },
};

export default function App() {
  const [lang, setLang] = useState<Lang>("ar");
  const t = TEXT[lang];

  const [health, setHealth] = useState<{ status: string; gpu_available: boolean; gpu_name: string | null } | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const [architectures, setArchitectures] = useState<Record<string, ArchitectureSpec>>({});
  const [projects, setProjects] = useState<Project[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [activeProject, setActiveProject] = useState<Project | null>(null);
  const [tab, setTab] = useState<Tab>("samples");
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  // Create project form
  const [newName, setNewName] = useState("");
  const [newSpeaker, setNewSpeaker] = useState("");

  // Consent form
  const [signerName, setSignerName] = useState("");
  const [consentPhrase, setConsentPhrase] = useState(TEXT.ar.consentPhraseDefault);
  const [agreed, setAgreed] = useState(false);

  // Training state
  const [arch, setArch] = useState("sv2tts");
  const [epochs, setEpochs] = useState(20);
  const [lr, setLr] = useState(0.0005);
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [importing, setImporting] = useState(false);

  // Synthesis state
  const [synthText, setSynthText] = useState("مرحباً بكم في منصة VoxForge Studio لاستنساخ الصوت بجودة عالية.");
  const [speed, setSpeed] = useState(1.0);
  const [pitch, setPitch] = useState(0.0);
  const [temperature, setTemperature] = useState(0.65);
  const [quality, setQuality] = useState("high");
  const [synthResult, setSynthResult] = useState<SynthesisResult | null>(null);
  const [synthesizing, setSynthesizing] = useState(false);

  // Compliance state
  const [auditLogs, setAuditLogs] = useState<AuditLog[]>([]);
  const [alerts, setAlerts] = useState<AbuseAlert[]>([]);

  const refreshProjects = async () => {
    try {
      const list = await api.listProjects();
      setProjects(list);
      if (list.length > 0 && !selectedId) {
        setSelectedId(list[0].id);
      }
      setBackendOffline(false);
    } catch {
      setBackendOffline(true);
    }
  };

  const refreshSelected = async (id: string) => {
    try {
      const detail = await api.getProject(id);
      setActiveProject(detail);
      setSignerName(detail.speaker_name);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const refreshCompliance = async () => {
    try {
      const [logs, al] = await Promise.all([api.auditLogs(), api.abuseAlerts()]);
      setAuditLogs(logs);
      setAlerts(al);
    } catch {
      // ignore if offline
    }
  };

  useEffect(() => {
    api.health().then(setHealth).catch(() => setBackendOffline(true));
    api.architectures().then((r) => setArchitectures(r.architectures)).catch(() => {});
    refreshProjects();
    refreshCompliance();
  }, []);

  useEffect(() => {
    if (selectedId) {
      refreshSelected(selectedId);
    } else {
      setActiveProject(null);
    }
  }, [selectedId]);

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const created = await api.createProject({
        name: newName,
        speaker_name: newSpeaker,
        language: "ar-en",
        description: "",
      });
      setNewName("");
      setNewSpeaker("");
      await refreshProjects();
      setSelectedId(created.id);
      setInfo(`Created project ${created.name}`);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleConsentSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeProject) return;
    setError(null);
    try {
      const fd = new FormData();
      fd.append("signer_name", signerName);
      fd.append("consent_phrase", consentPhrase);
      fd.append("agreed", String(agreed));
      await api.submitConsent(activeProject.id, fd);
      await refreshSelected(activeProject.id);
      await refreshProjects();
      await refreshCompliance();
      setInfo("Consent verified and encrypted at rest.");
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !activeProject) return;
    setError(null);
    try {
      await api.uploadSample(activeProject.id, file);
      await refreshSelected(activeProject.id);
      await refreshProjects();
      await refreshCompliance();
      setInfo(`Uploaded & encrypted ${file.name}`);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleStartTraining = async () => {
    if (!activeProject) return;
    setError(null);
    setInfo(null);
    try {
      const { job_id } = await api.startTraining(activeProject.id, {
        architecture: arch,
        epochs,
        learning_rate: lr,
      });

      const ws = new WebSocket(wsUrl(`/ws/jobs/${job_id}`));
      ws.onmessage = async (ev) => {
        const data = JSON.parse(ev.data) as TrainingJob;
        setJob(data);
        if (data.status === "completed" || data.status === "failed") {
          ws.close();
          await refreshSelected(activeProject.id);
          await refreshProjects();
          await refreshCompliance();
        }
      };
      ws.onerror = () => {
        // Fallback polling if WebSocket unavailable
        const timer = setInterval(async () => {
          const j = await api.getJob(job_id);
          setJob(j);
          if (j.status === "completed" || j.status === "failed") {
            clearInterval(timer);
            await refreshSelected(activeProject.id);
            await refreshProjects();
          }
        }, 400);
      };
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleImportModel = async (file: File | undefined) => {
    if (!activeProject || !file) return;
    setError(null);
    setInfo(null);
    setImporting(true);
    try {
      const res = await api.importModel(activeProject.id, file);
      await refreshSelected(activeProject.id);
      await refreshProjects();
      await refreshCompliance();
      setInfo(`XTTS model imported (${res.language}). You can now synthesize real speech.`);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setImporting(false);
    }
  };

  const handleSynthesize = async () => {
    if (!activeProject) return;
    setError(null);
    setSynthesizing(true);
    try {
      const res = await api.synthesize(activeProject.id, {
        text: synthText,
        speed,
        pitch_shift: pitch,
        temperature,
        quality,
      });
      setSynthResult(res);
      await refreshCompliance();
    } catch (err) {
      setError((err as Error).message);
      await refreshCompliance();
    } finally {
      setSynthesizing(false);
    }
  };

  const handleDeleteProject = async (id: string) => {
    await api.deleteProject(id);
    if (selectedId === id) setSelectedId(null);
    await refreshProjects();
  };

  return (
    <div className="app-shell" dir={lang === "ar" ? "rtl" : "ltr"}>
      <header className="topbar">
        <div className="brand">
          <span className="brand-badge">
            <AudioWaveform size={20} color="#fff" />
          </span>
          <div>
            <div>{t.title}</div>
            <div style={{ fontSize: "0.75rem", color: "var(--muted)", fontWeight: 400 }}>{t.subtitle}</div>
          </div>
        </div>

        <div className="status-pills">
          <span className={`pill ${backendOffline ? "danger" : "ok"}`}>
            <Activity size={14} />
            {backendOffline ? "API Offline (Static Preview)" : "API Online"}
          </span>
          <span className={`pill ${health?.gpu_available ? "ok" : "warn"}`}>
            <Cpu size={14} />
            {health?.gpu_available ? `GPU: ${health.gpu_name}` : "CPU Mode"}
          </span>
          <span className="pill ok">
            <Lock size={14} />
            Fernet AES Encrypted
          </span>
          <button
            className="btn btn-secondary"
            style={{ padding: "0.3rem 0.65rem", fontSize: "0.8rem" }}
            onClick={() => setLang(lang === "ar" ? "en" : "ar")}
          >
            <Globe size={14} />
            {lang === "ar" ? "English" : "العربية"}
          </button>
        </div>
      </header>

      <div className="main-layout">
        <aside className="sidebar">
          <h3 style={{ margin: 0, fontSize: "0.95rem", display: "flex", alignItems: "center", gap: "0.4rem" }}>
            <Mic size={16} /> {t.projects}
          </h3>

          <form onSubmit={handleCreateProject} style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
            <input
              className="input"
              placeholder={t.projectName}
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              required
            />
            <input
              className="input"
              placeholder={t.speakerName}
              value={newSpeaker}
              onChange={(e) => setNewSpeaker(e.target.value)}
              required
            />
            <button className="btn" type="submit" disabled={backendOffline}>
              <Plus size={15} /> {t.create}
            </button>
          </form>

          <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem", overflowY: "auto" }}>
            {projects.map((p) => (
              <div
                key={p.id}
                className={`project-item ${selectedId === p.id ? "active" : ""}`}
                onClick={() => setSelectedId(p.id)}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>{p.name}</strong>
                  <button
                    className="btn-danger"
                    style={{ padding: "0.2rem 0.35rem", borderRadius: "6px", cursor: "pointer" }}
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDeleteProject(p.id);
                    }}
                    title="Delete"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
                <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>{p.speaker_name}</div>
                <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                  <span className={`pill ${p.consent_verified ? "ok" : "warn"}`} style={{ fontSize: "0.7rem" }}>
                    {p.consent_verified ? "Consent OK" : "Needs Consent"}
                  </span>
                  <span className="pill" style={{ fontSize: "0.7rem" }}>
                    {p.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </aside>

        <main className="content">
          {backendOffline && (
            <div className="banner-info">
              {lang === "ar"
                ? "الواجهة تعمل حالياً بوضع المعاينة الثابتة (GitHub Pages). لتفعيل التدريب والتوليد الفعلي، شغّل الخلفية عبر Docker Compose أو اضبط VITE_API_URL."
                : "Running in static preview mode. Start the FastAPI backend via Docker Compose or set VITE_API_URL to enable live training & synthesis."}
            </div>
          )}

          {error && <div className="banner-error">{error}</div>}
          {info && <div className="banner-info">{info}</div>}

          <div className="tabs">
            <button className={`tab ${tab === "samples" ? "active" : ""}`} onClick={() => setTab("samples")}>
              <Upload size={15} /> {t.tabSamples}
            </button>
            <button className={`tab ${tab === "train" ? "active" : ""}`} onClick={() => setTab("train")}>
              <Cpu size={15} /> {t.tabTrain}
            </button>
            <button className={`tab ${tab === "synthesize" ? "active" : ""}`} onClick={() => setTab("synthesize")}>
              <Sparkles size={15} /> {t.tabSynth}
            </button>
            <button
              className={`tab ${tab === "compliance" ? "active" : ""}`}
              onClick={() => {
                setTab("compliance");
                refreshCompliance();
              }}
            >
              <ShieldCheck size={15} /> {t.tabCompliance}
            </button>
          </div>

          {!activeProject && tab !== "compliance" ? (
            <div className="card">
              <p style={{ color: "var(--muted)", margin: 0 }}>
                {lang === "ar" ? "أنشئ مشروعاً صوتياً من القائمة الجانبية أو اختر مشروعاً للبدء." : "Create or select a voice project from the sidebar to begin."}
              </p>
            </div>
          ) : (
            <>
              {tab === "samples" && activeProject && (
                <>
                  <div className="card">
                    <h3>
                      <ShieldCheck size={18} color="#10b981" /> {t.consentTitle}
                    </h3>
                    {activeProject.consent_verified ? (
                      <div className="banner-info" style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                        <CheckCircle2 size={18} color="#10b981" />
                        <span>
                          Verified by <strong>{activeProject.consent?.signer_name}</strong> — SHA-256:{" "}
                          <code>{activeProject.consent?.proof_sha256.slice(0, 16)}...</code>
                        </span>
                      </div>
                    ) : (
                      <form onSubmit={handleConsentSubmit} style={{ display: "flex", flexDirection: "column", gap: "0.8rem" }}>
                        <div className="form-grid">
                          <div className="field">
                            <label>{t.signerName}</label>
                            <input
                              className="input"
                              value={signerName}
                              onChange={(e) => setSignerName(e.target.value)}
                              required
                            />
                          </div>
                          <div className="field">
                            <label>Consent Phrase</label>
                            <input
                              className="input"
                              value={consentPhrase}
                              onChange={(e) => setConsentPhrase(e.target.value)}
                              required
                            />
                          </div>
                        </div>
                        <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", fontSize: "0.88rem" }}>
                          <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
                          {t.consentAgree}
                        </label>
                        <div>
                          <button className="btn" type="submit">
                            <ShieldCheck size={16} /> {t.verifyConsent}
                          </button>
                        </div>
                      </form>
                    )}
                  </div>

                  <div className="card">
                    <h3>
                      <FileAudio size={18} color="#6366f1" /> {t.samplesTitle}
                    </h3>
                    <label className="btn btn-secondary" style={{ marginBottom: "1rem" }}>
                      <Upload size={16} /> {t.uploadSample}
                      <input type="file" accept="audio/*" style={{ display: "none" }} onChange={handleFileUpload} />
                    </label>

                    <table className="table">
                      <thead>
                        <tr>
                          <th>File</th>
                          <th>Duration</th>
                          <th>SNR (dB)</th>
                          <th>F0 (Hz)</th>
                          <th>Sample Rate</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(activeProject.samples || []).map((s) => (
                          <tr key={s.id}>
                            <td>{s.filename}</td>
                            <td>{s.duration_sec}s</td>
                            <td>{s.snr_db} dB</td>
                            <td>{s.f0_hz} Hz</td>
                            <td>{s.sample_rate} Hz</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              {tab === "train" && activeProject && (
                <div className="card">
                  <h3>
                    <Cpu size={18} color="#8b5cf6" /> {t.trainTitle}
                  </h3>
                  <div className="banner-info" style={{ marginBottom: "1rem", fontSize: "0.83rem" }}>
                    {t.mockNotice}
                  </div>
                  <div className="form-grid" style={{ marginBottom: "1rem" }}>
                    <div className="field">
                      <label>ML Architecture</label>
                      <select className="select" value={arch} onChange={(e) => setArch(e.target.value)}>
                        {Object.values(architectures).map((a) => (
                          <option key={a.id} value={a.id}>
                            {a.name} ({a.min_vram_gb}GB+ VRAM)
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label>Epochs</label>
                      <input
                        className="input"
                        type="number"
                        min={1}
                        max={200}
                        value={epochs}
                        onChange={(e) => setEpochs(Number(e.target.value))}
                      />
                    </div>
                    <div className="field">
                      <label>Learning Rate</label>
                      <input
                        className="input"
                        type="number"
                        step="0.0001"
                        value={lr}
                        onChange={(e) => setLr(Number(e.target.value))}
                      />
                    </div>
                  </div>

                  {architectures[arch] && (
                    <div className="banner-info" style={{ marginBottom: "1rem", fontSize: "0.83rem" }}>
                      <strong>{architectures[arch].name}:</strong> {architectures[arch].description} |{" "}
                      <span>GPU: {architectures[arch].recommended_gpu}</span>
                    </div>
                  )}

                  <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", marginBottom: "1rem" }}>
                    <button className="btn" onClick={handleStartTraining}>
                      <Play size={15} /> {t.startTrain}
                    </button>
                    {activeProject.status === "ready" && (
                      <a className="btn btn-secondary" href={apiUrl(`/api/projects/${activeProject.id}/model/download`)}>
                        <Download size={15} /> {t.downloadModel}
                      </a>
                    )}
                    <label className="btn btn-secondary" style={{ cursor: "pointer" }}>
                      <Upload size={15} /> {importing ? "..." : t.importModel}
                      <input
                        type="file"
                        accept=".zip,application/zip"
                        style={{ display: "none" }}
                        onChange={(e) => handleImportModel(e.target.files?.[0])}
                      />
                    </label>
                  </div>

                  {job && (
                    <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.85rem" }}>
                        <span>
                          Status: <strong>{job.status}</strong> (Epoch {job.current_epoch}/{job.epochs})
                        </span>
                        <span>
                          Loss: <strong>{job.loss}</strong> | Similarity: <strong>{job.similarity}</strong> | MOS:{" "}
                          <strong>{job.estimated_mos}</strong>
                        </span>
                      </div>
                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{ width: `${Math.round((job.current_epoch / Math.max(job.epochs, 1)) * 100)}%` }}
                        />
                      </div>
                    </div>
                  )}
                </div>
              )}

              {tab === "synthesize" && activeProject && (
                <div className="card">
                  <h3>
                    <Sparkles size={18} color="#10b981" /> {t.synthTitle}
                  </h3>
                  <div className="field" style={{ marginBottom: "0.9rem" }}>
                    <label>{t.synthText}</label>
                    <textarea className="textarea" value={synthText} onChange={(e) => setSynthText(e.target.value)} />
                  </div>

                  <div className="form-grid" style={{ marginBottom: "1rem" }}>
                    <div className="field">
                      <label>Speed ({speed}x)</label>
                      <input
                        type="range"
                        min={0.5}
                        max={2.0}
                        step={0.1}
                        value={speed}
                        onChange={(e) => setSpeed(Number(e.target.value))}
                        style={{ width: "100%" }}
                      />
                    </div>
                    <div className="field">
                      <label>Pitch Shift ({pitch} st)</label>
                      <input
                        type="range"
                        min={-12}
                        max={12}
                        step={1}
                        value={pitch}
                        onChange={(e) => setPitch(Number(e.target.value))}
                        style={{ width: "100%" }}
                      />
                    </div>
                    <div className="field">
                      <label>Temperature ({temperature})</label>
                      <input
                        type="range"
                        min={0.1}
                        max={1.0}
                        step={0.05}
                        value={temperature}
                        onChange={(e) => setTemperature(Number(e.target.value))}
                        style={{ width: "100%" }}
                      />
                    </div>
                    <div className="field">
                      <label>Vocoder Quality</label>
                      <select className="select" value={quality} onChange={(e) => setQuality(e.target.value)}>
                        <option value="high">High</option>
                        <option value="standard">Standard (Fast)</option>
                      </select>
                    </div>
                  </div>

                  <button className="btn" onClick={handleSynthesize} disabled={synthesizing}>
                    <AudioWaveform size={16} /> {synthesizing ? "Synthesizing..." : t.generate}
                  </button>

                  {synthResult && (
                    <div style={{ marginTop: "1.1rem", display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                      <audio controls src={apiUrl(synthResult.audio_url)} style={{ width: "100%" }} />
                      <div style={{ display: "flex", gap: "0.75rem", alignItems: "center" }}>
                        <a className="btn btn-secondary" href={apiUrl(synthResult.download_url)}>
                          <Download size={15} /> {t.downloadWav}
                        </a>
                        <span className="pill ok">Watermarked: VOXFORGE_AI_SYNTH</span>
                        <span className={`pill ${synthResult.engine === "xtts" ? "ok" : "warn"}`}>
                          {synthResult.engine === "xtts" ? t.realEngine : t.mockEngine}
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </>
          )}

          {tab === "compliance" && (
            <>
              <div className="card">
                <h3>
                  <AlertTriangle size={18} color="#f59e0b" /> Abuse Alerts ({alerts.length})
                </h3>
                <table className="table">
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Project</th>
                      <th>Severity</th>
                      <th>Risk</th>
                      <th>Reasons</th>
                      <th>Blocked</th>
                    </tr>
                  </thead>
                  <tbody>
                    {alerts.map((a) => (
                      <tr key={a.id}>
                        <td>{new Date(a.timestamp).toLocaleString()}</td>
                        <td>{a.project_id}</td>
                        <td>
                          <span className="pill danger">{a.severity}</span>
                        </td>
                        <td>{a.risk_score}</td>
                        <td>{(a.reasons || []).join(", ")}</td>
                        <td>{a.blocked ? "Yes" : "Warn"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="card">
                <h3>
                  <ShieldCheck size={18} color="#6366f1" /> {t.auditTitle}
                </h3>
                <table className="table">
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Action</th>
                      <th>Project</th>
                      <th>Actor IP</th>
                    </tr>
                  </thead>
                  <tbody>
                    {auditLogs.map((l) => (
                      <tr key={l.id}>
                        <td>{new Date(l.timestamp).toLocaleString()}</td>
                        <td>
                          <code>{l.action}</code>
                        </td>
                        <td>{l.project_id || "-"}</td>
                        <td>{l.actor_ip || "-"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
