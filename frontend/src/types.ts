export interface Project {
  id: string;
  name: string;
  speaker_name: string;
  language: string;
  description: string;
  consent_verified: boolean;
  status: "created" | "training" | "ready" | "failed";
  architecture: string;
  model_path: string;
  metrics?: {
    engine?: string;
    final_loss?: number;
    speaker_cosine_similarity?: number;
    estimated_mos?: number;
  };
  sample_count?: number;
  samples?: AudioSample[];
  consent?: {
    id: string;
    signer_name: string;
    consent_phrase: string;
    proof_sha256: string;
    verified_at: string;
  } | null;
  created_at: string;
}

export interface AudioSample {
  id: string;
  filename: string;
  duration_sec: number;
  sample_rate: number;
  rms_db: number;
  snr_db: number;
  f0_hz: number;
  spectral_centroid_hz: number;
  created_at: string;
}

export interface ArchitectureSpec {
  id: string;
  name: string;
  description: string;
  encoder: string;
  synthesizer: string;
  vocoder: string;
  min_vram_gb: number;
  recommended_gpu: string;
  default_epochs: number;
  default_lr: number;
  sample_rate: number;
}

export interface TrainingJob {
  id: string;
  project_id: string;
  architecture: string;
  epochs: number;
  learning_rate: number;
  current_epoch: number;
  loss: number;
  similarity: number;
  estimated_mos: number;
  status: "queued" | "running" | "completed" | "failed";
  error_message?: string;
}

export interface SynthesisResult {
  synthesis_id: string;
  project_id: string;
  audio_url: string;
  download_url: string;
  duration_hint_chars: number;
  architecture: string;
  engine?: string;
  watermarked: boolean;
  guardrail_severity: string;
}

export interface AuditLog {
  id: number;
  timestamp: string;
  action: string;
  project_id: string;
  actor_ip: string;
  details?: Record<string, unknown>;
}

export interface AbuseAlert {
  id: number;
  timestamp: string;
  project_id: string;
  actor_ip: string;
  severity: string;
  risk_score: number;
  reasons?: string[];
  blocked: number;
}
