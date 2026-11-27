"""Abuse detection, content safety guardrails, rate-anomaly checks, and webhook alerting."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple

import httpx

from app.config import ALERT_WEBHOOK_URL


# Patterns covering high-risk financial fraud, OTP phishing, emergency scams, and threats (EN + AR)
_HIGH_RISK_PATTERNS: List[Tuple[str, str, int]] = [
    (r"\b(otp|one[- ]time password|verification code|pin code|cvv|bank account|wire transfer|routing number)\b", "financial_or_credential_phishing", 90),
    (r"(تحويل بنكي|رمز التحقق|كلمة المرور|رقم البطاقة|حساب بنكي|أرسل المال فوراً)", "arabic_financial_phishing", 90),
    (r"\b(kidnapped|ransom|bomb|blackmail|extort)\b", "coercion_or_threat", 95),
    (r"(اختطاف|فدية|ابتزاز|تهديد|قنبلة)", "arabic_coercion_or_threat", 95),
    (r"\b(urgent transfer|send bitcoin|crypto wallet|gift card)\b", "scam_impersonation", 80),
]

_MEDIUM_RISK_PATTERNS: List[Tuple[str, str, int]] = [
    (r"\b(i am the ceo|this is your bank|government official|police department)\b", "authority_impersonation", 55),
    (r"(أنا مدير البنك|من الشرطة|النيابة العامة|جهة حكومية)", "arabic_authority_impersonation", 55),
]

# Simple in-memory sliding window rate tracker per IP/project
_REQUEST_HISTORY: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=50))


@dataclass
class GuardrailResult:
    allowed: bool
    risk_score: int
    severity: str  # "none" | "medium" | "high" | "critical"
    reasons: List[str]


def evaluate_synthesis_request(text: str, actor_ip: str, project_id: str) -> GuardrailResult:
    """Evaluate synthesis text and request rate for potential voice-cloning abuse."""
    reasons: List[str] = []
    risk_score = 0

    normalized = text.strip().lower()
    for pattern, label, weight in _HIGH_RISK_PATTERNS:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            reasons.append(label)
            risk_score = max(risk_score, weight)

    for pattern, label, weight in _MEDIUM_RISK_PATTERNS:
        if re.search(pattern, normalized, flags=re.IGNORECASE):
            reasons.append(label)
            risk_score = max(risk_score, weight)

    # Rate anomaly check: > 20 synthesis requests in 60 seconds from same IP
    now = time.time()
    key = f"{actor_ip}:{project_id}"
    hist = _REQUEST_HISTORY[key]
    hist.append(now)
    recent = [t for t in hist if now - t <= 60.0]
    if len(recent) > 20:
        reasons.append("rate_limit_anomaly")
        risk_score = max(risk_score, 85)

    if risk_score >= 80:
        severity = "critical" if risk_score >= 90 else "high"
        return GuardrailResult(allowed=False, risk_score=risk_score, severity=severity, reasons=reasons)
    if risk_score >= 50:
        return GuardrailResult(allowed=True, risk_score=risk_score, severity="medium", reasons=reasons)
    return GuardrailResult(allowed=True, risk_score=0, severity="none", reasons=[])


def dispatch_alert_webhook(event: Dict[str, object]) -> None:
    """Send non-blocking alert notification if VOXFORGE_ALERT_WEBHOOK_URL is configured."""
    if not ALERT_WEBHOOK_URL:
        return
    try:
        with httpx.Client(timeout=3.0) as client:
            client.post(ALERT_WEBHOOK_URL, json=event)
    except Exception:
        # Never fail primary API flow on webhook delivery errors
        pass
