"""
ACCESS.AI Hackathon Demo Prototype
AI-powered emergency assistance (simulation)

Run:
  python3 prototype/emergency_assist.py --scenario fall
  python3 prototype/emergency_assist.py --scenario voice
  python3 prototype/emergency_assist.py --scenario inactivity

What this is:
  - A demo-ready prototype with real logic (no external services).
  - Simulates motion + voice + inactivity signals.
  - Learns a personal baseline, then produces an explainable severity score.
  - Tries gentle check-ins before escalating to caregiver / emergency escalation.

What this is not:
  - A medical device, production safety system, or a replacement for emergency services.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


# -----------------------------
# Utilities
# -----------------------------


def sigmoid(x: float) -> float:
    # Numerically stable enough for our small ranges.
    return 1.0 / (1.0 + math.exp(-x))


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def magnitude3(ax: float, ay: float, az: float) -> float:
    return math.sqrt(ax * ax + ay * ay + az * az)


# -----------------------------
# Data structures
# -----------------------------


@dataclass(frozen=True)
class MotionSample:
    t: float
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float


@dataclass(frozen=True)
class VoiceSample:
    t: float
    transcript: str
    energy: float  # 0..1 (simulated)
    jitter: float  # 0..1 (simulated)
    speaking_rate: float  # words/sec (simulated)


@dataclass(frozen=True)
class ActivitySample:
    t: float
    steps_last_minute: int
    screen_on: bool


@dataclass(frozen=True)
class DetectionResult:
    kind: str  # "fall" | "voice" | "inactivity"
    probability: float  # 0..1
    severity: float  # 0..100
    explanation: List[str]


# -----------------------------
# Baseline learning (personalization)
# -----------------------------


@dataclass
class PersonalBaseline:
    accel_mag_mean: float
    accel_mag_stdev: float
    gyro_mag_mean: float
    gyro_mag_stdev: float
    steps_per_minute_mean: float
    steps_per_minute_stdev: float
    voice_energy_mean: float
    voice_energy_stdev: float
    voice_rate_mean: float
    voice_rate_stdev: float

    @staticmethod
    def from_samples(
        motion: List[MotionSample],
        activity: List[ActivitySample],
        voice: List[VoiceSample],
    ) -> "PersonalBaseline":
        accel_mags = [magnitude3(s.ax, s.ay, s.az) for s in motion]
        gyro_mags = [magnitude3(s.gx, s.gy, s.gz) for s in motion]
        steps = [a.steps_last_minute for a in activity]
        energies = [v.energy for v in voice] or [0.25]  # baseline if no speech
        rates = [v.speaking_rate for v in voice] or [1.8]

        def mean_stdev(xs: List[float], fallback_stdev: float) -> Tuple[float, float]:
            mu = statistics.fmean(xs) if xs else 0.0
            sd = statistics.pstdev(xs) if len(xs) >= 2 else fallback_stdev
            return mu, max(sd, 1e-6)

        a_mu, a_sd = mean_stdev(accel_mags, 0.15)
        g_mu, g_sd = mean_stdev(gyro_mags, 0.08)
        s_mu, s_sd = mean_stdev([float(x) for x in steps] or [0.0], 5.0)
        e_mu, e_sd = mean_stdev(energies, 0.12)
        r_mu, r_sd = mean_stdev(rates, 0.5)

        return PersonalBaseline(
            accel_mag_mean=a_mu,
            accel_mag_stdev=a_sd,
            gyro_mag_mean=g_mu,
            gyro_mag_stdev=g_sd,
            steps_per_minute_mean=s_mu,
            steps_per_minute_stdev=s_sd,
            voice_energy_mean=e_mu,
            voice_energy_stdev=e_sd,
            voice_rate_mean=r_mu,
            voice_rate_stdev=r_sd,
        )


# -----------------------------
# Small “AI” text classifier (Naive Bayes)
# - Trained on a tiny embedded dataset.
# - Pure Python, no dependencies.
# -----------------------------


class NaiveBayesText:
    def __init__(self) -> None:
        self.class_priors: Dict[str, float] = {}
        self.word_log_probs: Dict[str, Dict[str, float]] = {}
        self.vocab: set[str] = set()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        cleaned = []
        w = []
        for ch in text.lower():
            if ch.isalnum() or ch in ("'",):
                w.append(ch)
            else:
                if w:
                    cleaned.append("".join(w))
                    w = []
        if w:
            cleaned.append("".join(w))
        return [t for t in cleaned if t]

    def train(self, labeled_texts: List[Tuple[str, str]]) -> None:
        # labeled_texts: (label, text)
        counts: Dict[str, Dict[str, int]] = {}
        total_docs: Dict[str, int] = {}
        total_words: Dict[str, int] = {}

        for label, text in labeled_texts:
            total_docs[label] = total_docs.get(label, 0) + 1
            counts.setdefault(label, {})
            tokens = self.tokenize(text)
            for tok in tokens:
                self.vocab.add(tok)
                counts[label][tok] = counts[label].get(tok, 0) + 1
                total_words[label] = total_words.get(label, 0) + 1

        n_docs = sum(total_docs.values())
        self.class_priors = {c: total_docs[c] / n_docs for c in total_docs}

        vocab_size = max(len(self.vocab), 1)
        self.word_log_probs = {}
        for c in counts:
            denom = total_words.get(c, 0) + vocab_size  # Laplace smoothing
            self.word_log_probs[c] = {}
            for w in self.vocab:
                num = counts[c].get(w, 0) + 1
                self.word_log_probs[c][w] = math.log(num / denom)

    def predict_proba(self, text: str) -> Dict[str, float]:
        tokens = self.tokenize(text)
        if not self.class_priors:
            return {}

        # log posterior up to a constant
        log_scores: Dict[str, float] = {}
        for c, prior in self.class_priors.items():
            score = math.log(max(prior, 1e-12))
            for tok in tokens:
                if tok in self.vocab:
                    score += self.word_log_probs[c].get(tok, 0.0)
            log_scores[c] = score

        # softmax
        m = max(log_scores.values())
        exps = {c: math.exp(s - m) for c, s in log_scores.items()}
        z = sum(exps.values())
        return {c: exps[c] / z for c in exps}


def build_distress_text_model() -> NaiveBayesText:
    # Small curated set; in a real app this would be larger + multilingual + personalized.
    dataset: List[Tuple[str, str]] = [
        ("ok", "I'm fine"),
        ("ok", "All good here"),
        ("ok", "No problem"),
        ("ok", "Please ignore"),
        ("ok", "I dropped my phone"),
        ("ok", "Just testing"),
        ("ok", "Call me later"),
        ("ok", "I can handle it"),
        ("distress", "Help"),
        ("distress", "Help me"),
        ("distress", "I fell"),
        ("distress", "I can't breathe"),
        ("distress", "I'm dizzy"),
        ("distress", "I'm confused"),
        ("distress", "I need help now"),
        ("distress", "Something is wrong"),
        ("distress", "My chest hurts"),
        ("distress", "Please call someone"),
        ("distress", "I can't get up"),
        ("distress", "Emergency"),
    ]
    model = NaiveBayesText()
    model.train(dataset)
    return model


# -----------------------------
# Detectors (multi-signal scoring + explanations)
# -----------------------------


class FallDetector:
    """
    Uses a probabilistic score built from multiple motion cues and a learned baseline:
    - impact peak vs baseline
    - rapid orientation change (gyro)
    - post-impact stillness (lack of motion)
    """

    def __init__(self, baseline: PersonalBaseline):
        self.baseline = baseline

    def detect(self, window: List[MotionSample]) -> Optional[DetectionResult]:
        if len(window) < 10:
            return None

        accel_mags = [magnitude3(s.ax, s.ay, s.az) for s in window]
        gyro_mags = [magnitude3(s.gx, s.gy, s.gz) for s in window]

        peak_accel = max(accel_mags)
        peak_gyro = max(gyro_mags)

        tail = accel_mags[-10:]
        post_stillness = 1.0 - clamp(statistics.pstdev(tail) / (self.baseline.accel_mag_stdev * 3.0), 0.0, 1.0)

        # “AI-like” probabilistic scoring: weighted combination + personalization via baseline.
        accel_z = (peak_accel - self.baseline.accel_mag_mean) / self.baseline.accel_mag_stdev
        gyro_z = (peak_gyro - self.baseline.gyro_mag_mean) / self.baseline.gyro_mag_stdev

        score = (
            0.9 * accel_z
            + 0.6 * gyro_z
            + 1.2 * (post_stillness - 0.4)
            - 0.6  # bias to reduce false positives
        )
        p = sigmoid(score)

        if p < 0.55:
            return None

        severity = clamp((p * 75.0) + (post_stillness * 20.0), 0.0, 100.0)
        explanation = [
            f"Impact stronger than your normal movement (peak accel {peak_accel:.2f}).",
            f"Rapid phone rotation detected (peak gyro {peak_gyro:.2f}).",
            "Little movement right after impact." if post_stillness > 0.55 else "Some movement after impact.",
        ]
        return DetectionResult(kind="fall", probability=p, severity=severity, explanation=explanation)


class VoiceDistressDetector:
    """
    Combines:
      - small text ML classifier (Naive Bayes)
      - paralinguistic cues (energy, jitter, speaking rate) compared to baseline
    """

    def __init__(self, baseline: PersonalBaseline, text_model: NaiveBayesText):
        self.baseline = baseline
        self.text_model = text_model

    def detect(self, sample: VoiceSample) -> Optional[DetectionResult]:
        probs = self.text_model.predict_proba(sample.transcript)
        p_text = probs.get("distress", 0.0)

        energy_z = (sample.energy - self.baseline.voice_energy_mean) / self.baseline.voice_energy_stdev
        rate_z = (sample.speaking_rate - self.baseline.voice_rate_mean) / self.baseline.voice_rate_stdev

        # Distress often shows higher jitter, high/low energy extremes, and disrupted rate.
        paraling_score = (
            0.9 * clamp(sample.jitter * 2.0 - 0.5, -1.0, 1.0)
            + 0.6 * clamp(abs(energy_z) / 3.0, 0.0, 1.0)
            + 0.4 * clamp(abs(rate_z) / 3.0, 0.0, 1.0)
        )

        score = 1.4 * (p_text - 0.35) + 0.9 * paraling_score - 0.2
        p = sigmoid(score)
        if p < 0.55:
            return None

        severity = clamp(p * 85.0 + 10.0 * clamp(sample.jitter, 0.0, 1.0), 0.0, 100.0)
        explanation = [
            f"Your words sounded urgent (distress-likelihood {p_text:.2f}).",
            "Voice sounded shaky/strained." if sample.jitter > 0.55 else "Voice sounded somewhat strained.",
            "Speaking pattern differed from your usual baseline.",
        ]
        return DetectionResult(kind="voice", probability=p, severity=severity, explanation=explanation)


class InactivityDetector:
    """
    Learns typical step-rate baseline; flags unusually long inactivity when combined with context.
    """

    def __init__(self, baseline: PersonalBaseline):
        self.baseline = baseline

    def detect(self, last_minutes: List[ActivitySample], minutes_inactive: int) -> Optional[DetectionResult]:
        if minutes_inactive < 8:
            return None

        # Compare last N minutes step-rate to baseline.
        recent = [a.steps_last_minute for a in last_minutes[-5:]] or [0]
        recent_mean = statistics.fmean(recent)
        z = (recent_mean - self.baseline.steps_per_minute_mean) / self.baseline.steps_per_minute_stdev

        # Lower than expected step rate -> higher risk. Cap to avoid wild scores.
        inactivity_drop = clamp((-z) / 3.0, 0.0, 1.0)
        duration_factor = clamp((minutes_inactive - 8) / 20.0, 0.0, 1.0)

        score = 1.1 * inactivity_drop + 1.0 * duration_factor - 0.35
        p = sigmoid(score)
        if p < 0.55:
            return None

        severity = clamp((p * 70.0) + (duration_factor * 25.0), 0.0, 100.0)
        explanation = [
            f"No meaningful movement for {minutes_inactive} minutes.",
            "This is unusual compared to your typical activity.",
            "Could be rest, sleep, or an issue — checking in gently first.",
        ]
        return DetectionResult(kind="inactivity", probability=p, severity=severity, explanation=explanation)


# -----------------------------
# Emergency flow + notification simulation
# -----------------------------


@dataclass
class UserProfile:
    user_name: str
    preferred_check_in: str  # "tap" | "voice" | "auto"
    can_speak: bool
    can_tap: bool
    caregiver_name: str
    caregiver_channel: str  # "sms" | "call" | "app"


class Notifier:
    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.log_path = os.path.join(out_dir, "events.jsonl")

    def log_event(self, payload: Dict) -> None:
        payload = dict(payload)
        payload["ts"] = now_iso()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def notify_caregiver(self, profile: UserProfile, result: DetectionResult, user_response: str) -> None:
        msg = {
            "type": "caregiver_notification",
            "to": profile.caregiver_name,
            "channel": profile.caregiver_channel,
            "event_kind": result.kind,
            "severity": round(result.severity, 1),
            "confidence": round(result.probability, 2),
            "top_reasons": result.explanation[:2],
            "user_response": user_response,
            "bias_aware_note": (
                "Personal baseline + multiple signals used to reduce bias and false alarms "
                "(supports atypical movement patterns such as wheelchair use, tremors, spasms)."
            ),
        }
        print("\n=== Caregiver Notification (simulated) ===")
        print(json.dumps(msg, ensure_ascii=False, indent=2))
        self.log_event(msg)

    def escalate_emergency(self, result: DetectionResult, user_response: str) -> None:
        msg = {
            "type": "emergency_escalation",
            "channel": "emergency_services_simulated",
            "event_kind": result.kind,
            "severity": round(result.severity, 1),
            "confidence": round(result.probability, 2),
            "top_reasons": result.explanation[:2],
            "user_response": user_response,
            "reason": "No response to safety check-in; escalating.",
            "bias_aware_note": (
                "Escalation is severity-based with a check-in first to avoid harm from false alarms; "
                "baseline personalization reduces over-triggering for atypical bodies."
            ),
        }
        print("\n=== Emergency Escalation (simulated) ===")
        print(json.dumps(msg, ensure_ascii=False, indent=2))
        self.log_event(msg)


def print_structured_why(result: DetectionResult) -> None:
    """
    Accessibility-friendly “WHY” output:
      - short, structured, screen-reader-friendly JSON
      - includes top reasons + bias-aware note
    """
    payload = {
        "WHY_this_alert_happened": {
            "event_type": result.kind,
            "severity": round(result.severity, 1),
            "confidence": round(result.probability, 2),
            "top_reasons": result.explanation[:3],
            "bias_aware_note": (
                "This system uses a personal baseline and combines multiple weak signals "
                "to reduce false alarms for people with atypical movement or speech patterns."
            ),
        }
    }
    print("\n=== WHY this alert happened ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def gentle_check_in(profile: UserProfile, result: DetectionResult, timeout_s: int = 10) -> str:
    """
    Returns one of: "ok", "need_help", "no_response"
    """
    print("\n--- Gentle check-in ---")
    print(f"Detected possible {result.kind}. I’m checking in before alerting anyone.")
    print("Reason(s):")
    for x in result.explanation:
        print(f"  - {x}")

    # Accessible alternatives: auto-timeout, simple single-character responses.
    if profile.preferred_check_in == "auto":
        print(f"(Auto mode) Waiting {timeout_s}s for any cancel signal...")
        time.sleep(1.0)  # keep demo quick; still shows the idea
        return "no_response"

    options = []
    if profile.can_tap:
        options.append("Type 'o' for OK, 'h' for HELP")
    if profile.can_speak:
        options.append("Type 's' to simulate voice 'I need help'")
    print(" | ".join(options) if options else "(No direct interaction available)")

    start = time.time()
    while time.time() - start < timeout_s:
        try:
            resp = input("> ").strip().lower()
        except EOFError:
            resp = ""
        if resp in ("o", "ok"):
            return "ok"
        if resp in ("h", "help", "s"):
            return "need_help"
        if resp == "":
            # allow quick demo: blank input means "no response yet"
            pass
    return "no_response"


def decide_escalation(result: DetectionResult) -> str:
    """
    Returns:
      - "none"
      - "caregiver"
      - "emergency"
    """
    # Conservative escalation: caregiver first unless severe and high confidence.
    if result.severity >= 88.0 and result.probability >= 0.80:
        return "emergency"
    if result.severity >= 60.0 or result.probability >= 0.70:
        return "caregiver"
    return "none"


# -----------------------------
# Simulators (for demo)
# -----------------------------


def simulate_baseline(duration_s: int = 20, hz: int = 10) -> Tuple[List[MotionSample], List[ActivitySample], List[VoiceSample]]:
    motion: List[MotionSample] = []
    activity: List[ActivitySample] = []
    voice: List[VoiceSample] = []

    t0 = time.time()
    for i in range(duration_s * hz):
        t = t0 + i / hz
        # Typical holding/walking: accel mag near 1g, small variations.
        ax = random.gauss(0.02, 0.07)
        ay = random.gauss(0.01, 0.07)
        az = random.gauss(1.00, 0.10)
        gx = random.gauss(0.00, 0.05)
        gy = random.gauss(0.00, 0.05)
        gz = random.gauss(0.00, 0.06)
        motion.append(MotionSample(t=t, ax=ax, ay=ay, az=az, gx=gx, gy=gy, gz=gz))

    # Activity baseline: some minutes with steps
    for m in range(8):
        activity.append(ActivitySample(t=t0 + m * 60, steps_last_minute=int(random.gauss(35, 10)), screen_on=bool(random.getrandbits(1))))

    # Voice baseline: occasional neutral speech
    for k in range(3):
        voice.append(
            VoiceSample(
                t=t0 + k * 7,
                transcript=random.choice(["I'm fine", "All good here", "Call me later"]),
                energy=clamp(random.gauss(0.25, 0.08), 0.0, 1.0),
                jitter=clamp(random.gauss(0.20, 0.08), 0.0, 1.0),
                speaking_rate=clamp(random.gauss(1.8, 0.4), 0.5, 4.0),
            )
        )

    return motion, activity, voice


def simulate_fall_event(hz: int = 10) -> List[MotionSample]:
    t0 = time.time()
    window: List[MotionSample] = []
    # Pre-fall
    for i in range(10):
        t = t0 + i / hz
        window.append(
            MotionSample(
                t=t,
                ax=random.gauss(0.02, 0.06),
                ay=random.gauss(0.01, 0.06),
                az=random.gauss(1.0, 0.09),
                gx=random.gauss(0.00, 0.05),
                gy=random.gauss(0.00, 0.05),
                gz=random.gauss(0.00, 0.05),
            )
        )
    # Impact + rotation spike
    for i in range(3):
        t = t0 + (10 + i) / hz
        window.append(
            MotionSample(
                t=t,
                ax=random.gauss(0.5, 0.3),
                ay=random.gauss(0.4, 0.3),
                az=random.gauss(3.2, 0.6),
                gx=random.gauss(2.2, 0.4),
                gy=random.gauss(1.9, 0.4),
                gz=random.gauss(2.0, 0.4),
            )
        )
    # Post-impact stillness
    for i in range(18):
        t = t0 + (13 + i) / hz
        window.append(
            MotionSample(
                t=t,
                ax=random.gauss(0.00, 0.02),
                ay=random.gauss(0.00, 0.02),
                az=random.gauss(1.0, 0.03),
                gx=random.gauss(0.00, 0.02),
                gy=random.gauss(0.00, 0.02),
                gz=random.gauss(0.00, 0.02),
            )
        )
    return window


def simulate_voice_distress_event() -> VoiceSample:
    t = time.time()
    return VoiceSample(
        t=t,
        transcript=random.choice(["Help me", "I fell", "I can't get up", "Something is wrong", "Emergency"]),
        energy=clamp(random.gauss(0.75, 0.12), 0.0, 1.0),
        jitter=clamp(random.gauss(0.70, 0.12), 0.0, 1.0),
        speaking_rate=clamp(random.gauss(2.6, 0.6), 0.5, 4.0),
    )


def simulate_inactivity(minutes_inactive: int = 18) -> List[ActivitySample]:
    t0 = time.time() - minutes_inactive * 60
    samples: List[ActivitySample] = []
    for m in range(minutes_inactive):
        steps = 0 if m >= 2 else int(random.gauss(25, 7))  # early movement then none
        samples.append(ActivitySample(t=t0 + m * 60, steps_last_minute=max(0, steps), screen_on=False))
    return samples


# -----------------------------
# Main demo runner
# -----------------------------


def run_scenario(scenario: str, profile: UserProfile) -> None:
    print("Learning your personal baseline (quick demo)...")
    base_motion, base_activity, base_voice = simulate_baseline()
    baseline = PersonalBaseline.from_samples(base_motion, base_activity, base_voice)
    text_model = build_distress_text_model()

    notifier = Notifier(out_dir=os.path.join(os.path.dirname(__file__), "outbox"))

    fall_detector = FallDetector(baseline)
    voice_detector = VoiceDistressDetector(baseline, text_model)
    inactivity_detector = InactivityDetector(baseline)

    if scenario == "fall":
        window = simulate_fall_event()
        result = fall_detector.detect(window)
    elif scenario == "voice":
        sample = simulate_voice_distress_event()
        result = voice_detector.detect(sample)
    elif scenario == "inactivity":
        minutes_inactive = 18
        samples = simulate_inactivity(minutes_inactive)
        result = inactivity_detector.detect(samples, minutes_inactive=minutes_inactive)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    if not result:
        print("No emergency detected (or confidence too low).")
        return

    print("\n=== Detection ===")
    print(json.dumps(
        {
            "kind": result.kind,
            "confidence": round(result.probability, 2),
            "severity": round(result.severity, 1),
        },
        indent=2,
    ))
    print_structured_why(result)
    notifier.log_event(
        {
            "type": "detection",
            "kind": result.kind,
            "confidence": round(result.probability, 2),
            "severity": round(result.severity, 1),
            "explanation": result.explanation,
            "top_reasons": result.explanation[:2],
            "bias_aware_note": (
                "Uses personal baseline + multi-signal scoring to reduce false positives and bias "
                "against atypical bodies (wheelchair users, tremors, spasms)."
            ),
        }
    )

    response = gentle_check_in(profile, result)
    notifier.log_event({"type": "check_in_result", "result": response, "kind": result.kind})

    if response == "ok":
        print("Thanks — cancelling alert.")
        notifier.log_event({"type": "cancelled", "kind": result.kind})
        return

    escalation = decide_escalation(result)
    if response == "need_help":
        escalation = "caregiver" if escalation != "emergency" else "emergency"

    if escalation == "none":
        print("Low-to-moderate risk; staying in watchful mode and checking again soon.")
        notifier.log_event({"type": "watchful_mode", "kind": result.kind})
        return

    if escalation == "caregiver":
        notifier.notify_caregiver(profile, result, user_response=response)
        if response == "no_response" and result.severity >= 80.0:
            # gentle second step: if still no response and high severity, escalate.
            notifier.escalate_emergency(result, user_response=response)
        return

    notifier.escalate_emergency(result, user_response=response)


def main() -> None:
    parser = argparse.ArgumentParser(description="ACCESS.AI emergency assist prototype (simulation)")
    parser.add_argument("--scenario", choices=["fall", "voice", "inactivity"], default="fall")
    parser.add_argument("--mode", choices=["tap", "voice", "auto"], default="tap", help="How the user can respond to check-in")
    args = parser.parse_args()

    # Demo profile; in a real system this is set up once and can be changed anytime.
    profile = UserProfile(
        user_name="Sam",
        preferred_check_in=args.mode,
        can_speak=(args.mode in ("voice", "tap")),
        can_tap=(args.mode == "tap"),
        caregiver_name="Alex (Caregiver)",
        caregiver_channel="sms",
    )
    run_scenario(args.scenario, profile)


if __name__ == "__main__":
    random.seed(7)
    main()

