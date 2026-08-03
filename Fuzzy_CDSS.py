"""
Fuzzy Logic-Based Clinical Decision Support System (CDSS)

A Streamlit web application that assesses patient risk from vital signs using
hand-rolled Mamdani fuzzy inference (no scikit-fuzzy or external fuzzy libraries).

Author: Clinical Decision System
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import streamlit as st
from io import BytesIO

# Pillow is used to render the downloadable report as an image (PNG)
try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None
    ImageDraw = None
    ImageFont = None

# =============================================================================
# STEP 1: CORE MATHEMATICAL FUNCTIONS
# =============================================================================


def trimf(x: float, abc: tuple[float, float, float]) -> float:
    """
    Triangular membership function.

    Parameters
    ----------
    x : float
        Input value to evaluate.
    abc : tuple of (a, b, c)
        Left foot, peak, and right foot of the triangle.

    Returns
    -------
    float
        Membership degree in [0.0, 1.0].
    """
    a, b, c = abc
    if x <= a or x >= c:
        return 0.0
    if a < x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    return (c - x) / (c - b) if c != b else 1.0


def trapmf(x: float, abcd: tuple[float, float, float, float]) -> float:
    """
    Trapezoidal membership function.

    Parameters
    ----------
    x : float
        Input value to evaluate.
    abcd : tuple of (a, b, c, d)
        Left foot, left shoulder, right shoulder, and right foot.

    Returns
    -------
    float
        Membership degree in [0.0, 1.0].
    """
    a, b, c, d = abcd
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a) if b != a else 1.0
    return (d - x) / (d - c) if d != c else 1.0


# =============================================================================
# STEP 2: FUZZIFICATION LAYER
# =============================================================================

# Clinical membership function definitions (boundaries in standard units).
HR_MF = {
    "low": (40.0, 55.0, 70.0),
    "normal": (65.0, 80.0, 95.0),
    "high": (90.0, 115.0, 160.0),
}

BP_MF = {
    "low": (70.0, 90.0, 105.0),
    "normal": (100.0, 120.0, 135.0),
    "high": (130.0, 150.0, 190.0),
}

SPO2_MF = {
    "low": (80.0, 88.0, 94.0),
    "normal": (93.0, 97.0, 100.0),
}


def fuzzify_inputs(hr: float, bp: float, spo2: float) -> dict[str, dict[str, float]]:
    """
    Convert crisp vital signs into fuzzy membership grades.

    Parameters
    ----------
    hr : float
        Heart rate in beats per minute (BPM).
    bp : float
        Systolic blood pressure in mmHg.
    spo2 : float
        Oxygen saturation as a percentage (%).

    Returns
    -------
    dict
        Nested dictionary: {vital: {linguistic_label: membership_value}}.
    """
    return {
        "heart_rate": {
            "low": trimf(hr, HR_MF["low"]),
            "normal": trimf(hr, HR_MF["normal"]),
            "high": trimf(hr, HR_MF["high"]),
        },
        "blood_pressure": {
            "low": trimf(bp, BP_MF["low"]),
            "normal": trimf(bp, BP_MF["normal"]),
            "high": trimf(bp, BP_MF["high"]),
        },
        "spo2": {
            "low": trimf(spo2, SPO2_MF["low"]),
            "normal": trimf(spo2, SPO2_MF["normal"]),
        },
    }


# =============================================================================
# STEP 3: RULE BASE & INFERENCE ENGINE
# =============================================================================

# Output risk membership functions on universe [0, 100].
RISK_OUTPUT_MF = {
    "low": (0.0, 0.0, 20.0, 35.0),       # trapezoid
    "medium": (25.0, 50.0, 75.0),         # triangle
    "high": (65.0, 80.0, 100.0, 100.0),   # trapezoid
}


def _risk_membership(label: str, x: float) -> float:
    """Evaluate output risk membership at a given crisp score."""
    params = RISK_OUTPUT_MF[label]
    if label == "medium":
        return trimf(x, params)  # type: ignore[arg-type]
    return trapmf(x, params)  # type: ignore[arg-type]


def evaluate_rules(fuzz_vals: dict[str, dict[str, float]]) -> tuple[dict[str, float], list[str]]:
    """
    Apply Mamdani fuzzy rules and aggregate activations per risk category.

    Uses ``min()`` for fuzzy AND (antecedent intersection) and ``max()`` to
    combine rules that share the same consequent.

    Parameters
    ----------
    fuzz_vals : dict
        Fuzzified input memberships from ``fuzzify_inputs``.

    Returns
    -------
    tuple
        (aggregated_output_strengths, reasons)
        - aggregated_output_strengths: max activation per risk label.
        - reasons: human-readable explanations for each fired rule.
    """
    hr = fuzz_vals["heart_rate"]
    bp = fuzz_vals["blood_pressure"]
    spo2 = fuzz_vals["spo2"]

    reasons: list[str] = []
    aggregated: dict[str, float] = {"low": 0.0, "medium": 0.0, "high": 0.0}

    # Each rule: (activation_strength, risk_label, reason_text)
    rules: list[tuple[float, str, str]] = [
        (
            min(spo2["low"], hr["high"]),
            "high",
            "Oxygen saturation is low while heart rate is elevated (compensatory tachycardia).",
        ),
        (
            min(spo2["low"], bp["low"]),
            "high",
            "Low oxygen saturation combined with hypotension suggests critical perfusion compromise.",
        ),
        (
            spo2["low"],
            "high",
            "Oxygen saturation is in the low range, indicating potential hypoxemia.",
        ),
        (
            min(hr["high"], bp["high"]),
            "high",
            "Both heart rate and blood pressure are elevated, suggesting hemodynamic stress.",
        ),
        (
            min(hr["high"], bp["high"], spo2["normal"]),
            "high",
            "Hypertensive tachycardia detected despite adequate oxygen saturation.",
        ),
        (
            min(bp["low"], hr["high"]),
            "medium",
            "Tachycardia with low blood pressure may indicate early hemodynamic instability.",
        ),
        (
            min(hr["high"], bp["normal"]),
            "medium",
            "Heart rate is elevated while blood pressure remains within normal limits.",
        ),
        (
            min(bp["high"], spo2["normal"]),
            "medium",
            "Blood pressure is elevated with otherwise normal oxygen saturation.",
        ),
        (
            min(hr["low"], bp["low"]),
            "medium",
            "Bradycardia combined with hypotension warrants closer monitoring.",
        ),
        (
            min(spo2["low"], hr["normal"]),
            "medium",
            "Reduced oxygen saturation with a normal heart rate suggests moderate respiratory concern.",
        ),
        (
            min(hr["normal"], bp["normal"], spo2["normal"]),
            "low",
            "All vital signs are within normal fuzzy ranges.",
        ),
        (
            min(hr["normal"], spo2["normal"]),
            "low",
            "Heart rate and oxygen saturation are both in the normal range.",
        ),
        (
            min(hr["low"], spo2["normal"], bp["normal"]),
            "low",
            "Bradycardia is present but blood pressure and oxygen saturation remain stable.",
        ),
    ]

    for activation, risk_label, reason in rules:
        if activation > 0.0:
            aggregated[risk_label] = max(aggregated[risk_label], activation)
            reasons.append(reason)

    # De-duplicate reasons while preserving order.
    seen: set[str] = set()
    unique_reasons: list[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            unique_reasons.append(reason)

    return aggregated, unique_reasons


# =============================================================================
# STEP 4: DEFUZZIFICATION & CATEGORIZATION
# =============================================================================


def defuzzify_centroid(agg_out: dict[str, float], num_points: int = 500) -> float:
    """
    Compute a crisp risk score using the centroid (center of gravity) method.

    Builds the aggregated output membership curve by clipping each output
    fuzzy set at its rule activation strength, then applies numerical integration.

    Parameters
    ----------
    agg_out : dict
        Aggregated rule strengths keyed by risk label (low, medium, high).
    num_points : int
        Number of sample points for numerical integration.

    Returns
    -------
    float
        Crisp risk score in [0, 100].
    """
    universe = np.linspace(0.0, 100.0, num_points)
    combined = np.zeros_like(universe)

    for label, strength in agg_out.items():
        if strength <= 0.0:
            continue
        for i, x in enumerate(universe):
            combined[i] = max(combined[i], min(strength, _risk_membership(label, float(x))))

    if hasattr(np, "trapezoid"):
        numerator = np.trapezoid(universe * combined, universe)
        denominator = np.trapezoid(combined, universe)
    else:
        numerator = np.trapz(universe * combined, universe)
        denominator = np.trapz(combined, universe)

    if denominator == 0.0:
        return 50.0  # Neutral fallback when no rules fire.

    return float(np.clip(numerator / denominator, 0.0, 100.0))


def get_linguistic_risk(score: float) -> str:
    """
    Map a numeric risk score to a linguistic category.

    Parameters
    ----------
    score : float
        Crisp risk percentage (0–100).

    Returns
    -------
    str
        One of ``LOW RISK``, ``MEDIUM RISK``, or ``HIGH RISK``.
    """
    if score < 35.0:
        return "LOW RISK"
    if score < 65.0:
        return "MEDIUM RISK"
    return "HIGH RISK"


def run_cdss(hr: float, bp: float, spo2: float) -> tuple[float, str, list[str]]:
    """
    End-to-end CDSS pipeline: fuzzify → infer → defuzzify → categorize.

    Returns
    -------
    tuple
        (risk_score, linguistic_risk, reasons)
    """
    fuzz_vals = fuzzify_inputs(hr, bp, spo2)
    agg_out, reasons = evaluate_rules(fuzz_vals)
    score = defuzzify_centroid(agg_out)
    label = get_linguistic_risk(score)

    if not reasons:
        reasons = ["No specific clinical rules were strongly activated for this profile."]

    return score, label, reasons


def get_recommendations(label: str, reasons: list[str]) -> list[str]:
    """
    Generate clinical-style recommendations from risk tier and fired rules.

    Returns
    -------
    list[str]
        Actionable recommendation strings for the patient report.
    """
    recommendations: list[str] = []

    if label == "HIGH RISK":
        recommendations.extend([
            "Seek immediate medical evaluation or emergency care.",
            "Continuous vital-sign monitoring is strongly advised.",
            "Notify the attending clinician without delay.",
        ])
    elif label == "MEDIUM RISK":
        recommendations.extend([
            "Schedule a prompt clinical review within the next few hours.",
            "Repeat vital-sign measurements every 15–30 minutes.",
            "Watch for worsening symptoms such as breathlessness or chest pain.",
        ])
    else:
        recommendations.extend([
            "Continue routine monitoring of vital signs.",
            "Maintain hydration, rest, and standard care practices.",
            "Reassess if any new symptoms develop.",
        ])

    reason_hints = {
        "hypoxemia": "Administer supplemental oxygen if clinically indicated and reassess SpO₂.",
        "oxygen saturation": "Evaluate airway, breathing, and circulation; consider pulse oximetry trending.",
        "blood pressure": "Review hemodynamic status and consider fluid balance assessment.",
        "heart rate": "Obtain a 12-lead ECG if tachycardia or bradycardia persists.",
        "hypotension": "Assess for signs of shock and consider IV access preparation.",
        "tachycardia": "Investigate pain, fever, dehydration, or arrhythmia as contributing factors.",
    }

    for reason in reasons:
        lower = reason.lower()
        for keyword, hint in reason_hints.items():
            if keyword in lower and hint not in recommendations:
                recommendations.append(hint)

    return recommendations


def build_report_text(
    patient_name: str,
    hr: float,
    bp: float,
    spo2: float,
    score: float,
    label: str,
    reasons: list[str],
    recommendations: list[str],
) -> str:
    """Build a plain-text clinical assessment report for download."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 60,
        "FUZZY LOGIC CLINICAL DECISION SUPPORT REPORT",
        "=" * 60,
        "",
        f"Patient Name   : {patient_name or 'Not provided'}",
        f"Generated On   : {timestamp}",
        "",
        "-" * 60,
        "VITAL SIGNS",
        "-" * 60,
        f"Heart Rate (BPM)              : {hr:.0f}",
        f"Systolic Blood Pressure (mmHg): {bp:.0f}",
        f"Oxygen Saturation SpO2 (%)    : {spo2:.0f}",
        "",
        "-" * 60,
        "RISK ASSESSMENT",
        "-" * 60,
        f"Risk Category : {label}",
        f"Risk Score    : {score:.1f}%",
        "",
        "-" * 60,
        "REASONS / SYSTEM RATIONALE",
        "-" * 60,
    ]
    for reason in reasons:
        lines.append(f"  • {reason}")

    lines.extend(["", "-" * 60, "RECOMMENDATIONS", "-" * 60])
    for rec in recommendations:
        lines.append(f"  • {rec}")

    lines.extend([
        "",
        "-" * 60,
        "DISCLAIMER",
        "-" * 60,
        "This report is generated for educational purposes only and does not",
        "constitute medical diagnosis or treatment advice.",
        "=" * 60,
    ])
    return "\n".join(lines)


def build_report_image(report_text: str, max_width: int = 1200, padding: int = 24) -> bytes:
    """Render the plain-text report into a PNG image and return bytes.

    Uses Pillow if available. Falls back to returning an empty bytes object
    when Pillow is not installed.
    """
    if Image is None or ImageDraw is None:
        return b""

    # Choose a monospace font if available, otherwise default.
    try:
        font = ImageFont.load_default()
        # Attempt to load a ttf if available for nicer rendering
        # Common fallback paths are avoided to keep portability.
    except Exception:
        font = None

    lines = report_text.splitlines()

    # Measure text size
    if font is None:
        font = ImageFont.load_default()

    max_line_width = 0
    line_height = font.getsize("A")[1] + 4
    for line in lines:
        w, _ = font.getsize(line)
        if w > max_line_width:
            max_line_width = w

    img_width = min(max_width, max_line_width + padding * 2)
    img_height = line_height * len(lines) + padding * 2

    img = Image.new("RGB", (img_width, img_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    y = padding
    for line in lines:
        draw.text((padding, y), line, fill=(10, 10, 10), font=font)
        y += line_height

    bio = BytesIO()
    img.save(bio, format="PNG")
    bio.seek(0)
    return bio.read()


# =============================================================================
# STEP 5: STREAMLIT USER INTERFACE
# =============================================================================

THEME_CSS = """
<style>
    /* App header layout */
    .cdss-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.25rem 0 1rem 0;
        border-bottom: 1px solid rgba(120, 120, 120, 0.25);
        margin-bottom: 1rem;
    }

    /* Top-left clinical icon */
    .top-left-icon {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 48px;
        height: 48px;
        font-size: 1.6rem;
        border-radius: 8px;
        margin-right: 0.6rem;
    }

    .cdss-subtitle {
        color: #64748b;
        font-size: 0.95rem;
        margin-top: -0.5rem;
    }

    /* Top-right navigation (Analytics / About) */
    .top-right-nav {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        justify-content: flex-end;
    }
    .nav-pill {
        padding: 0.35rem 0.7rem;
        border-radius: 999px;
        background: rgba(99,102,241,0.06);
        border: 1px solid rgba(99,102,241,0.12);
        font-weight: 700;
        font-size: 0.9rem;
        color: #374151;
    }

    /* Theme toggle pill */
    .theme-toggle-wrap {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.45rem 0.85rem;
        border-radius: 999px;
        border: 1px solid rgba(99, 102, 241, 0.35);
        background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(14,165,233,0.10));
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.15);
    }
    .theme-toggle-label {
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        color: #6366f1;
    }

    /* Input card: slightly smaller/scaled */
    .input-card {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        border: 1px solid rgba(99, 102, 241, 0.18);
        background: linear-gradient(160deg, rgba(99,102,241,0.04) 0%, rgba(255,255,255,0.02) 100%);
        margin-bottom: 0.9rem;
        font-size: 0.95rem;
    }
    .input-card-title {
        font-size: 1.0rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .input-card-desc {
        font-size: 0.84rem;
        color: #64748b;
        margin-bottom: 0.6rem;
    }

    /* Result / reasons / recommendations as boxed cards */
    .result-card, .reasons-card, .recommend-card {
        padding: 1rem 1.1rem;
        border-radius: 12px;
        border: 1px solid rgba(99, 102, 241, 0.16);
        background: linear-gradient(180deg, rgba(255,255,255,0.98), rgba(246,247,250,0.98));
        margin-bottom: 0.85rem;
        font-size: 0.95rem;
    }

    .download-wrap { text-align: right; margin-top: 0.5rem; }

    /* Risk badge */
    .risk-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.03em;
    }
    .risk-low { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    .risk-medium { background: #fef9c3; color: #854d0e; border: 1px solid #fde047; }
    .risk-high { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }

    /* Slight global downscale for compactness */
    .cdss-main { font-size: 0.95rem; }

    /* Dark theme overrides */
    .dark-mode [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    .dark-mode [data-testid="stHeader"] {
        background: rgba(15, 23, 42, 0.95);
    }
    .dark-mode .cdss-subtitle { color: #94a3b8; }
    .dark-mode .input-card-desc { color: #94a3b8; }
    .dark-mode .input-card {
        border-color: rgba(129, 140, 248, 0.35);
        background: linear-gradient(160deg, rgba(79,70,229,0.12) 0%, rgba(15,23,42,0.6) 100%);
    }
    .dark-mode .theme-toggle-wrap {
        border-color: rgba(129, 140, 248, 0.45);
        background: linear-gradient(135deg, rgba(79,70,229,0.2), rgba(14,165,233,0.12));
        box-shadow: 0 4px 18px rgba(79, 70, 229, 0.18);
    }
    .dark-mode .theme-toggle-label { color: #a5b4fc; }
    .dark-mode .risk-low { background: #14532d; color: #bbf7d0; border-color: #22c55e; }
    .dark-mode .risk-medium { background: #713f12; color: #fef08a; border-color: #eab308; }
    .dark-mode .risk-high { background: #7f1d1d; color: #fecaca; border-color: #ef4444; }

    /* Light theme polish */
    .light-mode [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
    }

    /* Hide default sidebar */
    [data-testid="stSidebar"] { display: none; }
    [data-testid="collapsedControl"] { display: none; }

    div[data-testid="stVerticalBlock"] div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px;
    }
</style>
"""


def _inject_theme(dark_mode: bool) -> None:
    """Inject global CSS and theme class."""
    theme_class = "dark-mode" if dark_mode else "light-mode"
    st.markdown(
        f'<div class="{theme_class}">{THEME_CSS}</div>',
        unsafe_allow_html=True,
    )


def _risk_badge_html(label: str) -> str:
    """Return HTML badge for risk category."""
    css = {
        "LOW RISK": "risk-low",
        "MEDIUM RISK": "risk-medium",
        "HIGH RISK": "risk-high",
    }.get(label, "risk-medium")
    return f'<span class="risk-badge {css}">{label}</span>'


def _render_header() -> None:
    """Render app title, top-left icon, top-right nav (Analytics/About), and theme toggle."""
    # Three parts: icon | title/subtitle | navigation + theme
    col_icon, col_title, col_right = st.columns([0.6, 7, 1.2])

    with col_icon:
        st.markdown('<div class="top-left-icon">⚕️</div>', unsafe_allow_html=True)

    with col_title:
        st.markdown("## Fuzzy Logic Clinical Decision Support System")
        st.markdown(
            '<p class="cdss-subtitle">Intelligent vital-sign risk stratification using Mamdani fuzzy inference</p>',
            unsafe_allow_html=True,
        )

    with col_right:
        # Navigation placed in header top-right
        # Use a compact radio; default preserved in session_state
        if "top_nav" not in st.session_state:
            st.session_state["top_nav"] = "📊 Analytics"
        try:
            # horizontal parameter available in modern Streamlit versions
            st.radio("", ("📊 Analytics", "ℹ️ About"), key="top_nav", index=0 if st.session_state["top_nav"] == "📊 Analytics" else 1, label_visibility="collapsed", horizontal=True)
        except TypeError:
            # Fallback if 'horizontal' unsupported
            st.radio("", ("📊 Analytics", "ℹ️ About"), key="top_nav", index=0 if st.session_state["top_nav"] == "📊 Analytics" else 1, label_visibility="collapsed")

        st.markdown(
            """
            <div class="theme-toggle-wrap">
                <span class="theme-toggle-label">✨ Theme</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.toggle(
            "Dark mode",
            key="dark_mode",
            help="Switch between light and dark appearance.",
        )


def _render_analytics_tab() -> None:
    """Render the Analytics tab with inputs, results, and report download."""
    st.warning(
        "**Medical Disclaimer:** For educational and demonstration purposes only. "
        "Not a substitute for professional medical judgment.",
        icon="⚠️",
    )

    st.markdown(
        """
        <div class="input-card">
            <div class="input-card-title">Patient & Health Parameters</div>
            <div class="input-card-desc">
                Enter patient details and vital signs below, then click
                <strong>Run Analysis</strong> to generate the assessment.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    row1 = st.columns([1, 1, 1, 1])
    with row1[0]:
        patient_name = st.text_input(
            "Patient Name",
            placeholder="e.g. John Doe",
            key="patient_name",
        )
    with row1[1]:
        hr = st.number_input(
            "Heart Rate (BPM)",
            min_value=40,
            max_value=200,
            value=75,
            step=1,
            key="hr_input",
        )
    with row1[2]:
        bp = st.number_input(
            "Systolic BP (mmHg)",
            min_value=60,
            max_value=220,
            value=120,
            step=1,
            key="bp_input",
        )
    with row1[3]:
        spo2 = st.number_input(
            "SpO₂ (%)",
            min_value=70,
            max_value=100,
            value=98,
            step=1,
            key="spo2_input",
        )

    run_col, _ = st.columns([1, 3])
    with run_col:
        run_clicked = st.button("Run Analysis", type="primary", use_container_width=True)

    if run_clicked:
        score, label, reasons = run_cdss(float(hr), float(bp), float(spo2))
        recommendations = get_recommendations(label, reasons)
        st.session_state["analysis_result"] = {
            "patient_name": patient_name.strip(),
            "hr": float(hr),
            "bp": float(bp),
            "spo2": float(spo2),
            "score": score,
            "label": label,
            "reasons": reasons,
            "recommendations": recommendations,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    result = st.session_state.get("analysis_result")
    if not result:
        st.info("Enter health parameters and click **Run Analysis** to view results.")
        return

    # Wrap results in a boxed card for visual grouping
    st.markdown('<div class="result-card cdss-main">', unsafe_allow_html=True)

    st.divider()
    st.subheader("Assessment Results")

    meta_col, risk_col, score_col = st.columns([2, 2, 2])
    with meta_col:
        st.markdown("**Patient**")
        st.write(result["patient_name"] or "Not provided")
        st.caption(f"Assessed at {result['timestamp']}")
    with risk_col:
        st.markdown("**Risk Category**")
        st.markdown(_risk_badge_html(result["label"]), unsafe_allow_html=True)
    with score_col:
        st.markdown("**Risk Score**")
        st.metric(label="Crisp Score", value=f"{result['score']:.1f}%")

    st.markdown("**Vitals Used**")
    v1, v2, v3 = st.columns(3)
    v1.metric("Heart Rate", f"{result['hr']:.0f} BPM")
    v2.metric("Systolic BP", f"{result['bp']:.0f} mmHg")
    v3.metric("SpO₂", f"{result['spo2']:.0f} %")

    st.divider()
    st.subheader("Reasons / System Rationale")
    st.markdown('<div class="reasons-card">', unsafe_allow_html=True)
    for reason in result["reasons"]:
        st.markdown(f"- {reason}")
    st.markdown('</div>', unsafe_allow_html=True)

    st.subheader("Recommendations")
    st.markdown('<div class="recommend-card">', unsafe_allow_html=True)
    for rec in result["recommendations"]:
        st.markdown(f"- ✅ {rec}")
    st.markdown('</div>', unsafe_allow_html=True)

    report_text = build_report_text(
        patient_name=result["patient_name"],
        hr=result["hr"],
        bp=result["bp"],
        spo2=result["spo2"],
        score=result["score"],
        label=result["label"],
        reasons=result["reasons"],
        recommendations=result["recommendations"],
    )
    safe_name = (result["patient_name"] or "patient").replace(" ", "_")

    # Attempt to provide an image (PNG) download of the report. Fall back to text if image generation unavailable.
    img_bytes = b""
    try:
        img_bytes = build_report_image(report_text)
    except Exception:
        img_bytes = b""

    if img_bytes:
        st.markdown('<div class="download-wrap">', unsafe_allow_html=True)
        st.download_button(
            label="Download Report (PNG)",
            data=img_bytes,
            file_name=f"cdss_report_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            mime="image/png",
            use_container_width=False,
            key="download_png",
        )
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.download_button(
            label="Download Report (TXT)",
            data=report_text,
            file_name=f"cdss_report_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=False,
        )

    # Close boxed results wrapper
    st.markdown('</div>', unsafe_allow_html=True)


def _render_about_tab() -> None:
    """Render educational content about fuzzy logic and this application."""
    st.subheader("What is Fuzzy Logic?")
    st.markdown(
        """
        **Fuzzy logic** is a form of reasoning designed to handle uncertainty and imprecision —
        situations where boundaries are not strictly "true" or "false."

        In clinical medicine, vital signs rarely fall into perfectly crisp categories.
        A heart rate of **89 BPM** may be *partially normal* and *partially elevated*.
        Fuzzy logic captures this using **membership functions** that assign degrees
        of belonging (0.0 to 1.0) to linguistic terms such as *Low*, *Normal*, and *High*.
        """
    )

    st.subheader("How This Application Works")
    st.markdown(
        """
        This Clinical Decision Support System (CDSS) follows a classic **Mamdani fuzzy inference**
        pipeline implemented entirely in Python and NumPy:
        """
    )

    st.markdown(
        """
        | Step | Process | Description |
        |------|---------|-------------|
        | **1. Fuzzification** | Convert crisp vitals → fuzzy sets | Heart rate, blood pressure, and SpO₂ are mapped to membership grades (e.g., HR = 0.7 Normal, 0.3 High). |
        | **2. Rule Evaluation** | Apply IF–THEN clinical rules | Rules combine inputs using fuzzy **AND** (`min`) and aggregate outputs using fuzzy **OR** (`max`). |
        | **3. Defuzzification** | Centroid method | Aggregated fuzzy risk sets are converted to a single crisp score (0–100%). |
        | **4. Categorization** | Linguistic label | The score maps to **LOW**, **MEDIUM**, or **HIGH RISK** with textual rationale and recommendations. |
        """
    )

    st.subheader("Clinical Inputs & Rules")
    st.markdown(
        """
        - **Heart Rate (BPM):** Low / Normal / High
        - **Systolic Blood Pressure (mmHg):** Low / Normal / High
        - **Oxygen Saturation SpO₂ (%):** Low / Normal

        The rule base contains clinically motivated combinations — for example:
        *"IF SpO₂ is Low AND Heart Rate is High THEN Risk is High"* — reflecting
        compensatory tachycardia in hypoxemia.

        Every fired rule is recorded and displayed as a **Reason**, ensuring the system
        remains transparent and explainable.
        """
    )

    st.subheader("Technology Stack")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            **Core Engine**
            - Python 3
            - NumPy (numerical integration)
            - Custom membership functions (no scikit-fuzzy)
            """
        )
    with col_b:
        st.markdown(
            """
            **User Interface**
            - Streamlit
            - Text-based risk output
            - Downloadable patient reports
            """
        )

    st.info(
        "This system is intended for **education and demonstration** only. "
        "Always consult qualified healthcare professionals for real clinical decisions.",
        icon="ℹ️",
    )


def main() -> None:
    """Render the Streamlit CDSS application."""
    st.set_page_config(
        page_title="Fuzzy Logic CDSS",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="collapsed",
        menu_items={},
    )

    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = False

    _inject_theme(st.session_state["dark_mode"])
    _render_header()

    # Use header-level navigation (top-right) to choose tab
    nav_choice = st.session_state.get("top_nav", "📊 Analytics")
    if nav_choice == "📊 Analytics":
        _render_analytics_tab()
    else:
        _render_about_tab()


if __name__ == "__main__":
    main()
