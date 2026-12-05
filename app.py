import os
import re
import time
import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM CSS (ANIMATIONS, GLASSMORPHISM & TACTILE BUTTONS)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Play-Store Review • Sentiment Intelligence",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Animated subtle background gradient */
    .stApp {
        background: radial-gradient(circle at 12% 18%, rgba(99, 102, 241, 0.14), transparent 36%),
                    radial-gradient(circle at 88% 82%, rgba(16, 185, 129, 0.12), transparent 36%),
                    linear-gradient(135deg, #0b0f19 0%, #111827 50%, #0f172a 100%);
        color: #f8fafc;
    }

    /* Keyframe Animations */
    @keyframes fadeSlideUp {
        0% { opacity: 0; transform: translateY(18px); }
        100% { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.45); }
        50% { box-shadow: 0 0 22px 4px rgba(99, 102, 241, 0.25); }
    }

    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }

    /* Hero Header Card */
    .hero-card {
        background: rgba(30, 41, 59, 0.55);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 20px;
        padding: 1.8rem 2.2rem;
        margin-bottom: 1.5rem;
        animation: fadeSlideUp 0.6s ease-out;
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.35);
    }

    .hero-badge {
        display: inline-block;
        background: linear-gradient(90deg, rgba(99,102,241,0.25), rgba(16,185,129,0.25));
        border: 1px solid rgba(129, 140, 248, 0.4);
        color: #c7d2fe;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.65rem;
    }

    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ffffff 0%, #c7d2fe 50%, #6ee7b7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.2;
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.98rem;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }

    /* Metric Glass Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 1.15rem 1.3rem;
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        animation: fadeSlideUp 0.5s ease-out;
    }

    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(129, 140, 248, 0.55);
        box-shadow: 0 12px 28px rgba(79, 70, 229, 0.22);
    }

    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 600;
    }

    .metric-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 0.2rem;
    }

    .metric-delta {
        font-size: 0.8rem;
        color: #34d399;
        margin-top: 0.15rem;
    }

    /* Actionable Interactive Buttons */
    div.stButton > button {
        position: relative;
        overflow: hidden;
        border-radius: 12px !important;
        font-weight: 600 !important;
        letter-spacing: 0.02em;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        background: rgba(30, 41, 59, 0.8) !important;
        color: #f1f5f9 !important;
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }

    div.stButton > button:hover {
        transform: translateY(-2px) scale(1.015);
        border-color: #818cf8 !important;
        background: rgba(51, 65, 85, 0.95) !important;
        box-shadow: 0 8px 24px rgba(99, 102, 241, 0.35);
    }

    div.stButton > button:active {
        transform: translateY(1px) scale(0.975) !important;
        box-shadow: 0 2px 8px rgba(99, 102, 241, 0.45) !important;
    }

    /* Primary Analyze CTA Button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 50%, #0ea5e9 100%) !important;
        border: none !important;
        color: #ffffff !important;
        font-size: 1.02rem !important;
        padding: 0.65rem 1.4rem !important;
        animation: pulseGlow 3s infinite;
    }

    div.stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #4338ca 0%, #4f46e5 50%, #0284c7 100%) !important;
        box-shadow: 0 10px 28px rgba(99, 102, 241, 0.55) !important;
    }

    /* Result Verdict Cards */
    .verdict-card {
        border-radius: 18px;
        padding: 1.6rem;
        margin-top: 1rem;
        animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1);
        backdrop-filter: blur(12px);
    }

    .verdict-positive {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.35));
        border: 1px solid rgba(52, 211, 153, 0.5);
        box-shadow: 0 12px 32px rgba(16, 185, 129, 0.18);
    }

    .verdict-negative {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.18), rgba(136, 19, 55, 0.35));
        border: 1px solid rgba(251, 113, 133, 0.5);
        box-shadow: 0 12px 32px rgba(244, 63, 94, 0.18);
    }

    .verdict-uncertain {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.18), rgba(120, 53, 15, 0.35));
        border: 1px solid rgba(251, 191, 36, 0.5);
        box-shadow: 0 12px 32px rgba(245, 158, 11, 0.18);
    }

    /* Animated Progress Bar Fill */
    .prob-track {
        width: 100%;
        height: 12px;
        background: rgba(15, 23, 42, 0.75);
        border-radius: 999px;
        overflow: hidden;
        margin: 0.45rem 0 0.85rem 0;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }

    .prob-fill-pos {
        height: 100%;
        background: linear-gradient(90deg, #10b981, #34d399, #6ee7b7);
        border-radius: 999px;
        transition: width 0.7s cubic-bezier(0.22, 1, 0.36, 1);
    }

    .prob-fill-neg {
        height: 100%;
        background: linear-gradient(90deg, #e11d48, #fb7185, #fda4af);
        border-radius: 999px;
        transition: width 0.7s cubic-bezier(0.22, 1, 0.36, 1);
    }

    /* Token Pill Badges */
    .token-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        margin: 0.2rem;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 600;
        font-family: monospace;
    }

    .token-pos {
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(52, 211, 153, 0.4);
        color: #6ee7b7;
    }

    .token-neg {
        background: rgba(244, 63, 94, 0.16);
        border: 1px solid rgba(251, 113, 133, 0.4);
        color: #fda4af;
    }

    /* TextArea Polish */
    .stTextArea textarea {
        background-color: rgba(15, 23, 42, 0.75) !important;
        border: 1px solid rgba(148, 163, 184, 0.28) !important;
        border-radius: 14px !important;
        color: #f8fafc !important;
        font-size: 1rem !important;
        transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }

    .stTextArea textarea:focus {
        border-color: #818cf8 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. WEB AUDIO API CLICK & FEEDBACK SOUND ENGINE + RIPPLE EFFECTS
# -----------------------------------------------------------------------------
def inject_sound_and_ripple_engine(sound_enabled: bool = True):
    """
    Injects a zero-dependency Web Audio API synthesizer into the parent DOM so
    every button click triggers a crisp mechanical click + visual ripple wave,
    and provides window.__playResultChime() for prediction results.
    """
    enabled_js = "true" if sound_enabled else "false"
    components.html(
        f"""
        <script>
        (function() {{
            const parentWin = window.parent;
            const parentDoc = parentWin.document;
            parentWin.__soundEnabled = {enabled_js};

            if (!parentWin.__audioCtx) {{
                const AudioContext = parentWin.AudioContext || parentWin.webkitAudioContext;
                if (AudioContext) {{
                    parentWin.__audioCtx = new AudioContext();
                }}
            }}

            function playClickSound(isPrimary) {{
                if (!parentWin.__soundEnabled || !parentWin.__audioCtx) return;
                const ctx = parentWin.__audioCtx;
                if (ctx.state === 'suspended') ctx.resume();

                const now = ctx.currentTime;
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();

                osc.type = isPrimary ? 'triangle' : 'sine';
                osc.frequency.setValueAtTime(isPrimary ? 620 : 480, now);
                osc.frequency.exponentialRampToValueAtTime(isPrimary ? 180 : 140, now + 0.055);

                gain.gain.setValueAtTime(0.14, now);
                gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);

                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.start(now);
                osc.stop(now + 0.065);
            }}

            parentWin.__playResultChime = function(type) {{
                if (!parentWin.__soundEnabled || !parentWin.__audioCtx) return;
                const ctx = parentWin.__audioCtx;
                if (ctx.state === 'suspended') ctx.resume();

                const now = ctx.currentTime;
                const notes = type === 'positive'
                    ? [523.25, 659.25, 783.99]   // C5 -> E5 -> G5 uplifting chord
                    : type === 'negative'
                    ? [349.23, 277.18]           // F4 -> C#4 descending alert
                    : [440.00, 493.88];          // A4 -> B4 neutral chime

                notes.forEach((freq, idx) => {{
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = 'sine';
                    const start = now + idx * 0.075;
                    osc.frequency.setValueAtTime(freq, start);
                    gain.gain.setValueAtTime(0.11, start);
                    gain.gain.exponentialRampToValueAtTime(0.001, start + 0.22);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(start);
                    osc.stop(start + 0.23);
                }});
            }};

            function createRipple(btn, e) {{
                const rect = btn.getBoundingClientRect();
                const ripple = parentDoc.createElement('span');
                const size = Math.max(rect.width, rect.height);
                ripple.style.width = ripple.style.height = size + 'px';
                ripple.style.left = (e.clientX - rect.left - size / 2) + 'px';
                ripple.style.top = (e.clientY - rect.top - size / 2) + 'px';
                ripple.style.position = 'absolute';
                ripple.style.borderRadius = '50%';
                ripple.style.background = 'rgba(255, 255, 255, 0.35)';
                ripple.style.transform = 'scale(0)';
                ripple.style.pointerEvents = 'none';
                ripple.style.transition = 'transform 0.45s ease-out, opacity 0.45s ease-out';
                btn.appendChild(ripple);
                requestAnimationFrame(() => {{
                    ripple.style.transform = 'scale(2.2)';
                    ripple.style.opacity = '0';
                }});
                setTimeout(() => ripple.remove(), 460);
            }}

            if (!parentWin.__clickListenerBound) {{
                parentDoc.addEventListener('pointerdown', function(e) {{
                    const btn = e.target.closest('button');
                    if (btn) {{
                        const isPrimary = btn.getAttribute('kind') === 'primary';
                        playClickSound(isPrimary);
                        createRipple(btn, e);
                    }}
                }}, true);
                parentWin.__clickListenerBound = true;
            }}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


def trigger_outcome_chime(outcome: str):
    """Plays an uplifting or alert harmonic chime after prediction completes."""
    components.html(
        f"""
        <script>
        if (window.parent && typeof window.parent.__playResultChime === 'function') {{
            window.parent.__playResultChime('{outcome}');
        }}
        </script>
        """,
        height=0,
        width=0,
    )


# -----------------------------------------------------------------------------
# 3. EXACT TRAINING PREPROCESSING & MODEL LOADING (CACHED)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_nlp_tools():
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)

    negations = {
        "no", "nor", "not", "neither", "never", "none",
        "cannot", "can't", "don't", "didn't", "doesn't", "isn't",
        "wasn't", "weren't", "haven't", "hasn't", "hadn't",
        "won't", "wouldn't", "shouldn't", "couldn't", "mustn't",
    }
    stop_words = set(stopwords.words("english")) - negations
    lemmatizer = WordNetLemmatizer()
    return stop_words, lemmatizer


@st.cache_resource
def load_artifacts(model_path: str = "model_prod.pkl"):
    artifacts = joblib.load(model_path)
    model = artifacts["model"]
    # Supports both 'vectorizer' (upgraded TF-IDF) and 'BOW' (earlier CountVectorizer)
    vectorizer = artifacts.get("vectorizer") or artifacts.get("BOW")
    vocab = getattr(vectorizer, "vocabulary_", {}) or {}
    uses_neg_scope = any(tok.startswith("neg_") for tok in vocab.keys())
    return model, vectorizer, uses_neg_scope


NEGATORS = {"not", "no", "nor", "never", "neither", "none"}

EMOJI_MAP = {
    "😍": " emoji_love ", "❤️": " emoji_love ", "♥️": " emoji_love ", "💕": " emoji_love ",
    "👍": " emoji_good ", "🔥": " emoji_great ", "😊": " emoji_happy ", "😁": " emoji_happy ",
    "😡": " emoji_angry ", "🤬": " emoji_angry ", "😠": " emoji_angry ", "👎": " emoji_bad ",
    "💩": " emoji_trash ", "😭": " emoji_sad ", "😢": " emoji_sad ", "💔": " emoji_broken ",
}


def preprocess_text(
    text: str,
    stop_words: set,
    lemmatizer: WordNetLemmatizer,
    use_neg_scope: bool = True,
) -> str:
    text = str(text).lower()
    for emo, token in EMOJI_MAP.items():
        text = text.replace(emo, token)
    text = re.sub(r"won't", "will not", text)
    text = re.sub(r"can't|cannot", "can not", text)
    text = re.sub(r"n't\b", " not", text)
    # Normalize "zero <word>" and "without [any] <word>" into "no <word>"
    text = re.sub(r"\b(zero|without\s+any|without)\s+([a-z]+)", r"no \2", text)

    if not use_neg_scope:
        # Seamless compatibility for legacy model_prod.pkl without neg_ scope tokens
        text = re.sub(
            r"\bno\s+(crash|crashes|bug|bugs|error|errors|glitch|glitches|issue|issues)\b",
            "no problem",
            text,
        )
        text = re.sub(r"[^a-z_\s]", " ", text)
        words = [
            lemmatizer.lemmatize(w)
            for w in text.split()
            if w not in stop_words and len(w) > 1
        ]
        return " ".join(words)

    # Split at clause boundaries and tag up to 2 content words following any negator
    clauses = re.split(r"[.!?,;]+", text)
    words = []
    for clause in clauses:
        clause = re.sub(r"[^a-z_\s]", " ", clause)
        negate_next = 0
        for w in clause.split():
            if w in stop_words or len(w) <= 1:
                continue
            lemma = lemmatizer.lemmatize(w)
            if lemma in NEGATORS:
                words.append(lemma)
                negate_next = 2
            elif negate_next > 0:
                words.append(f"neg_{lemma}")
                negate_next -= 1
            else:
                words.append(lemma)
    return " ".join(words)


def explain_top_features(cleaned_text: str, model, vectorizer, top_k: int = 6):
    """Returns the top positive and negative n-grams present in the input review."""
    vec = vectorizer.transform([cleaned_text])
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    nonzero_indices = vec.nonzero()[1]

    contributions = []
    for idx in nonzero_indices:
        score = vec[0, idx] * coefs[idx]
        contributions.append((feature_names[idx], float(score)))

    pos_tokens = sorted([c for c in contributions if c[1] > 0], key=lambda x: -x[1])[:top_k]
    neg_tokens = sorted([c for c in contributions if c[1] < 0], key=lambda x: x[1])[:top_k]
    return pos_tokens, neg_tokens


def clear_review_input():
    """Callback executed before rerun so Streamlit never raises StreamlitWidgetAlreadyInstantiatedError."""
    st.session_state["review_input"] = ""


# -----------------------------------------------------------------------------
# 4. SIDEBAR CONTROLS & MODEL METRICS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    sound_on = st.toggle("🔊 Interactive Click & Result Sounds", value=True)
    uncertain_zone = st.slider(
        "⚖️ Mixed / Uncertain Band",
        min_value=0.0,
        max_value=0.20,
        value=0.10,
        step=0.02,
        help="Reviews with positive probability within 50% ± this margin are flagged as Mixed/Uncertain.",
    )

    st.markdown("---")
    st.markdown("### 📊 Production Model Specs")
    st.markdown(
        """
- **Dataset:** 200k Play Store Reviews (20 Apps)
- **Vectorizer:** Bigram TF-IDF `(1, 2)` • 30k features
- **Classifier:** Balanced Logistic Regression
- **Test Accuracy:** `90.28%`
- **Negative Recall:** `88.0%` • **Macro F1:** `0.88`
        """
    )
    st.markdown("---")
    st.caption("Built with Scikit-Learn, NLTK & Streamlit")

inject_sound_and_ripple_engine(sound_on)

# Load model & NLTK resources
try:
    stop_words, lemmatizer = load_nlp_tools()
    model, vectorizer, uses_neg_scope = load_artifacts("model_prod.pkl")
except FileNotFoundError:
    st.error(
        "⚠️ **`model_prod.pkl` not found!** Place `model_prod.pkl` in the same folder as `app.py` and refresh."
    )
    st.stop()


# -----------------------------------------------------------------------------
# 5. HERO HEADER & KPI STRIP
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <span class="hero-badge">⚡ REAL-TIME NLP SENTIMENT ENGINE</span>
        <h1 class="hero-title">Play-Store Review — App Review Sentiment Analyzer</h1>
        <p class="hero-subtitle">
            Powered by Bigram TF-IDF &amp; Balanced Logistic Regression trained on 194,666 Google Play Store reviews.
            Captures negations, contractions, and sentiment emojis in milliseconds.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Validation Accuracy</div>'
        '<div class="metric-value">90.28%</div><div class="metric-delta">▲ +15.1% vs 5-class</div></div>',
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Negative Recall</div>'
        '<div class="metric-value">88.0%</div><div class="metric-delta">▲ Balanced class weights</div></div>',
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Vocabulary Size</div>'
        '<div class="metric-value">30,000</div><div class="metric-delta">Unigrams + Bigrams</div></div>',
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Inference Latency</div>'
        '<div class="metric-value">&lt; 5 ms</div><div class="metric-delta">CPU-optimized sparse matrix</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 6. MAIN INTERACTIVE TABS
# -----------------------------------------------------------------------------
tab_single, tab_batch, tab_arch = st.tabs(
    ["🔍 Live Review Inspector", "📂 Batch CSV Analyzer", "🧠 How It Works"]
)

# === TAB 1: SINGLE REVIEW INSPECTOR ===
with tab_single:
    if "review_input" not in st.session_state:
        st.session_state.review_input = ""

    st.markdown("#### ⚡ Quick Test Presets (Click to Load)")
    p1, p2, p3, p4 = st.columns(4)
    if p1.button("😍 Praise & Smooth UX", use_container_width=True):
        st.session_state.review_input = "Super smooth interface, works fast without any lag! Best app on my phone 😍"
    if p2.button("😡 Crash & Bug Report", use_container_width=True):
        st.session_state.review_input = "Worst update ever! App keeps crashing on startup and drains battery fast 😡"
    if p3.button("🔄 Negation & Contraction", use_container_width=True):
        st.session_state.review_input = "Not good at all, I don't like the new layout and there are too many ads."
    if p4.button("✨ Double-Negative Praise", use_container_width=True):
        st.session_state.review_input = "Not bad at all! Runs smoothly with no ads and zero crashes."

    user_review = st.text_area(
        "Enter or paste any Play Store user review below:",
        key="review_input",
        height=130,
        placeholder="Example: The dark mode update looks clean, though notifications are slightly delayed...",
    )

    c_btn1, c_btn2, _ = st.columns([1.4, 0.8, 3.8])
    analyze_clicked = c_btn1.button("🚀 Analyze Sentiment", type="primary", use_container_width=True)
    c_btn2.button("🧹 Clear", on_click=clear_review_input, use_container_width=True)

    if analyze_clicked:
        if not user_review.strip():
            st.warning("Please enter a review or click one of the preset buttons above.")
        else:
            with st.spinner("Vectorizing n-grams & computing class probabilities..."):
                time.sleep(0.18)  # Brief visual feedback for smooth transition
                cleaned = preprocess_text(user_review, stop_words, lemmatizer, use_neg_scope=uses_neg_scope)

            if not cleaned:
                st.info(
                    "🌐 No English sentiment tokens or mapped emojis were detected after cleaning. "
                    "Please enter an English app review."
                )
            else:
                vec = vectorizer.transform([cleaned])
                probs = model.predict_proba(vec)[0]
                neg_prob, pos_prob = float(probs[0]), float(probs[1])

                low_bound = 0.50 - uncertain_zone
                high_bound = 0.50 + uncertain_zone

                if low_bound <= pos_prob <= high_bound:
                    verdict_class = "verdict-uncertain"
                    verdict_icon = "⚖️"
                    verdict_title = "MIXED / UNCERTAIN SENTIMENT"
                    verdict_desc = "The review contains balanced positive and negative cues near the decision boundary."
                    conf_pct = max(pos_prob, neg_prob) * 100
                    trigger_outcome_chime("uncertain")
                elif pos_prob > high_bound:
                    verdict_class = "verdict-positive"
                    verdict_icon = "✅"
                    verdict_title = "POSITIVE SENTIMENT"
                    verdict_desc = "Users express satisfaction, smooth performance, or praise for app features."
                    conf_pct = pos_prob * 100
                    trigger_outcome_chime("positive")
                else:
                    verdict_class = "verdict-negative"
                    verdict_icon = "🚨"
                    verdict_title = "NEGATIVE SENTIMENT"
                    verdict_desc = "Users report bugs, crashes, intrusive ads, or dissatisfaction."
                    conf_pct = neg_prob * 100
                    trigger_outcome_chime("negative")

                st.markdown(
                    f"""
                    <div class="verdict-card {verdict_class}">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
                            <div>
                                <div style="font-size:0.82rem; letter-spacing:0.08em; opacity:0.85; font-weight:700;">MODEL PREDICTION</div>
                                <div style="font-size:1.75rem; font-weight:800; margin-top:0.15rem;">{verdict_icon} {verdict_title}</div>
                                <div style="color:#cbd5e1; font-size:0.92rem; margin-top:0.25rem;">{verdict_desc}</div>
                            </div>
                            <div style="text-align:right;">
                                <div style="font-size:0.8rem; opacity:0.85; font-weight:600;">CONFIDENCE SCORE</div>
                                <div style="font-size:2.1rem; font-weight:800;">{conf_pct:.1f}%</div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Probability Bars & N-Gram Feature Attribution
                col_prob, col_tokens = st.columns([1, 1])

                with col_prob:
                    st.markdown("##### 📈 Class Probability Breakdown")
                    st.markdown(
                        f"""
                        <div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600;">
                            <span>Positive (4–5★)</span><span>{pos_prob*100:.1f}%</span>
                        </div>
                        <div class="prob-track"><div class="prob-fill-pos" style="width:{pos_prob*100:.1f}%;"></div></div>

                        <div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600;">
                            <span>Negative (1–2★)</span><span>{neg_prob*100:.1f}%</span>
                        </div>
                        <div class="prob-track"><div class="prob-fill-neg" style="width:{neg_prob*100:.1f}%;"></div></div>
                        """,
                        unsafe_allow_html=True,
                    )

                with col_tokens:
                    st.markdown("##### 🔎 Key N-Grams Driving Decision")
                    pos_tokens, neg_tokens = explain_top_features(cleaned, model, vectorizer)
                    pills_html = ""
                    for tok, score in pos_tokens:
                        pills_html += f'<span class="token-pill token-pos">+{score:.2f} • {tok}</span>'
                    for tok, score in neg_tokens:
                        pills_html += f'<span class="token-pill token-neg">{score:.2f} • {tok}</span>'

                    if pills_html:
                        st.markdown(pills_html, unsafe_allow_html=True)
                    else:
                        st.caption("No high-weight vocabulary terms matched in this snippet.")

                with st.expander("🛠️ View Preprocessed Text Sent to TF-IDF"):
                    st.code(cleaned, language="text")


# === TAB 2: BATCH CSV ANALYZER ===
with tab_batch:
    st.markdown("#### 📂 Bulk Score Play Store Reviews from CSV")
    st.caption("Upload any CSV file containing a text column (such as `content` or `review`).")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(batch_df):,}** rows and **{len(batch_df.columns)}** columns.")

        default_idx = list(batch_df.columns).index("content") if "content" in batch_df.columns else 0
        text_col = st.selectbox("Select the review text column:", batch_df.columns, index=default_idx)

        if st.button("⚡ Run Batch Sentiment Scoring", type="primary"):
            with st.spinner("Cleaning and scoring all reviews..."):
                cleaned_series = batch_df[text_col].fillna("").apply(
                    lambda x: preprocess_text(x, stop_words, lemmatizer, use_neg_scope=uses_neg_scope)
                )
                vecs = vectorizer.transform(cleaned_series)
                probs = model.predict_proba(vecs)
                pos_probs = probs[:, 1]

                labels = np.where(
                    np.abs(pos_probs - 0.5) <= uncertain_zone,
                    "Mixed / Uncertain",
                    np.where(pos_probs > 0.5, "Positive", "Negative"),
                )

                result_df = batch_df.copy()
                result_df["predicted_sentiment"] = labels
                result_df["positive_probability"] = np.round(pos_probs * 100, 2)
                result_df["confidence_pct"] = np.round(np.max(probs, axis=1) * 100, 2)

            trigger_outcome_chime("positive")

            # Summary Metrics
            pos_count = int((result_df["predicted_sentiment"] == "Positive").sum())
            neg_count = int((result_df["predicted_sentiment"] == "Negative").sum())
            mix_count = int((result_df["predicted_sentiment"] == "Mixed / Uncertain").sum())

            b1, b2, b3 = st.columns(3)
            b1.metric("✅ Positive Reviews", f"{pos_count:,}", f"{pos_count/len(result_df)*100:.1f}%")
            b2.metric("🚨 Negative Reviews", f"{neg_count:,}", f"{neg_count/len(result_df)*100:.1f}%")
            b3.metric("⚖️ Mixed / Uncertain", f"{mix_count:,}", f"{mix_count/len(result_df)*100:.1f}%")

            st.bar_chart(result_df["predicted_sentiment"].value_counts())
            st.dataframe(result_df.head(50), use_container_width=True)

            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Scored CSV Report",
                data=csv_bytes,
                file_name="scored_playstore_reviews.csv",
                mime="text/csv",
                use_container_width=True,
            )


# === TAB 3: ARCHITECTURE & INTERVIEW NOTES ===
with tab_arch:
    st.markdown("#### 🧠 End-to-End Machine Learning Pipeline")
    st.markdown(
        """
1. **Target Formulation:** Filtered out noisy 3-star mixed reviews (5% of raw data) and mapped `1–2★` to **Negative (0)** and `4–5★` to **Positive (1)** across 20 Google Play Store apps (`194,666` clean reviews).
2. **Negation-Preserving NLP Cleaning:** Expanded contractions (`don't` $\\rightarrow$ `do not`), mapped high-signal emojis (`😍`, `😡`) to tokens, retained negation stopwords (`not`, `no`, `never`), and tagged negated words (`neg_`) so negated complaints (`no neg_ad`, `no neg_crash`) never trigger raw negative unigrams.
3. **Bigram TF-IDF Feature Engineering:** Extracted top `30,000` unigrams and bigrams (`ngram_range=(1, 2)`, `sublinear_tf=True`) strictly on training splits to prevent data leakage.
4. **Balanced Logistic Regression:** Applied `class_weight="balanced"` to offset the 72.5% positive skew, lifting negative-complaint recall to **88%** and achieving **90.28% overall accuracy**.
        """
    )
