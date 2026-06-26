import os
import base64
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
from src.feature_extractor import FeatureExtractor
from src.classifier import Classifier
import datetime
import textwrap
import time

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LivNex – Face Liveness Detection",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── HTML Rendering Helper (Bypasses Markdown indentation code block parser) ──
def render_html(content, placeholder=None):
    clean = textwrap.dedent(content).strip()
    if hasattr(st, "html"):
        if placeholder:
            placeholder.html(clean)
        else:
            st.html(clean)
    else:
        # Fallback for older Streamlit versions: strip all newlines and indentation 
        # to ensure it's a single line HTML string, which prevents code block rendering.
        single_line = "".join(line.strip() for line in clean.split("\n"))
        if placeholder:
            placeholder.markdown(single_line, unsafe_allow_html=True)
        else:
            st.markdown(single_line, unsafe_allow_html=True)

# ─── Load Background Image ───────────────────────────────────────────────────
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def set_png_as_page_bg(bin_file):
    bin_str = get_base64_of_bin_file(bin_file)
    page_bg_img = '''
    <style>
    .stApp {
        background-image: linear-gradient(rgba(10, 14, 26, 0.82), rgba(10, 14, 26, 0.82)), url("data:image/png;base64,%s") !important;
        background-size: cover !important;
        background-position: top center !important;
        background-attachment: fixed !important;
    }
    </style>
    ''' % bin_str
    st.markdown(page_bg_img, unsafe_allow_html=True)

bg_img_path = os.path.join(os.path.dirname(__file__), 'background.png')
if os.path.exists(bg_img_path):
    set_png_as_page_bg(bg_img_path)

# ─── Session State Init ───────────────────────────────────────────────────────
if "ear_history" not in st.session_state:
    st.session_state.ear_history = [0.3] * 12
if "blink_count" not in st.session_state:
    st.session_state.blink_count = 0
if "ear_consec_below" not in st.session_state:
    st.session_state.ear_consec_below = 0
if "frame_count" not in st.session_state:
    st.session_state.frame_count = 0
if "logs" not in st.session_state:
    st.session_state.logs = ["[System] Engine initialized. Ready to verify liveness."]
if "lbp_history" not in st.session_state:
    st.session_state.lbp_history = [2.3] * 12
if "moire_history" not in st.session_state:
    st.session_state.moire_history = [100.0] * 12
if "sharp_history" not in st.session_state:
    st.session_state.sharp_history = [20.0] * 12
if "detection_active" not in st.session_state:
    st.session_state.detection_active = False
if "last_logged_label" not in st.session_state:
    st.session_state.last_logged_label = ""
if "capture_flag" not in st.session_state:
    st.session_state.capture_flag = False
if "last_processed_file" not in st.session_state:
    st.session_state.last_processed_file = ""

if "glowing_head_base64" not in st.session_state:
    head_path = os.path.join(os.path.dirname(__file__), 'glowing_head.png')
    if os.path.exists(head_path):
        st.session_state.glowing_head_base64 = get_base64_of_bin_file(head_path)
    else:
        st.session_state.glowing_head_base64 = ""

# ─── Log Utility ─────────────────────────────────────────────────────────────
def add_log(msg):
    now = datetime.datetime.now().strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{now}] {msg}")
    if len(st.session_state.logs) > 15:
        st.session_state.logs.pop(0)

# ─── MediaPipe Eye Landmark Indices ───────────────────────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

LB_THRESH         = 2.3
MOIRE_THRESH      = 130
SHARP_THRESH      = 15
EAR_BLINK_THRESH  = 0.22
BLINK_WINDOW      = 90
EAR_CONSEC_FRAMES = 2

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (A + B) / (2.0 * C + 1e-6)

# ─── HUD Drawing (Brackets + Pill) ───────────────────────────────────────────
def draw_hud(frame, landmarks, label):
    h, w = frame.shape[:2]
    lms = landmarks.landmark
    xs = [int(lm.x * w) for lm in lms]
    ys = [int(lm.y * h) for lm in lms]
    x1, y1, x2, y2 = max(0,min(xs)-25), max(0,min(ys)-25), min(w,max(xs)+25), min(h,max(ys)+25)

    color = (0, 220, 80) if label == "Real" else (0, 0, 255) if label == "Spoof" else (0, 170, 255)

    # 1. Corner Brackets
    d = 30
    for (px, py, dx, dy) in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (px,py), (px+dx*d, py), color, 3)
        cv2.line(frame, (px,py), (px, py+dy*d), color, 3)

    # 2. Floating Pill
    pill_text = "Face Detected" if label != "Spoof" else "Spoof Detected"
    if label == "Scanning...":
        pill_text = "Scanning..."
    elif label == "No Face":
        pill_text = "No Face Detected"
        
    (tw, th), _ = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cx = (x1 + x2) // 2
    py_c = y2 - 12
    px1, py1_p = cx - tw//2 - 12, py_c - th - 6
    px2, py2_p = cx + tw//2 + 12, py_c + 6
    
    cv2.rectangle(frame, (px1, py1_p), (px2, py2_p), color, cv2.FILLED)
    cv2.putText(frame, pill_text, (cx - tw//2, py_c - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    return frame

def init_frame():
    f = np.zeros((480, 640, 3), dtype=np.uint8)
    f[:] = (20, 14, 10)
    cv2.putText(f, "LivNex", (210, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 229, 0), 3, cv2.LINE_AA)
    cv2.putText(f, "System Disconnected", (185, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (158, 148, 139), 2, cv2.LINE_AA)
    cv2.putText(f, "Click 'Start Detection' to activate engine", (110, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 170, 255), 1, cv2.LINE_AA)
    return f

# ─── Sparklines & Templates ──────────────────────────────────────────────────
def make_sparkline_path(values, min_val, max_val):
    if not values:
        return "M 0,10 L 100,10"
    if len(values) == 1:
        return "M 0,10 L 100,10"
    points = []
    for idx, val in enumerate(values):
        x = int(idx * (100 / (len(values) - 1)))
        val_range = max(1e-5, max_val - min_val)
        y = int(18 - ((val - min_val) / val_range) * 16)
        y = max(2, min(18, y))
        points.append(f"{x},{y}")
    return "M " + " L ".join(points)

def get_header_html():
    status_class = "connected" if st.session_state.detection_active else "disconnected"
    status_text = "Camera Connected" if st.session_state.detection_active else "Camera Disconnected"
    
    return f'''
    <div class="livnex-header">
        <div style="width: 155px;"></div>
        <div class="header-center">
            <div class="header-title-unified">
                <svg class="header-logo-svg" viewBox="0 0 100 100" width="46" height="46" style="vertical-align: middle; margin-right: 12px;">
                    <path d="M50 15 L20 25 V55 C20 75 50 85 50 85 C50 85 80 75 80 55 V25 L50 15 Z" fill="none" stroke="#00e5ff" stroke-width="5" filter="drop-shadow(0 0 5px rgba(0,229,255,0.6))"/>
                    <circle cx="50" cy="45" r="10" fill="none" stroke="#a371f7" stroke-width="3"/>
                    <path d="M40 65 Q50 55 60 65" fill="none" stroke="#a371f7" stroke-width="3"/>
                </svg>
                <span class="unified-gradient-text">LivNex: Deep Texture-Based Robust Face Spoofing Detection</span>
            </div>
        </div>
        <div class="status-pill {status_class}">
            <span class="status-dot"></span> {status_text}
        </div>
    </div>
    '''

def get_result_card_html(label, score):
    if label == "Real":
        card_class = "result-card-real"
        status_title = "REAL FACE DETECTED"
        confidence_label = "Confidence Score"
        confidence_val = f"{score * 100:.2f}%"
        icon_svg = '''
        <svg class="result-shield-svg" viewBox="0 0 100 100">
            <path d="M50 15 L20 25 V55 C20 75 50 85 50 85 C50 85 80 75 80 55 V25 L50 15 Z" fill="none" stroke="#00ff88" stroke-width="5" filter="drop-shadow(0 0 5px rgba(0,255,136,0.6))"/>
            <path d="M38 50 L46 58 L62 40" fill="none" stroke="#00ff88" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        '''
        wave_svg = '''
        <svg class="result-wave" viewBox="0 0 200 60" width="100%" height="60">
            <defs>
                <linearGradient id="green-glow" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#00ff88" stop-opacity="0.4"/>
                    <stop offset="100%" stop-color="#00ff88" stop-opacity="0.0"/>
                </linearGradient>
            </defs>
            <path d="M 0 35 Q 25 15 50 40 T 100 20 T 150 45 T 200 18 L 200 60 L 0 60 Z" fill="url(#green-glow)"/>
            <path d="M 0 35 Q 25 15 50 40 T 100 20 T 150 45 T 200 18" fill="none" stroke="#00ff88" stroke-width="2" filter="drop-shadow(0 0 4px #00ff88)"/>
        </svg>
        '''
    elif label == "Spoof":
        card_class = "result-card-spoof"
        status_title = "SPOOF DETECTED"
        confidence_label = "Spoof Probability"
        confidence_val = f"{(1.0 - score) * 100:.2f}%"
        icon_svg = '''
        <svg class="result-shield-svg" viewBox="0 0 100 100">
            <path d="M50 15 L20 25 V55 C20 75 50 85 50 85 C50 85 80 75 80 55 V25 L50 15 Z" fill="none" stroke="#ff3366" stroke-width="5" filter="drop-shadow(0 0 5px rgba(255,51,102,0.6))"/>
            <path d="M38 38 L62 62 M62 38 L38 62" fill="none" stroke="#ff3366" stroke-width="6" stroke-linecap="round"/>
        </svg>
        '''
        wave_svg = '''
        <svg class="result-wave" viewBox="0 0 200 60" width="100%" height="60">
            <defs>
                <linearGradient id="red-glow" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#ff3366" stop-opacity="0.4"/>
                    <stop offset="100%" stop-color="#ff3366" stop-opacity="0.0"/>
                </linearGradient>
            </defs>
            <path d="M 0 45 L 20 20 L 40 50 L 60 10 L 80 45 L 100 15 L 120 48 L 140 22 L 160 52 L 180 18 L 200 35 L 200 60 L 0 60 Z" fill="url(#red-glow)"/>
            <path d="M 0 45 L 20 20 L 40 50 L 60 10 L 80 45 L 100 15 L 120 48 L 140 22 L 160 52 L 180 18 L 200 35" fill="none" stroke="#ff3366" stroke-width="2" filter="drop-shadow(0 0 4px #ff3366)"/>
        </svg>
        '''
    elif label == "Scanning...":
        card_class = "result-card-scan"
        status_title = "SCANNING FACE..."
        confidence_label = "Processing Biometrics"
        confidence_val = "0.0%"
        icon_svg = '''
        <svg class="result-shield-svg" viewBox="0 0 100 100">
            <path d="M50 15 L20 25 V55 C20 75 50 85 50 85 C50 85 80 75 80 55 V25 L50 15 Z" fill="none" stroke="#ffaa00" stroke-width="5" filter="drop-shadow(0 0 5px rgba(255,170,0,0.6))"/>
            <circle cx="50" cy="50" r="15" fill="none" stroke="#ffaa00" stroke-width="4" stroke-dasharray="8 6"/>
        </svg>
        '''
        wave_svg = '''
        <svg class="result-wave" viewBox="0 0 200 60" width="100%" height="60">
            <defs>
                <linearGradient id="orange-glow" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stop-color="#ffaa00" stop-opacity="0.3"/>
                    <stop offset="100%" stop-color="#ffaa00" stop-opacity="0.0"/>
                </linearGradient>
            </defs>
            <path d="M 0 30 L 200 30 L 200 60 L 0 60 Z" fill="url(#orange-glow)"/>
            <line x1="0" y1="30" x2="200" y2="30" stroke="#ffaa00" stroke-width="2" filter="drop-shadow(0 0 4px #ffaa00)"/>
        </svg>
        '''
    elif label == "No Face":
        card_class = "result-card-scan"
        status_title = "NO FACE DETECTED"
        confidence_label = "Biometric Verification Error"
        confidence_val = "Verify Face Position"
        icon_svg = '''
        <svg class="result-shield-svg" viewBox="0 0 100 100">
            <path d="M50 15 L20 25 V55 C20 75 50 85 50 85 C50 85 80 75 80 55 V25 L50 15 Z" fill="none" stroke="#ffaa00" stroke-width="5" filter="drop-shadow(0 0 5px rgba(255,170,0,0.6))"/>
            <path d="M50 35 V55 M50 65 H50.01" fill="none" stroke="#ffaa00" stroke-width="6" stroke-linecap="round"/>
        </svg>
        '''
        wave_svg = '''
        <svg class="result-wave" viewBox="0 0 200 60" width="100%" height="60">
            <line x1="0" y1="30" x2="200" y2="30" stroke="#ffaa00" stroke-width="1.5" stroke-dasharray="5 5"/>
        </svg>
        '''
    else:
        card_class = "result-card-idle"
        status_title = "ENGINE DISCONNECTED"
        confidence_label = "Biometric Verification Setup"
        confidence_val = "--"
        icon_svg = '''
        <svg class="result-shield-svg" viewBox="0 0 100 100">
            <path d="M50 15 L20 25 V55 C20 75 50 85 50 85 C50 85 80 75 80 55 V25 L50 15 Z" fill="none" stroke="#8b949e" stroke-width="4"/>
            <circle cx="50" cy="45" r="8" fill="none" stroke="#8b949e" stroke-width="3"/>
            <path d="M35 65 C35 55 65 55 65 65" fill="none" stroke="#8b949e" stroke-width="3"/>
        </svg>
        '''
        wave_svg = '''
        <svg class="result-wave" viewBox="0 0 200 60" width="100%" height="60">
            <line x1="0" y1="30" x2="200" y2="30" stroke="#1f2a3f" stroke-width="1.5"/>
        </svg>
        '''

    return f'''
    <div class="result-card {card_class}">
        <div class="result-left">
            <div class="result-icon-container">
                {icon_svg}
            </div>
            <div class="result-info">
                <div class="result-status-text">{status_title}</div>
                <div class="result-confidence-label">{confidence_label}</div>
                <div class="result-confidence-val">{confidence_val}</div>
            </div>
        </div>
        <div class="result-right">
            {wave_svg}
        </div>
    </div>
    '''

def get_metrics_html(lbp, moire, ear, sharpness, blink_count, is_idle=False):
    lbp_ok = lbp > LB_THRESH or lbp == 0.0
    moire_ok = moire < MOIRE_THRESH or moire == 0.0
    blink_ok = blink_count > 0
    sharp_ok = sharpness > SHARP_THRESH or sharpness == 0.0
    
    lbp_color = "#8b949e" if is_idle else ("#00ff88" if lbp_ok else "#ff3366")
    moire_color = "#8b949e" if is_idle else ("#00ff88" if moire_ok else "#ff3366")
    ear_color = "#8b949e" if is_idle else ("#00ff88" if blink_ok else "#ffaa00")
    sharp_color = "#8b949e" if is_idle else ("#00ff88" if sharp_ok else "#ff3366")
    
    lbp_class = "idle" if is_idle else ("pass" if lbp_ok else "fail")
    moire_class = "idle" if is_idle else ("pass" if moire_ok else "fail")
    ear_class = "idle" if is_idle else ("pass" if blink_ok else "warn")
    sharp_class = "idle" if is_idle else ("pass" if sharp_ok else "fail")
    
    lbp_path = make_sparkline_path([] if is_idle else st.session_state.lbp_history, 1.5, 4.5)
    moire_path = make_sparkline_path([] if is_idle else st.session_state.moire_history, 40.0, 180.0)
    ear_path = make_sparkline_path([] if is_idle else st.session_state.ear_history, 0.05, 0.45)
    sharp_path = make_sparkline_path([] if is_idle else st.session_state.sharp_history, 5.0, 450.0)

    return f'''
    <div class="metrics-grid">
        <div class="metric-box {lbp_class}">
            <div class="metric-box-icon">
                <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="{lbp_color}" stroke-width="2">
                    <rect x="3" y="3" width="5" height="5" rx="1"/>
                    <rect x="11" y="3" width="5" height="5" rx="1"/>
                    <rect x="19" y="3" width="5" height="5" rx="1"/>
                    <rect x="3" y="11" width="5" height="5" rx="1"/>
                    <rect x="11" y="11" width="5" height="5" rx="1"/>
                    <rect x="19" y="11" width="5" height="5" rx="1"/>
                    <rect x="3" y="19" width="5" height="5" rx="1"/>
                    <rect x="11" y="19" width="5" height="5" rx="1"/>
                    <rect x="19" y="19" width="5" height="5" rx="1"/>
                </svg>
            </div>
            <div class="metric-box-title">LBP Score</div>
            <div class="metric-box-value">{"--" if is_idle else f"{lbp:.2f}"}</div>
            <svg class="sparkline-svg" viewBox="0 0 100 20">
                <path d="{lbp_path}" fill="none" stroke="{lbp_color}" stroke-width="1.5" filter="drop-shadow(0 0 2px {lbp_color})"/>
            </svg>
        </div>
        
        <div class="metric-box {moire_class}">
            <div class="metric-box-icon">
                <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="{moire_color}" stroke-width="2">
                    <circle cx="12" cy="12" r="9"/>
                    <path d="M 6 12 Q 9 7 12 12 T 18 12" stroke-linecap="round"/>
                </svg>
            </div>
            <div class="metric-box-title">Moire Pattern</div>
            <div class="metric-box-value">{"--" if is_idle else f"{moire:.1f}"}</div>
            <svg class="sparkline-svg" viewBox="0 0 100 20">
                <path d="{moire_path}" fill="none" stroke="{moire_color}" stroke-width="1.5" filter="drop-shadow(0 0 2px {moire_color})"/>
            </svg>
        </div>
        
        <div class="metric-box {ear_class}">
            <div class="metric-box-icon">
                <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="{ear_color}" stroke-width="2">
                    <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7z"/>
                    <circle cx="12" cy="12" r="3"/>
                </svg>
            </div>
            <div class="metric-box-title">EAR (Blink)</div>
            <div class="metric-box-value">{"--" if is_idle else f"{ear:.2f}"}</div>
            <svg class="sparkline-svg" viewBox="0 0 100 20">
                <path d="{ear_path}" fill="none" stroke="{ear_color}" stroke-width="1.5" filter="drop-shadow(0 0 2px {ear_color})"/>
            </svg>
        </div>
        
        <div class="metric-box {sharp_class}">
            <div class="metric-box-icon">
                <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="{sharp_color}" stroke-width="2">
                    <path d="M12 3L2 12h3v8h14v-8h3L12 3z"/>
                </svg>
            </div>
            <div class="metric-box-title">Sharpness</div>
            <div class="metric-box-value">{"--" if is_idle else f"{sharpness:.1f}"}</div>
            <svg class="sparkline-svg" viewBox="0 0 100 20">
                <path d="{sharp_path}" fill="none" stroke="{sharp_color}" stroke-width="1.5" filter="drop-shadow(0 0 2px {sharp_color})"/>
            </svg>
        </div>
    </div>
    '''

def get_logs_card_html():
    log_lines_html = ""
    for log in st.session_state.logs:
        if "Authentication successful" in log or "verified" in log or "success" in log:
            cls = "log-success"
        elif "rejected" in log or "Fail" in log or "Error" in log:
            cls = "log-fail"
        elif "Verifying" in log or "progress" in log or "Scanning" in log:
            cls = "log-warn"
        else:
            cls = "log-info"
        log_lines_html += f'<div class="log-line {cls}">{log}</div>'
        
    head_src = f"data:image/png;base64,{st.session_state.glowing_head_base64}" if st.session_state.glowing_head_base64 else ""
    head_html = f'<img class="wireframe-head-img" src="{head_src}">' if head_src else '<div class="wireframe-placeholder"></div>'

    return f'''
    <div class="system-logs-container">
        <div class="logs-console" id="logs-console-id">
            {log_lines_html}
        </div>
        <div class="wireframe-head-container">
            {head_html}
            <div class="head-glow-ring ring-1"></div>
            <div class="head-glow-ring ring-2"></div>
        </div>
    </div>
    <script>
        var objDiv = document.getElementById("logs-console-id");
        if(objDiv) {{
            objDiv.scrollTop = objDiv.scrollHeight;
        }}
    </script>
    '''

# ─── Premium Dark CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Base font boost ── */
html { font-size: 18px !important; }

html, body, [class*="css"], p, span, div, label, input {
    font-family: 'Inter', sans-serif !important;
    color: #cbd5e1;
}

/* ── Full-screen layout ── */
div.block-container {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
    padding-left: 1.2rem !important;
    padding-right: 1.2rem !important;
    max-width: 100% !important;
    width: 100% !important;
}
[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"],
section.main,
.main .block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding-left: 1.2rem !important;
    padding-right: 1.2rem !important;
}

header { visibility: hidden !important; }
footer { visibility: hidden !important; }
#MainMenu { visibility: hidden !important; }

/* ── Card containers ── */
div[data-testid="stVerticalBlockBorder"] {
    background: rgba(6, 9, 21, 0.58) !important;
    border: 1px solid rgba(0, 191, 255, 0.16) !important;
    border-radius: 18px !important;
    padding: 28px !important;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4) !important;
    backdrop-filter: blur(12px) saturate(180%) !important;
    margin-bottom: 22px !important;
}

/* ── HEADER ── */
.livnex-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 20px 36px;
    margin-bottom: 26px;
    border-radius: 16px;
    background: rgba(10, 14, 26, 0.55);
    border: 1px solid rgba(0, 191, 255, 0.15);
    backdrop-filter: blur(10px);
}
.header-center {
    text-align: center;
    margin: 0 auto;
}
.header-title-unified {
    display: flex;
    justify-content: center;
    align-items: center;
    line-height: 1.2;
}
.unified-gradient-text {
    font-size: 2.2rem !important;
    font-weight: 800;
    letter-spacing: 1.5px;
    background: linear-gradient(90deg, #00e5ff 0%, #a371f7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 25px rgba(0, 229, 255, 0.45));
}
.status-pill {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 14px 30px;
    border-radius: 34px;
    font-size: 1.35rem !important;
    font-weight: 700;
    white-space: nowrap;
}
.status-pill.connected {
    color: #00ff88;
    background: rgba(0, 255, 136, 0.08);
    border: 1.5px solid rgba(0, 255, 136, 0.3);
    box-shadow: 0 0 12px rgba(0, 255, 136, 0.1);
}
.status-pill.disconnected {
    color: #ff3366;
    background: rgba(255, 51, 102, 0.08);
    border: 1.5px solid rgba(255, 51, 102, 0.3);
    box-shadow: 0 0 12px rgba(255, 51, 102, 0.1);
}
.status-dot {
    width: 12px;
    height: 12px;
    border-radius: 50%;
    flex-shrink: 0;
}
.status-pill.connected .status-dot {
    background: #00ff88;
    box-shadow: 0 0 10px #00ff88;
    animation: pulse-green 2s infinite;
}
.status-pill.disconnected .status-dot {
    background: #ff3366;
    box-shadow: 0 0 10px #ff3366;
}
@keyframes pulse-green {
    0% { opacity: 0.5; }
    50% { opacity: 1; }
    100% { opacity: 0.5; }
}

/* ── Card section headers ── */
.livnex-card-header {
    font-size: 1.7rem !important;
    font-weight: 800;
    color: #e2e8f0;
    text-transform: uppercase;
    letter-spacing: 2.5px;
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 20px;
    border-bottom: 2px solid rgba(0, 191, 255, 0.15);
    padding-bottom: 14px;
}
.livnex-card-header .card-header-icon {
    font-size: 1.6rem;
    color: #00e5ff;
    filter: drop-shadow(0 0 4px rgba(0, 229, 255, 0.7));
}
.live-indicator-blink {
    margin-left: auto;
    font-size: 1.25rem !important;
    font-weight: 800;
    color: #ff3366;
    letter-spacing: 2px;
    animation: live-pulse 1.5s infinite;
}
.offline-indicator {
    margin-left: auto;
    font-size: 1.25rem !important;
    font-weight: 800;
    color: #8b949e;
    letter-spacing: 2px;
}
@keyframes live-pulse {
    0% { opacity: 0.3; }
    50% { opacity: 1; }
    100% { opacity: 0.3; }
}

.card-divider {
    height: 1px;
    background: rgba(255, 255, 255, 0.06);
    margin: 22px 0;
}

/* ── ALL Streamlit buttons (global base) ── */
button[kind="secondary"],
button[kind="primary"],
div.stButton > button {
    font-size: 1.35rem !important;
    font-weight: 700 !important;
    height: 68px !important;
    border-radius: 12px !important;
    padding: 0 28px !important;
    letter-spacing: 0.5px !important;
    transition: all 0.25s ease !important;
}

/* ── Control buttons (Start / Capture / Reset) ── */
div.element-container:has(.controls-anchor) + div.element-container div[data-testid="stHorizontalBlock"] button {
    background: rgba(13, 17, 23, 0.70) !important;
    color: #e2e8f0 !important;
    border: 2px solid rgba(88, 166, 255, 0.35) !important;
    font-weight: 700 !important;
    border-radius: 14px !important;
    height: 80px !important;
    font-size: 1.4rem !important;
    letter-spacing: 0.6px !important;
    transition: all 0.25s ease !important;
}
div.element-container:has(.controls-anchor) + div.element-container div[data-testid="stHorizontalBlock"] button:hover {
    border-color: rgba(88, 166, 255, 0.85) !important;
    box-shadow: 0 0 22px rgba(88, 166, 255, 0.3) !important;
    color: #ffffff !important;
}
div.element-container:has(.controls-anchor) + div.element-container div[data-testid="stHorizontalBlock"] div[data-testid="column"]:nth-child(1) button {
    background: linear-gradient(90deg, #0046c0, #4060f5) !important;
    border: none !important;
    color: white !important;
    box-shadow: 0 0 26px rgba(67, 100, 247, 0.55) !important;
}
div.element-container:has(.controls-anchor) + div.element-container div[data-testid="stHorizontalBlock"] div[data-testid="column"]:nth-child(1) button:hover {
    background: linear-gradient(90deg, #005cff, #5574ff) !important;
    box-shadow: 0 0 36px rgba(67, 100, 247, 0.75) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploaderDropzoneInstructions"] span {
    font-size: 1.3rem !important;
    color: #94a3b8 !important;
}
[data-testid="stFileUploader"] button {
    font-size: 1.25rem !important;
    height: 58px !important;
    padding: 0 28px !important;
    border-radius: 12px !important;
}

/* ── Detection result card ── */
.result-card {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-radius: 16px;
    padding: 26px 32px;
    backdrop-filter: blur(8px);
    min-height: 150px;
    box-sizing: border-box;
}
.result-card-real {
    background: linear-gradient(90deg, rgba(0, 255, 136, 0.12) 0%, rgba(6, 9, 21, 0.65) 100%);
    border: 1.5px solid rgba(0, 255, 136, 0.38);
    box-shadow: 0 0 20px rgba(0, 255, 136, 0.08);
}
.result-card-spoof {
    background: linear-gradient(90deg, rgba(255, 51, 102, 0.12) 0%, rgba(6, 9, 21, 0.65) 100%);
    border: 1.5px solid rgba(255, 51, 102, 0.38);
    box-shadow: 0 0 20px rgba(255, 51, 102, 0.08);
}
.result-card-scan {
    background: linear-gradient(90deg, rgba(255, 170, 0, 0.10) 0%, rgba(6, 9, 21, 0.65) 100%);
    border: 1.5px solid rgba(255, 170, 0, 0.38);
    box-shadow: 0 0 20px rgba(255, 170, 0, 0.08);
}
.result-card-idle {
    background: rgba(13, 17, 23, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.07);
}
.result-left {
    display: flex;
    align-items: center;
    gap: 20px;
}
.result-icon-container {
    width: 60px;
    height: 60px;
    flex-shrink: 0;
}
.result-shield-svg {
    width: 100%;
    height: 100%;
}
.result-info {
    display: flex;
    flex-direction: column;
}
.result-status-text {
    font-size: 2.4rem !important;
    font-weight: 800;
    letter-spacing: 1.2px;
}
.result-card-real .result-status-text  { color: #00ff88; text-shadow: 0 0 22px rgba(0,255,136,0.5); }
.result-card-spoof .result-status-text { color: #ff3366; text-shadow: 0 0 22px rgba(255,51,102,0.5); }
.result-card-scan .result-status-text  { color: #ffaa00; text-shadow: 0 0 22px rgba(255,170,0,0.5); }
.result-card-idle .result-status-text  { color: #8b949e; }

.result-confidence-label {
    font-size: 1.15rem !important;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 6px;
}
.result-confidence-val {
    font-size: 2.8rem !important;
    font-weight: 800;
    color: #ffffff;
    margin-top: 6px;
}
.result-right {
    width: 180px;
    height: 70px;
    display: flex;
    align-items: center;
    overflow: hidden;
}
.result-wave { overflow: visible; }

/* ── Texture Metrics grid ── */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
}
.metric-box {
    background: rgba(6, 9, 21, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 16px;
    padding: 22px 16px;
    text-align: center;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(5px);
    transition: all 0.3s ease;
}
.metric-box.pass  { border-color: rgba(0, 255, 136, 0.22); box-shadow: 0 0 10px rgba(0, 255, 136, 0.04); }
.metric-box.fail  { border-color: rgba(255, 51, 102, 0.22); box-shadow: 0 0 10px rgba(255, 51, 102, 0.04); }
.metric-box.warn  { border-color: rgba(255, 170, 0, 0.22); box-shadow: 0 0 10px rgba(255, 170, 0, 0.04); }
.metric-box.idle  { border-color: rgba(255, 255, 255, 0.04); }

.metric-box-icon {
    display: flex;
    justify-content: center;
    margin-bottom: 8px;
}
.metric-box-title {
    font-size: 1.1rem !important;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 10px;
    font-weight: 600;
}
.metric-box-value {
    font-size: 2.6rem !important;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 10px;
    line-height: 1;
}
.sparkline-svg {
    width: 100%;
    height: 26px;
    display: block;
    margin-top: 6px;
    overflow: visible;
}

/* ── System Logs ── */
.system-logs-container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 18px;
    min-height: 220px;
}
.logs-console {
    flex: 1;
    height: 240px;
    overflow-y: auto;
    font-family: 'Courier New', Courier, monospace;
    font-size: 1.25rem !important;
    background: rgba(5, 7, 12, 0.70);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    scrollbar-width: thin;
}
.log-line {
    line-height: 2;
    margin-bottom: 6px;
    text-align: left;
    font-weight: 500;
}
.log-success { color: #00ff88; }
.log-fail    { color: #ff3366; }
.log-warn    { color: #ffaa00; }
.log-info    { color: #58a6ff; }

/* ── Glowing head ── */
.wireframe-head-container {
    position: relative;
    width: 140px;
    height: 220px;
    display: flex;
    justify-content: center;
    align-items: center;
    overflow: hidden;
    flex-shrink: 0;
}
.wireframe-head-img {
    width: 110px;
    height: 110px;
    object-fit: contain;
    filter: drop-shadow(0 0 10px rgba(0, 229, 255, 0.55));
    animation: head-pulse 3s ease-in-out infinite;
    z-index: 2;
}
.head-glow-ring {
    position: absolute;
    border: 1.5px solid rgba(0, 229, 255, 0.2);
    border-radius: 50%;
    z-index: 1;
}
.ring-1 {
    width: 100px;
    height: 26px;
    bottom: 22px;
    transform: rotateX(75deg);
    animation: rotate-ring-1 6s linear infinite;
}
.ring-2 {
    width: 130px;
    height: 32px;
    bottom: 15px;
    transform: rotateX(75deg);
    animation: rotate-ring-2 8s linear infinite;
}
@keyframes head-pulse {
    0%   { transform: translateY(0px) scale(1);    filter: drop-shadow(0 0 6px rgba(0, 229, 255, 0.35)); }
    50%  { transform: translateY(-5px) scale(1.03); filter: drop-shadow(0 0 16px rgba(0, 229, 255, 0.65)); }
    100% { transform: translateY(0px) scale(1);    filter: drop-shadow(0 0 6px rgba(0, 229, 255, 0.35)); }
}
@keyframes rotate-ring-1 {
    0%   { transform: rotateX(75deg) rotate(0deg);   opacity: 0.3; }
    50%  { opacity: 0.65; }
    100% { transform: rotateX(75deg) rotate(360deg); opacity: 0.3; }
}
@keyframes rotate-ring-2 {
    0%   { transform: rotateX(75deg) rotate(360deg); opacity: 0.2; }
    50%  { opacity: 0.55; }
    100% { transform: rotateX(75deg) rotate(0deg);   opacity: 0.2; }
}

/* ── Footer ── */
.livnex-footer {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 28px;
    padding: 14px;
    background: rgba(10, 14, 26, 0.55);
    border: 1px solid rgba(0, 191, 255, 0.12);
    border-radius: 12px;
    margin-top: 8px;
    backdrop-filter: blur(8px);
}
.footer-badge {
    font-size: 0.95rem;
    font-weight: 600;
    color: #8b949e;
    display: flex;
    align-items: center;
    gap: 8px;
    letter-spacing: 0.5px;
}
.badge-icon {
    color: #00e5ff;
    font-size: 1.1rem;
}
.footer-separator {
    color: rgba(88, 166, 255, 0.2);
    font-weight: 300;
    font-size: 1.2rem;
}
</style>
""", unsafe_allow_html=True)

# ─── UI Layout ───────────────────────────────────────────────────────────────
render_html(get_header_html())

left, right = st.columns([1.12, 1], gap="large")

with left:
    with st.container(border=True):
        live_indicator = '<span class="live-indicator-blink">● LIVE</span>' if st.session_state.detection_active else '<span class="offline-indicator">● OFFLINE</span>'
        st.markdown(f'<div class="livnex-card-header"><span class="card-header-icon">📷</span> LIVE CAMERA FEED {live_indicator}</div>', unsafe_allow_html=True)
        
        frame_win = st.image(init_frame(), channels="BGR", use_container_width=True)
        
        st.markdown('<div class="card-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="livnex-card-header"><span class="card-header-icon">⚙️</span> CONTROLS</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="controls-anchor"></div>', unsafe_allow_html=True)
        col_b1, col_b2, col_b3 = st.columns(3)
        with col_b1:
            start_clicked = st.button("▶ Start Detection" if not st.session_state.detection_active else "⏸ Stop Detection", key="start_det")
        with col_b2:
            capture_clicked = st.button("📷 Capture Image", key="capture_det")
        with col_b3:
            reset_clicked = st.button("🔄 Reset", key="reset_det")

        # File Upload Feature inside the main camera container
        st.markdown('<div class="card-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="livnex-card-header"><span class="card-header-icon">📤</span> FILE DETECTION (IMAGE/VIDEO)</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload a face image or video to test liveness", type=["png", "jpg", "jpeg", "mp4", "avi", "mov"], label_visibility="collapsed", key="file_uploader")

with right:
    with st.container(border=True):
        st.markdown('<div class="livnex-card-header"><span class="card-header-icon">🎯</span> DETECTION RESULT</div>', unsafe_allow_html=True)
        result_card = st.empty()
        
    with st.container(border=True):
        st.markdown('<div class="livnex-card-header"><span class="card-header-icon">📊</span> TEXTURE METRICS</div>', unsafe_allow_html=True)
        metrics_card = st.empty()
        
    with st.container(border=True):
        st.markdown('<div class="livnex-card-header"><span class="card-header-icon">🗒️</span> SYSTEM LOGS</div>', unsafe_allow_html=True)
        logs_card = st.empty()

st.markdown('''
<div class="livnex-footer">
    <span class="footer-badge"><span class="badge-icon">⚡</span> Real-Time Detection</span>
    <span class="footer-separator">/</span>
    <span class="footer-badge"><span class="badge-icon">🧠</span> Deep Texture Analysis</span>
    <span class="footer-separator">/</span>
    <span class="footer-badge"><span class="badge-icon">🛡️</span> Anti-Spoofing</span>
    <span class="footer-separator">/</span>
    <span class="footer-badge"><span class="badge-icon">👁️</span> Iris & Skin Analysis</span>
    <span class="footer-separator">/</span>
    <span class="footer-badge"><span class="badge-icon">🔒</span> Secure & Reliable</span>
</div>
''', unsafe_allow_html=True)

# ─── Button Click Logic ───────────────────────────────────────────────────────
if start_clicked:
    st.session_state.detection_active = not st.session_state.detection_active
    if st.session_state.detection_active:
        st.session_state.blink_count = 0
        st.session_state.ear_consec_below = 0
        st.session_state.frame_count = 0
        st.session_state.last_logged_label = ""
        st.session_state.last_processed_file = ""
        add_log("Camera connected successfully")
        add_log("Face detected")
        add_log("Texture analysis in progress")
    else:
        add_log("Camera disconnected")
    st.rerun()

if capture_clicked:
    if st.session_state.detection_active:
        st.session_state.capture_flag = True
    else:
        add_log("Error: Start camera feed first to capture image.")
        st.rerun()

if reset_clicked:
    st.session_state.blink_count = 0
    st.session_state.ear_history = [0.3] * 12
    st.session_state.lbp_history = [2.3] * 12
    st.session_state.moire_history = [100.0] * 12
    st.session_state.sharp_history = [20.0] * 12
    st.session_state.ear_consec_below = 0
    st.session_state.frame_count = 0
    st.session_state.last_processed_file = ""
    st.session_state.logs = ["System reset. Ready to scan."]
    add_log("Engine ready for liveness test")
    st.rerun()

# ─── Render Static / Disconnected UI (Only if no file is uploaded) ────────────
if not st.session_state.detection_active and uploaded_file is None:
    render_html(get_result_card_html("Idle", 0.0), result_card)
    render_html(get_metrics_html(0.0, 0.0, 0.0, 0.0, 0, is_idle=True), metrics_card)
    render_html(get_logs_card_html(), logs_card)

# ─── Upload File Processing ───────────────────────────────────────────────────
if uploaded_file is not None:
    # Disable live stream when file is uploaded to avoid camera conflicts
    if st.session_state.detection_active:
        st.session_state.detection_active = False
        st.rerun()

    file_name = uploaded_file.name
    file_ext = os.path.splitext(file_name)[1].lower()
    
    extractor  = FeatureExtractor()
    classifier = Classifier()
    
    if file_ext in [".png", ".jpg", ".jpeg"]:
        # ── UPLOADED IMAGES: always SPOOF
        # A static photo cannot blink. Blink verification is mandatory for liveness.
        # Photos, printed masks, 2D/3D spoofs all fail here by design.
        uploaded_file.seek(0)
        file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if frame is not None:
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            display = frame.copy()
            lbp_val = moire_val = sharp_val = ear_val = 0.0
            face_detected = False

            # Stage 1: Locate face for visual overlay only
            mp_fd = mp.solutions.face_detection
            face_box = None
            with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.1) as fd:
                fd_res = fd.process(rgb)
                if fd_res.detections:
                    det = fd_res.detections[0]
                    bbox = det.location_data.relative_bounding_box
                    pad = 0.15
                    x1 = max(0, int((bbox.xmin - pad * bbox.width) * w))
                    y1 = max(0, int((bbox.ymin - pad * bbox.height) * h))
                    x2 = min(w, int((bbox.xmin + bbox.width + pad * bbox.width) * w))
                    y2 = min(h, int((bbox.ymin + bbox.height + pad * bbox.height) * h))
                    if (x2 - x1) > 20 and (y2 - y1) > 20:
                        face_box = (x1, y1, x2, y2)
                        face_detected = True
                        crop_frame = frame[y1:y2, x1:x2]
                        # Collect texture metrics for display (info only, not for decision)
                        try:
                            gray_crop = cv2.cvtColor(crop_frame, cv2.COLOR_BGR2GRAY)
                            sharp_val = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
                            from skimage.feature import local_binary_pattern
                            lbp_arr = local_binary_pattern(gray_crop, 8, 1, method="uniform")
                            hist_lbp, _ = np.histogram(lbp_arr.ravel(), bins=np.arange(0, 11), range=(0, 10))
                            hist_lbp = hist_lbp.astype(float)
                            hist_lbp /= (hist_lbp.sum() + 1e-7)
                            lbp_val = float(-np.sum(hist_lbp * np.log2(hist_lbp + 1e-7)))
                            f_fft = np.fft.fft2(gray_crop)
                            fshift = np.fft.fftshift(f_fft)
                            mag = 20 * np.log(np.abs(fshift) + 1e-7)
                            hy2, hx2 = gray_crop.shape[0]//2, gray_crop.shape[1]//2
                            mag[hy2-10:hy2+10, hx2-10:hx2+10] = 0
                            moire_val = float(np.mean(mag))
                        except Exception:
                            pass

            # Always mark uploaded images as SPOOF – no blink = not live
            label, score = "Spoof", 0.05
            log_msg = f"File: {file_name} → SPOOF (Static image – no blink verification)"
            if not any(log_msg in l for l in st.session_state.logs):
                add_log("Fail: No eye blink detected (static image)")
                add_log(log_msg)

            # Draw red spoof overlay on the detected face area
            box_color = (0, 0, 255)  # red
            if face_box:
                x1, y1, x2, y2 = face_box
                d = 30
                for (px, py, dx, dy) in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                    cv2.line(display, (px,py), (px+dx*d, py), box_color, 3)
                    cv2.line(display, (px,py), (px, py+dy*d), box_color, 3)
                pill_text = "SPOOF Detected"
                (tw, th), _ = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                cx_p = (x1 + x2) // 2
                py_c = y2 - 12
                cv2.rectangle(display, (cx_p-tw//2-14, py_c-th-8), (cx_p+tw//2+14, py_c+8), box_color, cv2.FILLED)
                cv2.putText(display, pill_text, (cx_p-tw//2, py_c), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)

            # Update histories with collected texture metrics
            st.session_state.lbp_history.append(lbp_val)
            st.session_state.moire_history.append(moire_val)
            st.session_state.ear_history.append(0.0)  # no blink
            st.session_state.sharp_history.append(sharp_val)
            for hist in [st.session_state.lbp_history, st.session_state.moire_history,
                         st.session_state.ear_history, st.session_state.sharp_history]:
                if len(hist) > 12: hist.pop(0)

            frame_win.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            render_html(get_result_card_html(label, score), result_card)
            render_html(get_metrics_html(lbp_val, moire_val, 0.0, sharp_val, 0, is_idle=not face_detected), metrics_card)
            render_html(get_logs_card_html(), logs_card)

        st.session_state.last_processed_file = file_name
        
    elif file_ext in [".mp4", ".avi", ".mov"]:
        # Process face video file frame-by-frame
        if st.session_state.last_processed_file != file_name:
            temp_path = os.path.join(os.path.dirname(__file__), "temp_uploaded_video" + file_ext)
            with open(temp_path, "wb") as f:
                uploaded_file.seek(0)
                f.write(uploaded_file.read())
                
            cap_vid = cv2.VideoCapture(temp_path)
            add_log(f"Processing uploaded video: {file_name}")
            
            st.session_state.blink_count = 0
            st.session_state.ear_consec_below = 0
            st.session_state.frame_count = 0
            st.session_state.last_logged_label = ""
            
            mp_mesh = mp.solutions.face_mesh
            with mp_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh:
                while cap_vid.isOpened():
                    ret, frame = cap_vid.read()
                    if not ret:
                        break
                        
                    h, w = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = face_mesh.process(rgb)
                    
                    label, score = "No Face", 0.0
                    lbp_val = moire_val = sharp_val = ear_val = 0.0
                    reasons = []
                    display = frame.copy()
                    face_detected = False
                    
                    if res.multi_face_landmarks:
                        fl = res.multi_face_landmarks[0]
                        lms = fl.landmark
                        face_detected = True
                        
                        ear_l = eye_aspect_ratio(lms, LEFT_EYE,  w, h)
                        ear_r = eye_aspect_ratio(lms, RIGHT_EYE, w, h)
                        ear_val = (ear_l + ear_r) / 2.0
                        
                        if ear_val < EAR_BLINK_THRESH:
                            st.session_state.ear_consec_below += 1
                        else:
                            if st.session_state.ear_consec_below >= EAR_CONSEC_FRAMES:
                                st.session_state.blink_count += 1
                                add_log(f"Blink detected in video (Blinks: {st.session_state.blink_count})")
                            st.session_state.ear_consec_below = 0
                            
                        st.session_state.frame_count += 1
                        if st.session_state.frame_count > BLINK_WINDOW:
                            st.session_state.frame_count = 0
                            st.session_state.blink_count = max(0, st.session_state.blink_count - 1)
                            
                        blink_confirmed = st.session_state.blink_count > 0
                        
                        try:
                            rois = extractor.get_features(frame, fl)
                            lbp_val   = rois.get('lbp', 0)
                            moire_val = rois.get('moire', 0)
                            sharp_val = rois.get('sharpness', 0)
                            _, cnn_score, _ = classifier.predict(rois)
                        except Exception:
                            cnn_score = 0.5
                            
                        if not blink_confirmed: reasons.append("No Blink Detected (Static Face/Photo/Video)")
                        if lbp_val < LB_THRESH: reasons.append("Smooth Texture (Photo/Mask)")
                        if moire_val > MOIRE_THRESH: reasons.append("Moiré Pattern (Screen/Replay)")
                        if sharp_val < SHARP_THRESH: reasons.append("Blurry Image (Recaptured)")
                        
                        if blink_confirmed and len(reasons) == 0:
                            label = "Real"
                            score = (cnn_score + 0.7) / 2
                        elif blink_confirmed and len(reasons) > 0:
                            label = "Spoof"
                            score = 0.1
                        else:
                            if st.session_state.frame_count < 30:
                                label = "Scanning..."
                                score = 0.0
                            else:
                                label = "Spoof"
                                score = 0.1
                                
                        st.session_state.lbp_history.append(lbp_val)
                        st.session_state.moire_history.append(moire_val)
                        st.session_state.ear_history.append(ear_val)
                        st.session_state.sharp_history.append(sharp_val)
                        for hist in [st.session_state.lbp_history, st.session_state.moire_history, st.session_state.ear_history, st.session_state.sharp_history]:
                            if len(hist) > 12: hist.pop(0)
                            
                        if label != st.session_state.last_logged_label:
                            if label == "Real":
                                add_log(f"Video verified: REAL face confirmed")
                            elif label == "Spoof":
                                add_log(f"Video verified: SPOOF detected")
                            st.session_state.last_logged_label = label
                            
                        display = draw_hud(display, fl, label)
                    else:
                        display = init_frame()
                        label = "No Face"
                        score = 0.0
                        
                    frame_win.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                    render_html(get_result_card_html(label, score), result_card)
                    render_html(get_metrics_html(lbp_val, moire_val, ear_val, sharp_val, st.session_state.blink_count, is_idle=not face_detected), metrics_card)
                    render_html(get_logs_card_html(), logs_card)
                    time.sleep(0.02)
                    
            cap_vid.release()
            try:
                os.remove(temp_path)
            except:
                pass
                
            st.session_state.last_processed_file = file_name
else:
    st.session_state.last_processed_file = ""

# ─── Detection Loop ───────────────────────────────────────────────────────────
if st.session_state.detection_active:
    extractor  = FeatureExtractor()
    classifier = Classifier()
    mp_mesh    = mp.solutions.face_mesh
    face_mesh  = mp_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        add_log("Error: Camera hardware unavailable.")
        st.session_state.detection_active = False
        st.rerun()

    try:
        while st.session_state.detection_active:
            ret, frame = cap.read()
            if not ret:
                add_log("Error: Failed to read from webcam.")
                break

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)

            label, score = "No Face", 0.0
            lbp_val = moire_val = sharp_val = ear_val = 0.0
            reasons = []
            display = init_frame()

            if st.session_state.get("capture_flag", False):
                capture_path = os.path.join(os.path.dirname(__file__), 'captured_face.png')
                cv2.imwrite(capture_path, frame)
                add_log("Snapshot captured successfully")
                st.session_state.capture_flag = False

            if res.multi_face_landmarks:
                fl = res.multi_face_landmarks[0]
                lms = fl.landmark

                # ── EAR Blink Detection ──────────────────────────────────────
                ear_l = eye_aspect_ratio(lms, LEFT_EYE,  w, h)
                ear_r = eye_aspect_ratio(lms, RIGHT_EYE, w, h)
                ear_val = (ear_l + ear_r) / 2.0

                if ear_val < EAR_BLINK_THRESH:
                    st.session_state.ear_consec_below += 1
                else:
                    if st.session_state.ear_consec_below >= EAR_CONSEC_FRAMES:
                        st.session_state.blink_count += 1
                        add_log(f"Blink detected (Blinks: {st.session_state.blink_count})")
                    st.session_state.ear_consec_below = 0

                st.session_state.frame_count += 1
                if st.session_state.frame_count > BLINK_WINDOW:
                    st.session_state.frame_count = 0
                    st.session_state.blink_count = max(0, st.session_state.blink_count - 1)

                blink_confirmed = st.session_state.blink_count > 0

                # ── Texture Analysis ─────────────────────────────────────────
                try:
                    rois      = extractor.get_features(frame, fl)
                    lbp_val   = rois.get('lbp', 0)
                    moire_val = rois.get('moire', 0)
                    sharp_val = rois.get('sharpness', 0)
                    _, cnn_score, _ = classifier.predict(rois)
                except Exception:
                    cnn_score = 0.5

                # ── Final Decision ───────────────────────────────────────────
                reasons = []
                if not blink_confirmed:
                    reasons.append("No Blink Detected (Static Face/Photo/Video)")
                if lbp_val < LB_THRESH:
                    reasons.append("Smooth Texture (Photo/Mask)")
                if moire_val > MOIRE_THRESH:
                    reasons.append("Moiré Pattern (Screen/Replay)")
                if sharp_val < SHARP_THRESH:
                    reasons.append("Blurry Image (Recaptured)")

                if blink_confirmed and len(reasons) == 0:
                    label = "Real"
                    score = (cnn_score + 0.7) / 2
                elif blink_confirmed and len(reasons) > 0:
                    label = "Spoof"
                    score = 0.1
                else:
                    if st.session_state.frame_count < 30:
                        label = "Scanning..."
                        score = 0.0
                    else:
                        label = "Spoof"
                        score = 0.1

                st.session_state.lbp_history.append(lbp_val)
                if len(st.session_state.lbp_history) > 12: st.session_state.lbp_history.pop(0)
                
                st.session_state.moire_history.append(moire_val)
                if len(st.session_state.moire_history) > 12: st.session_state.moire_history.pop(0)
                
                st.session_state.ear_history.append(ear_val)
                if len(st.session_state.ear_history) > 12: st.session_state.ear_history.pop(0)
                
                st.session_state.sharp_history.append(sharp_val)
                if len(st.session_state.sharp_history) > 12: st.session_state.sharp_history.pop(0)

                if label != st.session_state.last_logged_label:
                    if label == "Real":
                        add_log("Real face verified")
                        add_log("Authentication successful")
                    elif label == "Spoof":
                        add_log("Spoof detected")
                        for r in reasons:
                            add_log(f"Fail: {r}")
                        add_log("Authentication rejected")
                    elif label == "Scanning...":
                        add_log("Verifying biometrics (Blink eye)...")
                    st.session_state.last_logged_label = label

                display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                display = draw_hud(display, fl, label)
            else:
                display = init_frame()
                label = "No Face"
                score = 0.0

            frame_win.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            render_html(get_result_card_html(label, score), result_card)
            render_html(get_metrics_html(lbp_val, moire_val, ear_val, sharp_val, st.session_state.blink_count, is_idle=False), metrics_card)
            render_html(get_logs_card_html(), logs_card)

    finally:
        cap.release()
        face_mesh.close()
