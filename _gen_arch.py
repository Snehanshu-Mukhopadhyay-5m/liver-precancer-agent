import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("docs/assets")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. GitHub-native Animated SVG (explicit paths for maximum browser compatibility inside <img>)
svg_content = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 690" width="1200" height="690" role="img" aria-label="Liver Pre-Cancer Multimodal Triage Agent Architecture">
  <defs>
    <style>
      .bg { fill: #0B1120; }
      .grid { stroke: #1E293B; stroke-width: 1; opacity: 0.45; }
      .title { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif; font-size: 20px; font-weight: 700; fill: #F8FAFC; letter-spacing: 0.4px; }
      .subtitle { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif; font-size: 12px; fill: #94A3B8; }
      .col-label { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif; font-size: 10.5px; font-weight: 700; fill: #64748B; letter-spacing: 1.4px; }
      .card { fill: #111827; stroke-width: 1.6; rx: 12; }
      .card-title { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif; font-size: 14px; font-weight: 700; fill: #F8FAFC; }
      .card-sub { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif; font-size: 11px; font-weight: 600; }
      .card-body { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif; font-size: 11px; fill: #CBD5E1; }
      .badge-text { font-family: 'Consolas', 'Courier New', monospace; font-size: 10px; font-weight: 700; }
      .edge-label { font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif; font-size: 10px; font-weight: 600; }
      .track-bg { fill: none; stroke: #1E293B; stroke-width: 3.5; stroke-linecap: round; stroke-linejoin: round; }
      .track-flow { fill: none; stroke-width: 2.5; stroke-dasharray: 8 10; stroke-linecap: round; stroke-linejoin: round; animation: flow 1.1s linear infinite; }
      @keyframes flow {
        from { stroke-dashoffset: 36; }
        to { stroke-dashoffset: 0; }
      }
    </style>

    <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
      <feGaussianBlur stdDeviation="2.8" result="blur" />
      <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
    </filter>

    <marker id="arrowCyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#38BDF8" />
    </marker>
    <marker id="arrowEmerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#10B981" />
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#F59E0B" />
    </marker>
    <marker id="arrowCoral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#F43F5E" />
    </marker>
    <marker id="arrowViolet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#A78BFA" />
    </marker>

    <path id="p_ct_unet" d="M 246 185 L 308 185" />
    <path id="p_lab_cat" d="M 246 435 L 308 435" />
    <path id="p_unet_fusion" d="M 576 185 L 614 185 L 614 268 L 648 268" />
    <path id="p_cat_fusion" d="M 576 435 L 614 435 L 614 316 L 648 316" />
    <path id="p_fusion_rag" d="M 756 364 L 756 426" />
    <path id="p_rag_fusion" d="M 792 426 L 792 364" />
    <path id="p_fusion_ui" d="M 900 268 L 932 268 L 932 212 L 962 212" />
    <path id="p_fusion_pdf" d="M 900 316 L 932 316 L 932 412 L 962 412" />
  </defs>

  <rect class="bg" x="0" y="0" width="1200" height="690" rx="16" />
  <g class="grid">
    <line x1="280" y1="86" x2="280" y2="565" stroke-dasharray="4 6" />
    <line x1="614" y1="86" x2="614" y2="565" stroke-dasharray="4 6" />
    <line x1="932" y1="86" x2="932" y2="565" stroke-dasharray="4 6" />
  </g>

  <text x="36" y="42" class="title">LIVER PRE-CANCER MULTIMODAL TRIAGE PIPELINE</text>
  <text x="36" y="62" class="subtitle">Conservative Clinical Decision-Support Architecture · Unpaired Modality Safety · Automated PDF Synthesis</text>
  <rect x="866" y="24" width="298" height="30" rx="15" fill="#172554" stroke="#38BDF8" stroke-width="1" />
  <text x="1015" y="43" text-anchor="middle" class="badge-text" fill="#7DD3FC">PyTorch · CatBoost · LangGraph · ChromaDB</text>

  <text x="141" y="98" text-anchor="middle" class="col-label">01 · CLINICAL INPUTS</text>
  <text x="444" y="98" text-anchor="middle" class="col-label">02 · PARALLEL ML ENGINES</text>
  <text x="774" y="98" text-anchor="middle" class="col-label">03 · FUSION & EVIDENCE RAG</text>
  <text x="1064" y="98" text-anchor="middle" class="col-label">04 · CLINICAL DELIVERY</text>

  <!-- Static Rails -->
  <path d="M 246 185 L 308 185" class="track-bg" />
  <path d="M 246 435 L 308 435" class="track-bg" />
  <path d="M 576 185 L 614 185 L 614 268 L 648 268" class="track-bg" />
  <path d="M 576 435 L 614 435 L 614 316 L 648 316" class="track-bg" />
  <path d="M 756 364 L 756 426" class="track-bg" />
  <path d="M 792 426 L 792 364" class="track-bg" />
  <path d="M 900 268 L 932 268 L 932 212 L 962 212" class="track-bg" />
  <path d="M 900 316 L 932 316 L 932 412 L 962 412" class="track-bg" />

  <!-- Animated Moving Paths -->
  <path d="M 246 185 L 308 185" class="track-flow" stroke="#38BDF8" marker-end="url(#arrowCyan)" />
  <path d="M 246 435 L 308 435" class="track-flow" stroke="#10B981" marker-end="url(#arrowEmerald)" />
  <path d="M 576 185 L 614 185 L 614 268 L 648 268" class="track-flow" stroke="#38BDF8" marker-end="url(#arrowCyan)" />
  <path d="M 576 435 L 614 435 L 614 316 L 648 316" class="track-flow" stroke="#10B981" marker-end="url(#arrowEmerald)" />
  <path d="M 756 364 L 756 426" class="track-flow" stroke="#F59E0B" marker-end="url(#arrowAmber)" />
  <path d="M 792 426 L 792 364" class="track-flow" stroke="#F59E0B" marker-end="url(#arrowAmber)" />
  <path d="M 900 268 L 932 268 L 932 212 L 962 212" class="track-flow" stroke="#F43F5E" marker-end="url(#arrowCoral)" />
  <path d="M 900 316 L 932 316 L 932 412 L 962 412" class="track-flow" stroke="#A78BFA" marker-end="url(#arrowViolet)" />

  <!-- Glowing Moving Pulses -->
  <circle r="4.5" fill="#7DD3FC" filter="url(#glow)">
    <animateMotion dur="1.4s" repeatCount="indefinite"><mpath href="#p_ct_unet" /></animateMotion>
  </circle>
  <circle r="4.5" fill="#6EE7B7" filter="url(#glow)">
    <animateMotion dur="1.4s" begin="0.35s" repeatCount="indefinite"><mpath href="#p_lab_cat" /></animateMotion>
  </circle>
  <circle r="4.8" fill="#7DD3FC" filter="url(#glow)">
    <animateMotion dur="2.1s" begin="0.4s" repeatCount="indefinite"><mpath href="#p_unet_fusion" /></animateMotion>
  </circle>
  <circle r="4.8" fill="#6EE7B7" filter="url(#glow)">
    <animateMotion dur="2.1s" begin="0.9s" repeatCount="indefinite"><mpath href="#p_cat_fusion" /></animateMotion>
  </circle>
  <circle r="4.2" fill="#FCD34D" filter="url(#glow)">
    <animateMotion dur="1.5s" begin="0.2s" repeatCount="indefinite"><mpath href="#p_fusion_rag" /></animateMotion>
  </circle>
  <circle r="4.2" fill="#FCD34D" filter="url(#glow)">
    <animateMotion dur="1.5s" begin="0.95s" repeatCount="indefinite"><mpath href="#p_rag_fusion" /></animateMotion>
  </circle>
  <circle r="4.8" fill="#FDA4AF" filter="url(#glow)">
    <animateMotion dur="1.9s" begin="0.6s" repeatCount="indefinite"><mpath href="#p_fusion_ui" /></animateMotion>
  </circle>
  <circle r="4.8" fill="#DDD6FE" filter="url(#glow)">
    <animateMotion dur="1.9s" begin="1.1s" repeatCount="indefinite"><mpath href="#p_fusion_pdf" /></animateMotion>
  </circle>

  <text x="614" y="175" text-anchor="middle" class="edge-label" fill="#7DD3FC">Imaging Tier</text>
  <text x="614" y="454" text-anchor="middle" class="edge-label" fill="#6EE7B7">Clinical Tier</text>
  <text x="744" y="399" text-anchor="end" class="edge-label" fill="#FCD34D">Query</text>
  <text x="804" y="399" text-anchor="start" class="edge-label" fill="#FCD34D">Citations</text>

  <!-- Column 1 -->
  <g>
    <rect class="card" x="36" y="128" width="210" height="114" stroke="#38BDF8" />
    <rect x="36" y="128" width="6" height="114" rx="3" fill="#38BDF8" />
    <text x="54" y="154" class="card-title">CT Scan Input</text>
    <text x="54" y="172" class="card-sub" fill="#38BDF8">2D Slice / 3D NIfTI (.nii.gz)</text>
    <text x="54" y="194" class="card-body">• Liver HU window [-100, 200]</text>
    <text x="54" y="212" class="card-body">• Canonical RAS alignment</text>
    <text x="54" y="230" class="card-body">• Optional single-modality run</text>
  </g>
  <g>
    <rect class="card" x="36" y="378" width="210" height="114" stroke="#10B981" />
    <rect x="36" y="378" width="6" height="114" rx="3" fill="#10B981" />
    <text x="54" y="404" class="card-title">Blood Panel Input</text>
    <text x="54" y="422" class="card-sub" fill="#10B981">CSV · JSON · Clinical Form</text>
    <text x="54" y="444" class="card-body">• Schema & clamping validation</text>
    <text x="54" y="462" class="card-body">• Zero fabricated lab values</text>
    <text x="54" y="480" class="card-body">• Strict unpaired-cohort guard</text>
  </g>

  <!-- Column 2 -->
  <g>
    <rect class="card" x="312" y="114" width="264" height="142" stroke="#38BDF8" />
    <rect x="312" y="114" width="264" height="5" rx="2.5" fill="#38BDF8" />
    <text x="328" y="142" class="card-title">Tool 1 · 2.5D ResNet34 U-Net</text>
    <text x="328" y="160" class="card-sub" fill="#38BDF8">PyTorch · Focal Tversky Loss + AMP</text>
    <text x="328" y="182" class="card-body">• 0.9590 Liver Dice | 0.7663 Tumor Dice</text>
    <text x="328" y="200" class="card-body">• 100% (7/7) locked-test tumor recall</text>
    <text x="328" y="218" class="card-body">• Lesion count, T/L ratio & overlay PNG</text>
    <rect x="328" y="228" width="224" height="20" rx="5" fill="#0C4A6E" />
    <text x="440" y="242" text-anchor="middle" class="badge-text" fill="#BAE6FD">Auto-Fetch: GitHub Release v1.0.0</text>
  </g>
  <g>
    <rect class="card" x="312" y="364" width="264" height="142" stroke="#10B981" />
    <rect x="312" y="364" width="264" height="5" rx="2.5" fill="#10B981" />
    <text x="328" y="392" class="card-title">Tool 2 · Calibrated CatBoost</text>
    <text x="328" y="410" class="card-sub" fill="#10B981">Platt Calibration + TreeSHAP</text>
    <text x="328" y="432" class="card-body">• Biomarkers: ALBI, APRI, Bili/Alb</text>
    <text x="328" y="450" class="card-body">• 0.8530 PR-AUC | 0.7106 CV ROC-AUC</text>
    <text x="328" y="468" class="card-body">• 0.9667 test recall | 0.1777 Brier</text>
    <rect x="328" y="478" width="224" height="20" rx="5" fill="#064E3B" />
    <text x="440" y="492" text-anchor="middle" class="badge-text" fill="#A7F3D0">Live Per-Patient SHAP Attribution</text>
  </g>

  <!-- Column 3 -->
  <g>
    <rect class="card" x="652" y="216" width="248" height="148" stroke="#F43F5E" />
    <rect x="652" y="216" width="248" height="5" rx="2.5" fill="#F43F5E" />
    <text x="668" y="244" class="card-title">LangGraph Triage Fusion</text>
    <text x="668" y="262" class="card-sub" fill="#FB7185">Deterministic Safety Escalation</text>
    <rect x="668" y="274" width="216" height="26" rx="6" fill="#4C0519" stroke="#F43F5E" stroke-width="1" />
    <text x="776" y="291" text-anchor="middle" class="badge-text" fill="#FFE4E6">max(Imaging_Tier, Clinical_Tier)</text>
    <text x="668" y="319" class="card-body">• HIGH / MODERATE / LOW routing</text>
    <text x="668" y="337" class="card-body">• Both absent -> INDETERMINATE</text>
    <text x="668" y="353" class="card-body">• Preserves single-modality honesty</text>
  </g>
  <g>
    <rect class="card" x="652" y="430" width="248" height="114" stroke="#F59E0B" />
    <rect x="652" y="430" width="248" height="5" rx="2.5" fill="#F59E0B" />
    <text x="668" y="458" class="card-title">Tool 3 · ChromaDB RAG</text>
    <text x="668" y="476" class="card-sub" fill="#FBBF24">all-MiniLM-L6-v2 Embeddings</text>
    <text x="668" y="498" class="card-body">• AASLD, LI-RADS & EASL rules</text>
    <text x="668" y="516" class="card-body">• Auto-seeded on cold cloud boot</text>
    <text x="668" y="534" class="card-body">• Grounded guideline citations</text>
  </g>

  <!-- Column 4 -->
  <g>
    <rect class="card" x="966" y="148" width="198" height="128" stroke="#F43F5E" />
    <rect x="966" y="148" width="6" height="128" rx="3" fill="#F43F5E" />
    <text x="984" y="176" class="card-title">Streamlit CDSS UI</text>
    <text x="984" y="194" class="card-sub" fill="#FB7185">Cloud Clinical Workspace</text>
    <text x="984" y="216" class="card-body">• Priority banner & overlays</text>
    <text x="984" y="234" class="card-body">• Gated validation sandbox</text>
    <rect x="982" y="246" width="168" height="20" rx="5" fill="#1E293B" />
    <text x="1066" y="260" text-anchor="middle" class="badge-text" fill="#F8FAFC">streamlit.app · Live</text>
  </g>
  <g>
    <rect class="card" x="966" y="348" width="198" height="128" stroke="#A78BFA" />
    <rect x="966" y="348" width="6" height="128" rx="3" fill="#A78BFA" />
    <text x="984" y="376" class="card-title">Clinical PDF Report</text>
    <text x="984" y="394" class="card-sub" fill="#C4B5FD">fpdf2 Consult Export</text>
    <text x="984" y="416" class="card-body">• Embedded CT overlay PNG</text>
    <text x="984" y="434" class="card-body">• Embedded TreeSHAP chart</text>
    <text x="984" y="452" class="card-body">• Citations & safety footer</text>
  </g>

  <!-- Bottom Ops Bar -->
  <rect x="36" y="592" width="1128" height="66" rx="12" fill="#0F172A" stroke="#334155" stroke-width="1.4" />
  <circle cx="62" cy="625" r="6" fill="#10B981">
    <animate attributeName="opacity" values="1;0.35;1" dur="1.8s" repeatCount="indefinite" />
  </circle>
  <text x="80" y="620" class="card-title" style="font-size:13px;">PRODUCTION VERIFICATION & CLOUD RUNTIME</text>
  <text x="80" y="640" class="card-body">GitHub Actions CI (27 Safety & Biomarker Tests + Ruff)   ·   Docker (python:3.12-slim, CPU PyTorch)   ·   Headless OpenCV   ·   v1.0.0 Release Weights</text>
  <rect x="996" y="611" width="150" height="28" rx="8" fill="#064E3B" stroke="#10B981" stroke-width="1" />
  <text x="1071" y="629" text-anchor="middle" class="badge-text" fill="#6EE7B7">CI PASSING · 27/27</text>
</svg>
"""

svg_path = OUT_DIR / "pipeline_architecture.svg"
svg_path.write_text(svg_content, encoding="utf-8", newline="\n")
print(f"[OK] Saved SVG: {svg_path} ({svg_path.stat().st_size:,} bytes)")

# 2. LinkedIn 1600x900 30fps Looping MP4 + GIF
W, H, FPS, N_FRAMES = 1600, 900, 30, 240

def _load_font(size: int, bold: bool = False, mono: bool = False):
    names = ["consolab.ttf", "consola.ttf"] if mono else (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"])
    for name in names:
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()

F_TITLE, F_SUB, F_COL = _load_font(28, True), _load_font(16), _load_font(14, True)
F_CARD_T, F_CARD_S, F_BODY = _load_font(19, True), _load_font(14, True), _load_font(14)
F_BADGE, F_EDGE = _load_font(13, True, True), _load_font(13, True)

PATHS = [
    ([(332, 240), (416, 240)], (56, 189, 248), 0.00),
    ([(332, 570), (416, 570)], (16, 185, 129), 0.25),
    ([(768, 240), (818, 240), (818, 355), (866, 355)], (56, 189, 248), 0.15),
    ([(768, 570), (818, 570), (818, 415), (866, 415)], (16, 185, 129), 0.40),
    ([(1004, 480), (1004, 560)], (245, 158, 11), 0.10),
    ([(1056, 560), (1056, 480)], (245, 158, 11), 0.60),
    ([(1196, 355), (1240, 355), (1240, 278), (1280, 278)], (244, 63, 94), 0.30),
    ([(1196, 415), (1240, 415), (1240, 540), (1280, 540)], (167, 139, 250), 0.55),
]

def _plen(pts):
    return sum(math.hypot(pts[i+1][0] - pts[i][0], pts[i+1][1] - pts[i][1]) for i in range(len(pts)-1))

def _pat(pts, dist):
    rem = dist
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        seg = math.hypot(x2 - x1, y2 - y1)
        if seg > 1e-6 and rem <= seg:
            t = rem / seg
            return (x1 + (x2 - x1) * t, y1 + (y2 - y1) * t)
        rem -= seg
    return pts[-1]

def _dashed(draw, pts, color, phase):
    total = _plen(pts)
    pos = -(phase % 26.0)
    while pos < total:
        s, e = max(0.0, pos), min(total, pos + 12.0)
        if e > s:
            draw.line([_pat(pts, s), _pat(pts, e)], fill=color, width=3)
        pos += 26.0

def _arrow(draw, pts, color):
    x1, y1 = pts[-2]
    x2, y2 = pts[-1]
    mag = math.hypot(x2 - x1, y2 - y1) or 1.0
    ux, uy = (x2 - x1) / mag, (y2 - y1) / mag
    px, py = -uy, ux
    draw.polygon([(x2, y2), (x2 - ux * 11 + px * 6, y2 - uy * 11 + py * 6), (x2 - ux * 11 - px * 6, y2 - uy * 11 - py * 6)], fill=color)

img = Image.new("RGB", (W, H), (11, 17, 32))
d = ImageDraw.Draw(img)
for gx in (375, 818, 1240):
    for gy in range(114, 740, 14):
        d.line([(gx, gy), (gx, min(740, gy + 6))], fill=(30, 41, 59), width=2)

d.text((48, 34), "LIVER PRE-CANCER MULTIMODAL TRIAGE PIPELINE", font=F_TITLE, fill=(248, 250, 252))
d.text((48, 70), "Conservative Clinical Decision-Support Architecture  |  Unpaired Modality Safety  |  Automated PDF Synthesis", font=F_SUB, fill=(148, 163, 184))
d.rounded_rectangle((1154, 34, 1552, 74), radius=20, fill=(23, 37, 84), outline=(56, 189, 248), width=2)
d.text((1353, 54), "PyTorch  |  CatBoost  |  LangGraph  |  ChromaDB", font=F_BADGE, fill=(125, 211, 252), anchor="mm")

for cx, label in [(190, "01 · CLINICAL INPUTS"), (592, "02 · PARALLEL ML ENGINES"), (1031, "03 · FUSION & EVIDENCE RAG"), (1416, "04 · CLINICAL DELIVERY")]:
    d.text((cx, 114), label, font=F_COL, fill=(100, 116, 139), anchor="mm")

for pts, _, _ in PATHS:
    d.line(pts, fill=(30, 41, 59), width=5)

d.text((818, 224), "Imaging Tier", font=F_EDGE, fill=(125, 211, 252), anchor="mm")
d.text((818, 592), "Clinical Tier", font=F_EDGE, fill=(110, 231, 183), anchor="mm")
d.text((988, 520), "Query", font=F_EDGE, fill=(252, 211, 77), anchor="rm")
d.text((1072, 520), "Citations", font=F_EDGE, fill=(252, 211, 77), anchor="lm")

def card(box, accent, title, sub, bullets, pill=None, pill_bg=None, pill_fg=None, left_bar=False):
    x1, y1, x2, y2 = box
    d.rounded_rectangle(box, radius=14, fill=(17, 24, 39), outline=accent, width=2)
    if left_bar:
        d.rounded_rectangle((x1, y1, x1 + 8, y2), radius=4, fill=accent)
    else:
        d.rounded_rectangle((x1, y1, x2, y1 + 7), radius=3, fill=accent)
    tx = x1 + (22 if left_bar else 18)
    d.text((tx, y1 + 20), title, font=F_CARD_T, fill=(248, 250, 252))
    d.text((tx, y1 + 46), sub, font=F_CARD_S, fill=accent)
    by = y1 + 74
    for b in bullets:
        d.text((tx, by), f"•  {b}", font=F_BODY, fill=(203, 213, 225))
        by += 23
    if pill:
        d.rounded_rectangle((tx, y2 - 36, x2 - 18, y2 - 10), radius=7, fill=pill_bg)
        d.text(((tx + x2 - 18) / 2, y2 - 23), pill, font=F_BADGE, fill=pill_fg, anchor="mm")

card((48, 162, 332, 318), (56, 189, 248), "CT Scan Input", "2D Slice / 3D NIfTI (.nii.gz)", ["Liver HU window [-100, 200]", "Canonical RAS alignment", "Supports CT-only execution"], left_bar=True)
card((48, 492, 332, 648), (16, 185, 129), "Blood Panel Input", "CSV  |  JSON  |  Clinical Form", ["Schema & clamping checks", "Zero fabricated lab values", "Unpaired-cohort data guard"], left_bar=True)
card((420, 146, 768, 334), (56, 189, 248), "Tool 1 · 2.5D ResNet34 U-Net", "PyTorch · Focal Tversky + AMP", ["0.9590 Liver | 0.7663 Tumor Dice", "100% (7/7) locked-test recall", "Lesion count, T/L ratio & overlay"], pill="Auto-Fetch: GitHub Release v1.0.0", pill_bg=(12, 74, 110), pill_fg=(186, 230, 253))
card((420, 476, 768, 664), (16, 185, 129), "Tool 2 · Calibrated CatBoost", "Platt Calibration + TreeSHAP", ["ALBI, APRI & Bili/Alb features", "0.8530 PR-AUC | 0.7106 ROC-AUC", "0.9667 recall | 0.1777 Brier"], pill="Live Per-Patient SHAP Attribution", pill_bg=(6, 78, 59), pill_fg=(167, 243, 208))
card((870, 276, 1196, 478), (244, 63, 94), "LangGraph Triage Fusion", "Conservative Safety State Machine", ["HIGH / MODERATE / LOW routing", "Both absent -> INDETERMINATE", "Preserves single-modality honesty"], pill="max(Imaging_Tier, Clinical_Tier)", pill_bg=(76, 5, 25), pill_fg=(255, 228, 230))
card((870, 564, 1196, 718), (245, 158, 11), "Tool 3 · ChromaDB RAG", "all-MiniLM-L6-v2 Embeddings", ["AASLD, LI-RADS & EASL rules", "Auto-seeded on cold cloud boot", "Grounded clinical citations"])
card((1284, 192, 1552, 366), (244, 63, 94), "Streamlit CDSS UI", "Live Clinical Workspace", ["Priority banner & overlays", "Gated validation sandbox"], pill="liver-precancer-agent.streamlit.app", pill_bg=(30, 41, 59), pill_fg=(248, 250, 252), left_bar=True)
card((1284, 452, 1552, 626), (167, 139, 250), "Clinical PDF Report", "fpdf2 Consult Export", ["Embedded CT overlay PNG", "Embedded TreeSHAP chart", "Citations & safety footer"], left_bar=True)

d.rounded_rectangle((48, 768, 1552, 856), radius=14, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
d.text((104, 788), "PRODUCTION VERIFICATION & CLOUD RUNTIME", font=F_CARD_S, fill=(248, 250, 252))
d.text((104, 816), "GitHub Actions CI (27 Safety & Biomarker Tests + Ruff)   ·   Docker (python:3.12-slim, CPU PyTorch)   ·   Headless OpenCV   ·   v1.0.0 Release Weights", font=F_BODY, fill=(203, 213, 225))
d.rounded_rectangle((1330, 792, 1530, 832), radius=10, fill=(6, 78, 59), outline=(16, 185, 129), width=2)
d.text((1430, 812), "CI PASSING  ·  27/27", font=F_BADGE, fill=(110, 231, 183), anchor="mm")

mp4_path = OUT_DIR / "pipeline_architecture_linkedin.mp4"
gif_path = OUT_DIR / "pipeline_architecture_linkedin.gif"
writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
gif_frames = []

for f_idx in range(N_FRAMES):
    t = f_idx / N_FRAMES
    frame = img.copy()
    fd = ImageDraw.Draw(frame)
    r = 7 + 2.2 * math.sin(2 * math.pi * t * 3)
    fd.ellipse((74 - r - 3, 812 - r - 3, 74 + r + 3, 812 + r + 3), fill=(6, 78, 59))
    fd.ellipse((74 - r, 812 - r, 74 + r, 812 + r), fill=(16, 185, 129))
    for pts, col, off in PATHS:
        _dashed(fd, pts, col, phase=t * 156.0)
        _arrow(fd, pts, col)
        total = _plen(pts)
        for k in (0.0, 0.5):
            px, py = _pat(pts, ((t * 2.0 + off + k) % 1.0) * total)
            halo = tuple(min(255, int(c * 0.45 + 30)) for c in col)
            core = tuple(min(255, c + 70) for c in col)
            fd.ellipse((px - 10, py - 10, px + 10, py + 10), fill=halo)
            fd.ellipse((px - 6, py - 6, px + 6, py + 6), fill=col)
            fd.ellipse((px - 3, py - 3, px + 3, py + 3), fill=core)
    writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
    if f_idx % 2 == 0:
        gif_frames.append(frame.resize((960, 540), Image.Resampling.LANCZOS).quantize(colors=128))

writer.release()
gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=67, loop=0, optimize=True)
print(f"[OK] Saved MP4: {mp4_path} ({mp4_path.stat().st_size / 1024:.1f} KB)")
print(f"[OK] Saved GIF: {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")

# 3. Ensure README.md embeds the SVG cleanly
readme = Path("README.md")
text = readme.read_text(encoding="utf-8")
if "pipeline_architecture.svg" not in text:
    section = (
        "## System Architecture\n\n"
        "![Liver Pre-Cancer Multimodal Triage Architecture](docs/assets/pipeline_architecture.svg)\n\n"
        "*End-to-end multimodal pipeline: parallel 2.5D CT segmentation and Platt-calibrated hepatology risk scoring "
        "converge in LangGraph under conservative `max(Imaging_Tier, Clinical_Tier)` escalation, grounded via ChromaDB RAG "
        "and delivered through Streamlit and automated `fpdf2` clinical PDF reports.*\n"
    )
    updated = text.replace("## Application Preview", f"{section}\n## Application Preview", 1) if "## Application Preview" in text else (text.rstrip() + "\n\n" + section)
    readme.write_text(updated, encoding="utf-8", newline="\n")
    print("[OK] Embedded pipeline_architecture.svg in README.md")
