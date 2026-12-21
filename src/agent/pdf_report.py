from datetime import datetime
import html
import io
from pathlib import Path
import re
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

NAVY = (15, 76, 129)
DARK = (15, 23, 42)
BODY = (51, 65, 85)
MUTED = (100, 116, 139)
BORDER = (203, 213, 225)
CARD_BG = (248, 250, 252)
WHITE = (255, 255, 255)
RED_BAR = (198, 40, 40)

TIER_PALETTE: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], str]] = {
    "HIGH": ((220, 38, 38), (254, 242, 242), "HIGH PRIORITY"),
    "MODERATE": ((217, 119, 6), (255, 251, 235), "MODERATE PRIORITY"),
    "LOW": ((22, 163, 74), (240, 253, 244), "LOW PRIORITY"),
    "INDETERMINATE": ((100, 116, 139), (248, 250, 252), "INDETERMINATE"),
}

UNICODE_REPLACEMENTS = {
    "\u2014": " - ",
    "\u2013": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2022": "-",
    "\u00b7": "|",
    "\u00a0": " ",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u00b5": "u",
    "\u03bc": "u",
    "\u00b3": "3",
    "\u2192": "->",
}


def _clean_text(value: Any) -> str:
    text = str(value if value is not None else "")
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    for src, dst in UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text.encode("latin-1", "replace").decode("latin-1")


def _resolve_existing_path(path_str: str | None, project_root: Path | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.exists():
        return p
    if project_root is not None:
        alt = project_root / p
        if alt.exists():
            return alt
    return None


def _build_shap_png_bytes(drivers: list[dict[str, Any]]) -> io.BytesIO | None:
    if not drivers:
        return None

    top = list(reversed(drivers[:6]))
    labels = [_clean_text(f"{d.get('feature', '')} ({d.get('value', '')})") for d in top]
    values = [float(d.get("shap_impact", 0.0)) for d in top]
    colors = ["#C62828" if v > 0 else "#0F4C81" for v in values]

    fig = Figure(figsize=(6.4, 2.9), dpi=160)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(labels, values, color=colors, height=0.56, edgecolor="none")
    ax.axvline(0, color="#64748B", linewidth=1.0)
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)

    max_abs = max((abs(v) for v in values), default=0.1)
    pad = max_abs * 0.24
    ax.set_xlim(-max_abs - pad, max_abs + pad)

    for bar, val in zip(bars, values):
        offset = max_abs * 0.03
        x_pos = val + offset if val >= 0 else val - offset
        ha = "left" if val >= 0 else "right"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.2,
            color="#334155",
            fontweight="semibold",
        )

    ax.set_xlabel("Attribution Impact on Stage 3-4 Log-Odds", fontsize=8.5, color="#475569")
    ax.set_title(
        "Per-Patient Risk Drivers (Red = Elevates Risk)",
        fontsize=10.0,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax.tick_params(axis="both", labelsize=8.2, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    fig.tight_layout()

    buf = io.BytesIO()
    canvas.print_png(buf)
    buf.seek(0)
    return buf


class ClinicalReportPDF(FPDF):
    def __init__(self, patient_ref: str, generated_at: str):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.patient_ref = _clean_text(patient_ref)
        self.generated_at = _clean_text(generated_at)
        self.alias_nb_pages()
        self.set_margins(left=14, top=14, right=14)
        self.set_auto_page_break(auto=True, margin=16)

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(*MUTED)
        self.cell(
            self.epw * 0.65,
            5,
            text="LIVER PRE-CANCER CLINICAL TRIAGE REPORT",
            align="L",
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )
        self.set_font("Helvetica", "", 8)
        self.cell(
            self.epw * 0.35,
            5,
            text=f"Ref: {self.patient_ref}",
            align="R",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_draw_color(*BORDER)
        self.line(self.l_margin, self.get_y() + 1, self.w - self.r_margin, self.get_y() + 1)
        self.ln(4)

    def footer(self):
        self.set_y(-13)
        self.set_draw_color(*BORDER)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_y(-11)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(*MUTED)
        self.cell(
            self.epw * 0.80,
            4,
            text=(
                "Clinical Decision-Support Research Prototype - Not a standalone medical diagnosis. "
                "Confirm findings with radiology & hepatology specialists."
            ),
            align="L",
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )
        self.cell(
            self.epw * 0.20,
            4,
            text=f"Page {self.page_no()} of {{nb}}",
            align="R",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    def ensure_space(self, needed_mm: float):
        if self.get_y() + needed_mm > self.page_break_trigger:
            self.add_page()

    def draw_section_title(self, kicker: str, title: str, active: bool):
        self.ensure_space(16)
        self.ln(3)
        self.set_font("Helvetica", "B", 7.5)
        self.set_text_color(*MUTED)
        self.cell(
            self.epw * 0.78,
            4,
            text=_clean_text(kicker).upper(),
            align="L",
            new_x=XPos.RIGHT,
            new_y=YPos.TOP,
        )
        badge_txt = "ACTIVE" if active else "OMITTED"
        badge_fg = (3, 105, 161) if active else MUTED
        badge_bg = (224, 242, 254) if active else (241, 245, 249)
        self.set_fill_color(*badge_bg)
        self.set_text_color(*badge_fg)
        self.set_font("Helvetica", "B", 7)
        self.cell(
            self.epw * 0.22,
            4.5,
            text=badge_txt,
            border=0,
            align="C",
            fill=True,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(*DARK)
        self.cell(
            self.epw,
            6.5,
            text=_clean_text(title),
            align="L",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_draw_color(*NAVY)
        self.set_line_width(0.45)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_line_width(0.2)
        self.ln(3)

    def draw_metric_row(self, items: list[tuple[str, str]]):
        if not items:
            return
        self.ensure_space(17)
        gap = 3.0
        n = len(items)
        card_w = (self.epw - gap * (n - 1)) / n
        card_h = 14.0
        y0 = self.get_y()

        for idx, (label, val) in enumerate(items):
            x = self.l_margin + idx * (card_w + gap)
            self.set_fill_color(*CARD_BG)
            self.set_draw_color(*BORDER)
            self.rect(x, y0, card_w, card_h, style="DF")

            self.set_xy(x + 2.5, y0 + 2.0)
            self.set_font("Helvetica", "", 7.2)
            self.set_text_color(*MUTED)
            self.cell(card_w - 5, 3.8, text=_clean_text(label), align="L")

            self.set_xy(x + 2.5, y0 + 6.4)
            self.set_font("Helvetica", "B", 10.5)
            self.set_text_color(*DARK)
            self.cell(card_w - 5, 5.5, text=_clean_text(val), align="L")

        self.set_xy(self.l_margin, y0 + card_h + 3.5)

    def draw_embedded_image(self, image_source: Path | io.BytesIO, caption: str, max_h_mm: float = 72.0):
        try:
            if isinstance(image_source, io.BytesIO):
                image_source.seek(0)
                with Image.open(image_source) as im:
                    iw, ih = im.size
                image_source.seek(0)
            else:
                with Image.open(image_source) as im:
                    iw, ih = im.size
            if iw <= 0 or ih <= 0:
                return
        except Exception:
            return

        target_w = self.epw
        target_h = target_w * (ih / iw)
        if target_h > max_h_mm:
            target_h = max_h_mm
            target_w = target_h * (iw / ih)

        self.ensure_space(target_h + 9)
        x_pos = self.l_margin + (self.epw - target_w) / 2.0
        y_pos = self.get_y()
        self.set_draw_color(*BORDER)
        self.rect(x_pos - 0.6, y_pos - 0.6, target_w + 1.2, target_h + 1.2, style="D")

        try:
            self.image(image_source, x=x_pos, y=y_pos, w=target_w, h=target_h)
        except Exception:
            return

        self.set_xy(self.l_margin, y_pos + target_h + 1.6)
        self.set_font("Helvetica", "I", 7.8)
        self.set_text_color(*MUTED)
        self.cell(
            self.epw,
            4.2,
            text=_clean_text(caption),
            align="C",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(2.5)

    def draw_wrapped_note(self, text: str, bg: tuple[int, int, int] = CARD_BG, accent: tuple[int, int, int] = BORDER):
        clean = _clean_text(text)
        if not clean:
            return
        self.set_font("Helvetica", "", 8.8)
        lines = self.multi_cell(
            self.epw - 8,
            4.6,
            text=clean,
            dry_run=True,
            output="LINES",
        )
        box_h = max(11.0, len(lines) * 4.6 + 6.0)
        self.ensure_space(box_h + 2)

        y0 = self.get_y()
        self.set_fill_color(*bg)
        self.set_draw_color(*BORDER)
        self.rect(self.l_margin, y0, self.epw, box_h, style="DF")
        self.set_fill_color(*accent)
        self.rect(self.l_margin, y0, 1.8, box_h, style="F")

        prev_l = self.l_margin
        self.set_left_margin(prev_l + 4.5)
        self.set_xy(prev_l + 4.5, y0 + 3.0)
        self.set_text_color(*BODY)
        self.multi_cell(
            self.w - self.r_margin - (prev_l + 4.5) - 2.0,
            4.6,
            text=clean,
            align="L",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_left_margin(prev_l)
        self.set_xy(prev_l, y0 + box_h + 3.0)


def build_triage_pdf_bytes(
    result: dict[str, Any],
    patient_ref: str,
    context_text: str,
    banner_title: str,
    project_root: Path | None = None,
) -> bytes:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf = ClinicalReportPDF(patient_ref=patient_ref, generated_at=generated_at)
    pdf.add_page()

    # Document Header Bar
    y_top = pdf.get_y()
    pdf.set_fill_color(*NAVY)
    pdf.rect(pdf.l_margin, y_top, pdf.epw, 20.0, style="F")

    pdf.set_xy(pdf.l_margin + 5, y_top + 3.0)
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_text_color(191, 219, 254)
    pdf.cell(pdf.epw - 10, 3.8, text="CLINICAL DECISION SUPPORT SUMMARY", align="L")

    pdf.set_xy(pdf.l_margin + 5, y_top + 7.2)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(*WHITE)
    pdf.cell(pdf.epw - 60, 7.0, text="Liver Pre-Cancer Clinical Triage Report", align="L")

    pdf.set_xy(pdf.w - pdf.r_margin - 55, y_top + 4.5)
    pdf.set_font("Helvetica", "", 7.8)
    pdf.set_text_color(226, 232, 240)
    pdf.cell(50, 4.0, text=f"Ref: {_clean_text(patient_ref)[:24]}", align="R")
    pdf.set_xy(pdf.w - pdf.r_margin - 55, y_top + 9.2)
    pdf.cell(50, 4.0, text=f"Generated: {generated_at}", align="R")

    pdf.set_xy(pdf.l_margin, y_top + 23.0)

    # Context metadata line
    clean_context = _clean_text(context_text)
    if clean_context:
        pdf.set_font("Helvetica", "", 8.2)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(
            pdf.epw,
            4.2,
            text=clean_context,
            align="L",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(2.0)

    # Overall Priority Banner
    priority = str(result.get("overall_triage_priority", "INDETERMINATE")).upper()
    accent, tint, tier_label = TIER_PALETTE.get(priority, TIER_PALETTE["INDETERMINATE"])
    rationale = _clean_text(result.get("triage_rationale", ""))

    pdf.set_font("Helvetica", "", 8.8)
    rat_lines = pdf.multi_cell(
        pdf.epw - 10,
        4.6,
        text=rationale,
        dry_run=True,
        output="LINES",
    ) if rationale else []
    banner_h = 15.0 + len(rat_lines) * 4.6 + (3.0 if rat_lines else 0.0)
    pdf.ensure_space(banner_h + 2)

    by0 = pdf.get_y()
    pdf.set_fill_color(*tint)
    pdf.set_draw_color(*accent)
    pdf.rect(pdf.l_margin, by0, pdf.epw, banner_h, style="DF")
    pdf.set_fill_color(*accent)
    pdf.rect(pdf.l_margin, by0, 2.4, banner_h, style="F")

    pdf.set_xy(pdf.l_margin + 5.5, by0 + 3.5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*DARK)
    pdf.cell(pdf.epw - 48, 6.5, text=_clean_text(banner_title), align="L")

    pdf.set_xy(pdf.w - pdf.r_margin - 40, by0 + 3.8)
    pdf.set_fill_color(*accent)
    pdf.set_text_color(*WHITE)
    pdf.set_font("Helvetica", "B", 7.8)
    pdf.cell(35, 5.8, text=tier_label, align="C", fill=True)

    if rat_lines:
        prev_l = pdf.l_margin
        pdf.set_left_margin(prev_l + 5.5)
        pdf.set_xy(prev_l + 5.5, by0 + 12.2)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(*BODY)
        pdf.multi_cell(
            pdf.epw - 9.0,
            4.6,
            text=rationale,
            align="L",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_left_margin(prev_l)

    pdf.set_xy(pdf.l_margin, by0 + banner_h + 3.5)

    # Section 1: Radiology
    vis = result.get("vision_result")
    pdf.draw_section_title("Radiology", "CT Liver & Lesion Segmentation", bool(vis))
    if vis:
        pdf.draw_metric_row(
            [
                ("Imaging Tier", str(vis.get("imaging_risk_tier", "N/A"))),
                ("Detected Lesions", str(vis.get("lesion_count", 0))),
                ("Tumor / Liver Ratio", f"{vis.get('tumor_to_liver_ratio_pct', 0.0)}%"),
                ("Input Format", str(vis.get("input_type", "N/A")).replace("_", " ")),
            ]
        )
        overlay_path = _resolve_existing_path(vis.get("overlay_path"), project_root)
        if overlay_path:
            scan_name = Path(str(vis.get("input_path", "scan"))).name
            pdf.draw_embedded_image(
                overlay_path,
                caption=f"CT Segmentation Overlay - {scan_name}",
                max_h_mm=70.0,
            )
        summary = vis.get("clinical_summary", "")
        if summary:
            pdf.draw_wrapped_note(summary, bg=CARD_BG, accent=NAVY)
    else:
        pdf.draw_wrapped_note(
            "CT imaging was omitted for this assessment. Provide a windowed 2D slice or 3D NIfTI volume "
            "to enable liver and focal lesion segmentation."
        )

    # Section 2: Hepatology
    tab = result.get("tabular_result")
    pdf.draw_section_title("Hepatology", "Cirrhosis Risk Stratification", bool(tab))
    if tab:
        prob = float(tab.get("advanced_cirrhosis_probability", 0.0))
        group_label = str(tab.get("predicted_stage_group", "N/A")).split(" (")[0]
        pdf.draw_metric_row(
            [
                ("Clinical Tier", str(tab.get("clinical_risk_tier", "N/A"))),
                ("Stage 3-4 Prob", f"{prob:.1%}"),
                ("Predicted Group", group_label),
            ]
        )
        bio = tab.get("engineered_biomarkers") or {}
        if bio:
            pdf.draw_metric_row(
                [
                    ("ALBI Score", str(bio.get("albi_score", "N/A"))),
                    ("APRI Score", str(bio.get("apri_score", "N/A"))),
                    ("Bili / Alb Ratio", str(bio.get("bilirubin_albumin_ratio", "N/A"))),
                    ("Symptom Count", str(bio.get("symptom_sign_count", "N/A"))),
                ]
            )

        drivers = tab.get("top_shap_drivers") or []
        shap_buf = _build_shap_png_bytes(drivers)
        if shap_buf is not None:
            pdf.draw_embedded_image(
                shap_buf,
                caption="Per-Patient Risk Driver Attribution (Red elevates Stage 3-4 cirrhosis risk)",
                max_h_mm=66.0,
            )
        tab_summary = tab.get("clinical_summary", "")
        if tab_summary:
            pdf.draw_wrapped_note(tab_summary, bg=CARD_BG, accent=NAVY)
    else:
        pdf.draw_wrapped_note(
            "No patient blood panel was attached for this assessment. Blood values are never fabricated "
            "or pulled from unrelated public cohorts."
        )

    # Section 3: Clinical Practice Guidelines
    hits = result.get("rag_guidelines") or []
    pdf.draw_section_title("Evidence Synthesis", "Clinical Practice Guidelines", bool(hits))
    if hits:
        for h in hits:
            title = _clean_text(h.get("title", "Guideline Reference"))
            gid = _clean_text(h.get("id", ""))
            dist = _clean_text(h.get("distance", ""))
            excerpt = _clean_text(h.get("excerpt", ""))
            header_line = f"{title} ({gid} | distance: {dist})" if gid else title
            pdf.ensure_space(18)
            pdf.set_font("Helvetica", "B", 9.0)
            pdf.set_text_color(*NAVY)
            pdf.multi_cell(
                pdf.epw,
                4.5,
                text=header_line,
                align="L",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            pdf.set_font("Helvetica", "", 8.4)
            pdf.set_text_color(*BODY)
            pdf.multi_cell(
                pdf.epw,
                4.3,
                text=excerpt,
                align="L",
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
            pdf.ln(2.5)
    else:
        pdf.draw_wrapped_note("No clinical guideline passages retrieved for this assessment.")

    errs = result.get("errors") or []
    if errs:
        pdf.draw_section_title("System Warnings", "Processing Notes", True)
        pdf.draw_wrapped_note("; ".join(_clean_text(e) for e in errs), bg=(255, 251, 235), accent=(217, 119, 6))

    raw = pdf.output()
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    return raw.encode("latin-1")
