"""
ui_theme.py - Giao diện (theme) cho streamlit_app.py
Hệ thống báo cháy sớm qua CCTV - NASA #8

Tách riêng toàn bộ CSS, HTML và kiểu biểu đồ để streamlit_app.py chỉ còn logic.
"""

import html as _html
import os
import re
import time

import matplotlib.pyplot as plt
import streamlit as st

# -----------------------------------------------------------------------------
# Bảng màu (HEX cho web, BGR cho OpenCV vẽ lên khung hình)
# -----------------------------------------------------------------------------
INK = "#0e171d"
PANEL = "#15222a"
LINE = "#2a3d47"
TEXT = "#e6eef1"
MUTED = "#93a8b2"
EMBER = "#ff5a1f"
AMBER = "#ffb43a"
SAFE = "#3ddc97"
ALARM = "#ff3d4f"
SMOKE = "#8fb8cc"

BGR_INK = (29, 23, 14)
BGR_BAR = (42, 34, 21)
BGR_SAFE = (151, 220, 61)
BGR_AMBER = (58, 180, 255)
BGR_ALARM = (79, 61, 255)

# Ngưỡng của fusion_score trong src/fusion_and_alert.py
TICK_CANDIDATE = 0.30
TICK_CONFIDENT = 0.60

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;800&display=swap');

:root {
  --ink: #0e171d; --panel: #15222a; --panel-2: #1b2c36; --line: #2a3d47;
  --text: #e6eef1; --muted: #93a8b2;
  --ember: #ff5a1f; --amber: #ffb43a; --safe: #3ddc97; --alarm: #ff3d4f; --smoke: #8fb8cc;
  --heat: linear-gradient(90deg, #2c1b6b 0%, #a31d86 38%, #ff5a1f 68%, #ffd36b 100%);
}

html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input,
.stApp textarea, .stApp [data-baseweb="select"] {
  font-family: 'Be Vietnam Pro', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
  font-family: 'Material Symbols Rounded', 'Material Icons' !important;
}

.stApp { background: var(--ink); color: var(--text); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; max-width: 1480px; }
[data-testid="stSidebar"] { background: #0a1217; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }

/* ---------- Hero ---------- */
.hero { display: flex; justify-content: space-between; align-items: flex-end; gap: 24px;
  flex-wrap: wrap; padding: 2px 0 18px; margin-bottom: 18px; border-bottom: 1px solid var(--line); }
.hero-title { font-size: 1.7rem; font-weight: 800; letter-spacing: -0.01em; line-height: 1.2; }
.hero-text { margin-top: 6px; color: var(--muted); font-size: .95rem; line-height: 1.6; max-width: 66ch; }
.hero-tag { font-size: .84rem; color: var(--muted); text-align: right; line-height: 1.55; }
.hero-tag b { color: var(--text); font-weight: 600; }

/* ---------- Sidebar brand ---------- */
.brand { display: flex; gap: 12px; align-items: center; padding: 2px 0 16px; }
.brand-mark { width: 36px; height: 36px; border-radius: 10px; background: var(--heat);
  display: grid; place-items: center; flex: none; }
.flame { display: block; width: 13px; height: 13px; background: var(--ink);
  border-radius: 50% 0 50% 50%; transform: rotate(-45deg); }
.brand-name { font-weight: 800; font-size: 1rem; line-height: 1.2; }
.brand-sub { font-size: .78rem; color: var(--muted); }
.side-title { font-weight: 600; font-size: .92rem; margin: 20px 0 6px; }

/* ---------- Thanh trạng thái ---------- */
.statusbar { --tone: var(--muted); display: grid; grid-template-columns: minmax(220px, auto) 1fr auto;
  gap: 28px; align-items: center; padding: 16px 22px; background: var(--panel);
  border: 1px solid var(--line); border-left: 6px solid var(--tone); border-radius: 10px; }
.statusbar.tone-normal { --tone: var(--safe); }
.statusbar.tone-warning { --tone: var(--amber); }
.statusbar.tone-alarm { --tone: var(--alarm);
  background: linear-gradient(90deg, rgba(255,61,79,.16), var(--panel) 45%); }
.sb-state { display: flex; gap: 14px; align-items: center; }
.sb-dot { width: 14px; height: 14px; border-radius: 50%; background: var(--tone);
  box-shadow: 0 0 0 5px color-mix(in srgb, var(--tone) 22%, transparent); flex: none; }
.tone-alarm .sb-dot { animation: pulse 1.2s ease-in-out infinite; }
.sb-name { font-size: 1.45rem; font-weight: 800; line-height: 1.15; color: var(--tone); }
.sb-code { font-size: .8rem; color: var(--muted); margin-top: 2px; }
.sb-gauge { position: relative; padding-bottom: 24px; }
.sb-track { position: relative; height: 14px; border-radius: 7px; overflow: hidden;
  background: #0a1217; border: 1px solid var(--line); }
.sb-heat { position: absolute; inset: 0; background: var(--heat); }
.sb-tick { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--text); opacity: .8; }
.sb-scale span { position: absolute; top: 22px; transform: translateX(-50%);
  font-size: .74rem; color: var(--muted); white-space: nowrap; }
.sb-score { text-align: right; }
.sb-score b { display: block; font-size: 2.2rem; font-weight: 800; line-height: 1;
  font-variant-numeric: tabular-nums; }
.sb-score span { font-size: .78rem; color: var(--muted); }
@keyframes pulse { 50% { opacity: .35; } }

/* ---------- Ô số liệu ---------- */
.stat { padding: 12px 16px; background: var(--panel); border: 1px solid var(--line);
  border-radius: 10px; min-height: 88px; }
.stat-label { font-size: .8rem; color: var(--muted); }
.stat-value { font-size: 1.55rem; font-weight: 800; margin-top: 2px; font-variant-numeric: tabular-nums; }
.stat-value small { font-size: .8rem; font-weight: 500; color: var(--muted); margin-left: 6px; }
.stat-hint { font-size: .76rem; color: var(--muted); margin-top: 2px; min-height: 1em; }
.stat.warn .stat-value { color: var(--amber); }

/* ---------- Panel camera ---------- */
.panelhead { display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
  margin: 20px 0 8px; }
.ph-title { font-weight: 600; font-size: .98rem; }
.ph-desc { font-size: .8rem; color: var(--muted); text-align: right; }
.empty-panel { aspect-ratio: 540 / 340; display: flex; flex-direction: column; align-items: center;
  justify-content: center; gap: 6px; padding: 0 28px; text-align: center; color: var(--muted);
  font-size: .86rem; line-height: 1.5; border: 1px dashed var(--line); border-radius: 10px;
  background:
    repeating-linear-gradient(0deg, transparent 0 31px, rgba(143,184,204,.07) 31px 32px),
    repeating-linear-gradient(90deg, transparent 0 31px, rgba(143,184,204,.07) 31px 32px),
    var(--panel); }
.empty-panel b { color: var(--text); font-weight: 600; font-size: .95rem; }

/* ---------- Tiêu đề trang trong tab ---------- */
.sec { margin: 6px 0 20px; }
.sec-title { font-size: 1.35rem; font-weight: 800; line-height: 1.3; }
.sec-sub { margin-top: 4px; color: var(--muted); font-size: .92rem; line-height: 1.6; max-width: 80ch; }

/* ---------- Widget gốc của Streamlit ---------- */
[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line);
  border-radius: 10px; padding: 14px 16px; }
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .84rem; }
[data-testid="stMetricValue"] { font-weight: 800; font-variant-numeric: tabular-nums; }
[data-testid="stExpander"] { background: var(--panel); border: 1px solid var(--line) !important;
  border-radius: 10px !important; }
[data-testid="stImage"] img { border-radius: 10px; border: 1px solid var(--line); }
[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
[data-testid="stTable"] table { border-collapse: collapse; width: 100%; }
[data-testid="stTable"] th { background: var(--panel-2); color: var(--muted); font-weight: 600;
  text-align: left; }
[data-testid="stTable"] th, [data-testid="stTable"] td { border: 1px solid var(--line);
  padding: 9px 12px; vertical-align: top; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height: 46px; padding: 0 14px; color: var(--muted); }
.stTabs [data-baseweb="tab"] p { font-weight: 600; }
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p { color: var(--text); }
button[kind="primary"], [data-testid="stBaseButton-primary"] { background: var(--ember);
  border: none; color: var(--ink); }
button[kind="primary"] p, [data-testid="stBaseButton-primary"] p { color: var(--ink); font-weight: 700; }
button:focus-visible, [data-baseweb="tab"]:focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }

@media (max-width: 900px) {
  .statusbar { grid-template-columns: 1fr; gap: 14px; }
  .ph-desc { display: none; }
}
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
"""

_STATE_META = {
    "NORMAL": ("Bình thường", "normal"),
    "WARNING": ("Cảnh báo sớm", "warning"),
    "ALARM": ("Báo động cháy", "alarm"),
    "STANDBY": ("Chờ khởi chạy", "idle"),
}


def _e(value) -> str:
    return _html.escape(str(value), quote=True)


# -----------------------------------------------------------------------------
# Các khối giao diện
# -----------------------------------------------------------------------------
def inject_theme() -> None:
    st.markdown("<style>" + _CSS + "</style>", unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown(
        '<div class="hero"><div>'
        '<div class="hero-title" role="heading" aria-level="1">Phát hiện sớm khói và lửa qua camera an ninh</div>'
        '<div class="hero-text">Dùng camera sẵn có ở chung cư mini, nhà xưởng và bãi gửi xe làm đầu báo cháy quang học. '
        'Xử lý ảnh cổ điển kết hợp FFT và wavelet, chạy thời gian thực trên CPU, không cần GPU.</div>'
        '</div>'
        '<div class="hero-tag"><b>Dự án NASA #8</b><br>Ngọn lửa rơi tự do (Free-Falling Flames)</div></div>',
        unsafe_allow_html=True,
    )


def sidebar_brand() -> None:
    st.markdown(
        '<div class="brand"><div class="brand-mark"><i class="flame"></i></div>'
        '<div><div class="brand-name">Báo cháy sớm CCTV</div>'
        '<div class="brand-sub">NASA #8, ngọn lửa rơi tự do</div></div></div>',
        unsafe_allow_html=True,
    )


def side_title(text: str) -> None:
    st.markdown('<div class="side-title">' + _e(text) + '</div>', unsafe_allow_html=True)


def section_head(title: str, sub: str = "") -> None:
    sub_html = '<div class="sec-sub">' + _e(sub) + '</div>' if sub else ""
    st.markdown(
        '<div class="sec"><div class="sec-title" role="heading" aria-level="2">' + _e(title) + '</div>'
        + sub_html + '</div>',
        unsafe_allow_html=True,
    )


def status_html(state: str = "STANDBY", score: float = 0.0) -> str:
    name, tone = _STATE_META.get(state, _STATE_META["STANDBY"])
    score = max(0.0, min(1.0, float(score)))
    hidden = 100.0 - score * 100.0
    return (
        f'<div class="statusbar tone-{tone}">'
        f'<div class="sb-state"><span class="sb-dot"></span>'
        f'<div><div class="sb-name">{name}</div><div class="sb-code">Trạng thái FSM: {_e(state)}</div></div></div>'
        f'<div class="sb-gauge" role="img" aria-label="Điểm đe dọa {score:.2f} trên thang 1">'
        f'<div class="sb-track"><div class="sb-heat" style="clip-path: inset(0 {hidden:.1f}% 0 0);"></div>'
        f'<span class="sb-tick" style="left:{TICK_CANDIDATE * 100:.0f}%"></span>'
        f'<span class="sb-tick" style="left:{TICK_CONFIDENT * 100:.0f}%"></span></div>'
        f'<div class="sb-scale"><span style="left:{TICK_CANDIDATE * 100:.0f}%">{TICK_CANDIDATE:.2f} có ứng viên</span>'
        f'<span style="left:{TICK_CONFIDENT * 100:.0f}%">{TICK_CONFIDENT:.2f} tin cậy cao</span></div></div>'
        f'<div class="sb-score"><b>{score:.2f}</b><span>điểm đe dọa</span></div>'
        f'</div>'
    )


def stat_html(label: str, value: str, unit: str = "", hint: str = "", tone: str = "") -> str:
    unit_html = f"<small>{_e(unit)}</small>" if unit else ""
    cls = f"stat {tone}".strip()
    return (
        f'<div class="{cls}"><div class="stat-label">{_e(label)}</div>'
        f'<div class="stat-value">{_e(value)}{unit_html}</div>'
        f'<div class="stat-hint">{_e(hint)}</div></div>'
    )


def panel_head(title: str, desc: str) -> str:
    return (
        f'<div class="panelhead"><span class="ph-title">{_e(title)}</span>'
        f'<span class="ph-desc">{_e(desc)}</span></div>'
    )


def empty_panel(title: str, hint: str) -> str:
    return f'<div class="empty-panel"><b>{_e(title)}</b><span>{_e(hint)}</span></div>'


def snapshot_caption(path) -> str:
    m = re.search(r"_f(\d+)_", os.path.basename(str(path)))
    frame = m.group(1) if m else "?"
    ts = time.strftime("%H:%M:%S %d/%m/%Y", time.localtime(os.path.getmtime(path)))
    return f"Khung hình {frame}, chụp lúc {ts}"


# -----------------------------------------------------------------------------
# Biểu đồ matplotlib cùng màu với giao diện
# -----------------------------------------------------------------------------
def _short_label(label: str, limit: int = 30) -> str:
    label = re.sub(r"^Scenario\s*(\d+):\s*", r"\1. ", str(label))
    return label if len(label) <= limit else label[: limit - 1] + "…"


def themed_barh(labels, values, title, color, xmax=None, unit=""):
    values = [float(v) for v in values]
    top = xmax if xmax else (max(values) * 1.2 if values and max(values) > 0 else 1.0)
    fig, ax = plt.subplots(figsize=(4.6, 0.6 * max(1, len(labels)) + 1.2))
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)
    bars = ax.barh([_short_label(l) for l in labels], values, color=color, height=0.55)
    ax.invert_yaxis()
    ax.set_xlim(0, top)
    for bar, v in zip(bars, values):
        ax.text(bar.get_width() + top * 0.02, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}{unit}", va="center", color=TEXT, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", loc="left")
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.xaxis.set_visible(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig
