"""
================================================================
  DIFFUSION MODEL — Concentration Gradients Over Time
  Course  : Introduction to Python Programming  (PBL)
  Method  : Finite Difference Method (explicit scheme)
  Platform: Streamlit
================================================================
HOW TO RUN:
  pip install streamlit numpy matplotlib
  streamlit run diffusion_model_streamlit.py

  Place rv.png (RVCE logo) in the same folder (optional).
================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import csv
import io
from datetime import datetime

import streamlit as st

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Diffusion Model — PBL",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour palette ────────────────────────────────────────────────
BG     = '#0d1117'
PANEL  = '#161b22'
BORDER = '#30363d'
WHITE  = '#e6edf3'
MUTED  = '#8b949e'
ACCENT = '#58a6ff'
GREEN  = '#3fb950'
YELLOW = '#d29922'
ORANGE = '#f0883e'

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown(f"""
<style>
  /* ── Global dark background ── */
  .stApp, [data-testid="stAppViewContainer"] {{
      background-color: {BG};
      color: {WHITE};
  }}
  [data-testid="stSidebar"] {{
      background-color: {PANEL};
      border-right: 1px solid {BORDER};
  }}
  [data-testid="stSidebar"] * {{
      color: {WHITE} !important;
  }}

  /* ── Typography ── */
  h1, h2, h3, .stMarkdown h1, .stMarkdown h2 {{
      color: {WHITE} !important;
      font-family: 'Courier New', monospace;
  }}

  /* ── Metric cards ── */
  [data-testid="stMetric"] {{
      background: {PANEL};
      border: 1px solid {BORDER};
      border-radius: 8px;
      padding: 12px 16px;
  }}
  [data-testid="stMetricLabel"] {{ color: {MUTED} !important; font-size: 12px; }}
  [data-testid="stMetricValue"] {{ color: {ACCENT} !important; }}
  [data-testid="stMetricDelta"] {{ font-size: 11px; }}

  /* ── Sliders ── */
  .stSlider [data-baseweb="slider"] {{ padding-top: 4px; }}
  .stSlider label {{ color: {WHITE} !important; font-size: 13px; }}

  /* ── Buttons ── */
  .stButton > button {{
      background: #1f6feb;
      color: {WHITE};
      border: none;
      border-radius: 6px;
      font-weight: bold;
      transition: background 0.2s;
  }}
  .stButton > button:hover {{ background: #388bfd; }}

  /* ── Info / success boxes ── */
  .stAlert {{ border-radius: 6px; }}

  /* ── Download button ── */
  .stDownloadButton > button {{
      background: #1a3a1a;
      color: {GREEN};
      border: 1px solid {GREEN};
      border-radius: 6px;
      font-weight: bold;
  }}
  .stDownloadButton > button:hover {{ background: {GREEN}; color: {BG}; }}

  /* ── Dividers ── */
  hr {{ border-color: {BORDER}; }}

  /* ── Text input ── */
  .stTextInput > div > div > input {{
      background: #1c2128;
      color: {WHITE};
      border: 1px solid {ACCENT};
      border-radius: 6px;
  }}

  /* ── Equation badge ── */
  .eq-badge {{
      display: inline-block;
      background: {PANEL};
      border: 1px solid {BORDER};
      border-radius: 6px;
      padding: 4px 12px;
      font-style: italic;
      font-family: 'Courier New', monospace;
      color: {MUTED};
      font-size: 13px;
  }}

  /* ── Stability pill ── */
  .pill-stable   {{ color: {GREEN};  font-weight: bold; }}
  .pill-unstable {{ color: #f85149; font-weight: bold; }}
  .pill-warn     {{ color: {YELLOW}; font-weight: bold; }}

  /* ── Header banner ── */
  .header-banner {{
      background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
      border: 1px solid {BORDER};
      border-radius: 10px;
      padding: 18px 24px;
      margin-bottom: 20px;
      text-align: center;
  }}
  .header-title {{
      font-size: 28px;
      font-weight: 900;
      color: {WHITE};
      font-family: 'Courier New', monospace;
      letter-spacing: 3px;
  }}
  .header-sub {{
      font-size: 12px;
      color: {MUTED};
      margin-top: 4px;
  }}
  .header-team {{
      font-size: 13px;
      color: {ACCENT};
      margin-top: 6px;
  }}
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════
#  SIMULATION PARAMETERS
# ════════════════════════════════════════════════════════════════

L   = 1.0
N   = 200
dx  = L / (N - 1)
D0  = 1e-4
dt_base = 0.1

x = np.linspace(0, L, N)

# ════════════════════════════════════════════════════════════════
#  CORE PHYSICS
# ════════════════════════════════════════════════════════════════

def make_initial_condition(C_source: float) -> np.ndarray:
    sigma = 0.03
    return C_source * np.exp(-((x - 0.0) ** 2) / (2 * sigma ** 2))


def diffusion_step(C: np.ndarray, D: float, dt: float) -> np.ndarray:
    r = min(D * dt / dx ** 2, 0.5)
    C_new = C.copy()
    C_new[1:-1] = C[1:-1] + r * (C[2:] - 2 * C[1:-1] + C[:-2])
    C_new[0]  = C_new[1]   # Neumann BC: zero-flux left
    C_new[-1] = C_new[-2]  # Neumann BC: zero-flux right
    return C_new


def analytical_solution(t_seconds: float, D: float, C_source: float) -> np.ndarray:
    if t_seconds <= 0:
        return np.zeros(N)
    sigma_sq = 2 * D * t_seconds
    return (C_source * dx / np.sqrt(2 * np.pi * sigma_sq)
            * np.exp(-x ** 2 / (2 * sigma_sq)))


def compute_stats(C: np.ndarray):
    peak  = float(np.max(C))
    total = float(np.sum(C) * dx)
    if total < 1e-12:
        return peak, 0.0, 0.0
    com    = float(np.sum(x * C) * dx / total)
    spread = float(np.sqrt(np.sum((x - com) ** 2 * C) * dx / total))
    return peak, com, spread


def safe_dt(D: float) -> float:
    return min(dt_base, 0.45 * dx ** 2 / D)


# ════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALISATION
# ════════════════════════════════════════════════════════════════

def init_state():
    if "intro_done" not in st.session_state:
        st.session_state.intro_done = False
    if "team_names" not in st.session_state:
        st.session_state.team_names = ["", "", ""]
    if "C" not in st.session_state:
        st.session_state.C = make_initial_condition(1.0)
    if "step" not in st.session_state:
        st.session_state.step = 0
    if "time_hist" not in st.session_state:
        st.session_state.time_hist = [0.0]
    if "peak_hist" not in st.session_state:
        st.session_state.peak_hist = [float(np.max(st.session_state.C))]
    if "spread_hist" not in st.session_state:
        st.session_state.spread_hist = [compute_stats(st.session_state.C)[2]]

init_state()


# ════════════════════════════════════════════════════════════════
#  INTRO PAGE
# ════════════════════════════════════════════════════════════════

def show_intro():
    st.markdown(f"""
    <div class="header-banner">
        <div class="header-title">⚗️ DIFFUSION MODEL</div>
        <div class="header-sub">Introduction to Python Programming · Project Based Learning</div>
    </div>
    """, unsafe_allow_html=True)

    col_logo, col_info = st.columns([1, 3])
    with col_logo:
        logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rv.png")
        if os.path.exists(logo_path):
            st.image(logo_path, width=140)
        else:
            st.markdown(f"""
            <div style="width:120px;height:120px;border:2px solid {BORDER};border-radius:60px;
                        display:flex;align-items:center;justify-content:center;
                        color:{MUTED};font-size:11px;text-align:center;">
              rv.png<br>not found
            </div>""", unsafe_allow_html=True)

    with col_info:
        st.markdown(f"""
        <div style="padding-top:8px;">
          <p style="color:{WHITE};font-size:18px;font-weight:bold;margin:0;">
            R V College of Engineering, Bengaluru
          </p>
          <hr style="border-color:{BORDER};margin:8px 0;">
          <p style="color:{MUTED};font-size:13px;margin:0;">
            This interactive simulation models <strong style="color:{WHITE};">Fick's Second Law</strong>
            of diffusion using the <strong style="color:{WHITE};">Finite Difference Method (FDM)</strong>.
            Explore how a concentration pulse spreads over time and compare the numerical
            solution with the analytical Gaussian solution.
          </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(f"<p style='color:{ACCENT};font-weight:bold;'>👥 Project Team Members</p>",
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        n1 = st.text_input("Member 1", value=st.session_state.team_names[0],
                           placeholder="Enter name…", key="tm1")
    with c2:
        n2 = st.text_input("Member 2", value=st.session_state.team_names[1],
                           placeholder="Enter name…", key="tm2")
    with c3:
        n3 = st.text_input("Member 3", value=st.session_state.team_names[2],
                           placeholder="Enter name…", key="tm3")

    st.markdown("<br>", unsafe_allow_html=True)
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        if st.button("▶   Launch Simulation", use_container_width=True):
            st.session_state.team_names = [n1, n2, n3]
            st.session_state.intro_done = True
            st.rerun()

    st.markdown(f"""
    <div style="margin-top:30px;padding:14px 18px;background:{PANEL};
                border:1px solid {BORDER};border-radius:8px;">
      <p style="color:{WHITE};font-size:13px;font-weight:bold;margin:0 0 6px 0;">
        🔬 What you'll explore
      </p>
      <ul style="color:{MUTED};font-size:12px;margin:0;padding-left:18px;">
        <li>Real-time numerical diffusion using an explicit FDM scheme</li>
        <li>Comparison with the analytical Gaussian solution</li>
        <li>Stability criterion: r = D·Δt/Δx² ≤ 0.5</li>
        <li>Live stats: peak concentration, centre of mass, spread σ</li>
        <li>Export concentration data to CSV</li>
      </ul>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  MATPLOTLIB FIGURE BUILDER
# ════════════════════════════════════════════════════════════════

def build_figure(C, time_hist, peak_hist, spread_hist, D, C_source):
    t = st.session_state.step * safe_dt(D)
    anal = analytical_solution(t, D, C_source)

    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    fig = plt.figure(figsize=(12, 7), facecolor=BG)

    gs = gridspec.GridSpec(2, 2, figure=fig,
                           left=0.06, right=0.98,
                           top=0.93, bottom=0.10,
                           hspace=0.52, wspace=0.30)

    ax_main  = fig.add_subplot(gs[0, :])
    ax_hist  = fig.add_subplot(gs[1, 0])
    ax_stats = fig.add_subplot(gs[1, 1])

    for ax in [ax_main, ax_hist, ax_stats]:
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(WHITE)
        ax.grid(True, color=BORDER, linewidth=0.5, linestyle='--', alpha=0.6)

    # ── Main profile ──
    ax_main.fill_between(x, 0, C, color=ACCENT, alpha=0.12, zorder=1)
    ax_main.plot(x, C,    color=ACCENT, lw=2.2, label='Numerical (FDM)',          zorder=3)
    ax_main.plot(x, anal, color=ORANGE, lw=1.5, linestyle='--', alpha=0.85,
                 label='Analytical (Gaussian)', zorder=2)
    ax_main.set_xlim(0, L)
    ax_main.set_ylim(-0.02, max(C_source * 1.15, float(np.max(C)) * 1.2))
    ax_main.set_xlabel("Position  x  (m)", fontsize=9)
    ax_main.set_ylabel("Concentration  C  (mol/m³)", fontsize=9)
    ax_main.set_title("Concentration Profile", fontsize=11, pad=8, color=WHITE)
    ax_main.legend(loc='upper right', fontsize=8,
                   facecolor=PANEL, edgecolor=BORDER, labelcolor=WHITE)
    ax_main.text(0.02, 0.94, f"t = {t:.2f} s    Step = {st.session_state.step}",
                 transform=ax_main.transAxes, fontsize=9, color=WHITE, va='top',
                 bbox=dict(boxstyle='round,pad=0.35', facecolor=BG,
                           edgecolor=BORDER, alpha=0.85))
    ax_main.text(0.98, 0.94, "∂C/∂t = D · ∂²C/∂x²",
                 transform=ax_main.transAxes, fontsize=9, color=MUTED,
                 va='top', ha='right', style='italic')

    # ── Peak history ──
    ax_hist.plot(time_hist, peak_hist, color=GREEN, lw=1.8)
    ax_hist.set_xlabel("Time  (s)", fontsize=9)
    ax_hist.set_ylabel("Peak  C  (mol/m³)", fontsize=9)
    ax_hist.set_title("Peak Concentration vs Time", fontsize=10, pad=6, color=WHITE)

    # ── Spread history ──
    ax_stats.plot(time_hist, spread_hist, color=YELLOW, lw=1.8)
    ax_stats.set_xlabel("Time  (s)", fontsize=9)
    ax_stats.set_ylabel("Spread  σ  (m)", fontsize=9)
    ax_stats.set_title("Diffusion Spread vs Time", fontsize=10, pad=6, color=WHITE)

    return fig


# ════════════════════════════════════════════════════════════════
#  MAIN SIMULATION PAGE
# ════════════════════════════════════════════════════════════════

def show_simulation():
    # ── Team names in header ──
    names_filled = [n for n in st.session_state.team_names if n]
    team_str     = "  |  ".join(names_filled) if names_filled else ""

    st.markdown(f"""
    <div class="header-banner">
        <div class="header-title">⚗️ DIFFUSION MODEL</div>
        <div class="header-sub">
            Fick's Second Law · Finite Difference Method · Interactive Simulation
        </div>
        {"<div class='header-team'>Team : " + team_str + "</div>" if team_str else ""}
    </div>
    """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════
    #  SIDEBAR — controls
    # ════════════════════════════════════════════════════
    with st.sidebar:
        st.markdown(f"<h3 style='color:{WHITE};font-family:Courier New;'>⚙️ Controls</h3>",
                    unsafe_allow_html=True)

        D = st.slider("Diffusion coeff D (m²/s)",
                      min_value=1e-5, max_value=5e-4,
                      value=D0, step=1e-5, format="%.1e")

        C_source = st.slider("Source concentration C₀",
                             min_value=0.1, max_value=2.0,
                             value=1.0, step=0.1, format="%.2f")

        steps_per_click = st.slider("Steps per advance",
                                    min_value=1, max_value=50,
                                    value=1, step=1)

        st.markdown("---")
        st.markdown(f"<p style='color:{MUTED};font-size:12px;'>Simulation Actions</p>",
                    unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            advance_btn = st.button("⏭ Advance", use_container_width=True)
        with col_b:
            reset_btn   = st.button("↺ Reset",   use_container_width=True)

        st.markdown("---")

        # ── Stability indicator ──
        dt_live = safe_dt(D)
        r       = D * dt_live / dx ** 2
        if r <= 0.30:
            stab_class, stab_label = "pill-stable",   f"✓ Stable   r = {r:.4f}"
        elif r <= 0.50:
            stab_class, stab_label = "pill-warn",     f"⚠ OK       r = {r:.4f}"
        else:
            stab_class, stab_label = "pill-unstable", f"✗ Unstable r = {r:.4f}"

        st.markdown(f"""
        <div style="background:{PANEL};border:1px solid {BORDER};
                    border-radius:6px;padding:10px 14px;">
          <p style="color:{MUTED};font-size:11px;margin:0 0 4px 0;">Stability  (r ≤ 0.5 required)</p>
          <p class="{stab_class}" style="font-size:13px;margin:0;">{stab_label}</p>
          <p style="color:{MUTED};font-size:10px;margin:4px 0 0 0;">
            Δt = {dt_live:.4f} s | Δx = {dx:.5f} m
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        back_btn = st.button("← Back to Intro", use_container_width=True)

    # ── Handle reset / back ──
    if reset_btn:
        st.session_state.C = make_initial_condition(C_source)
        st.session_state.step = 0
        C0 = st.session_state.C
        st.session_state.time_hist   = [0.0]
        st.session_state.peak_hist   = [float(np.max(C0))]
        st.session_state.spread_hist = [compute_stats(C0)[2]]
        st.rerun()

    if back_btn:
        st.session_state.intro_done = False
        st.rerun()

    # ── Advance simulation ──
    if advance_btn:
        dt_live = safe_dt(D)
        C = st.session_state.C
        for _ in range(steps_per_click):
            C = diffusion_step(C, D, dt_live)
            st.session_state.step += 1
            t = st.session_state.step * dt_live
            st.session_state.time_hist.append(t)
            pk, _, sp = compute_stats(C)
            st.session_state.peak_hist.append(pk)
            st.session_state.spread_hist.append(sp)
        st.session_state.C = C
        st.rerun()

    # ── Current state ──
    C      = st.session_state.C
    dt_now = safe_dt(D)
    t_now  = st.session_state.step * dt_now
    peak, com, spread = compute_stats(C)
    r = D * dt_now / dx ** 2

    # ── Stats row ──
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("⏱ Time (s)",       f"{t_now:.2f}")
    m2.metric("📈 Peak C",         f"{peak:.4f}")
    m3.metric("📍 Centre of mass", f"{com:.4f} m")
    m4.metric("📏 Spread σ",       f"{spread:.4f} m")
    m5.metric("🔢 Steps",          str(st.session_state.step))

    # ── Main figure ──
    fig = build_figure(
        C,
        st.session_state.time_hist,
        st.session_state.peak_hist,
        st.session_state.spread_hist,
        D, C_source,
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # ── Export CSV ──
    st.markdown("---")
    col_dl, col_info = st.columns([1, 3])
    with col_dl:
        anal = analytical_solution(t_now, D, C_source)
        buf  = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Position x (m)", "Concentration C (mol/m3)", "Analytical C (mol/m3)"])
        for xi, ci, ai in zip(x, C, anal):
            writer.writerow([f"{xi:.6f}", f"{ci:.8f}", f"{ai:.8f}"])
        csv_bytes = buf.getvalue().encode()
        fname = f"diffusion_t{t_now:.1f}s_{datetime.now().strftime('%H%M%S')}.csv"
        st.download_button(
            label="⬇ Export CSV",
            data=csv_bytes,
            file_name=fname,
            mime="text/csv",
            use_container_width=True,
        )
    with col_info:
        st.markdown(f"""
        <p style='color:{MUTED};font-size:12px;margin-top:8px;'>
          Downloads the concentration profile at the current time step
          along with the analytical Gaussian solution for comparison.
        </p>
        """, unsafe_allow_html=True)

    # ── Equation reminder ──
    st.markdown(f"""
    <div style="text-align:center;margin-top:10px;">
      <span class="eq-badge">∂C/∂t = D · ∂²C/∂x²   (Fick's Second Law)</span>
      &nbsp;&nbsp;
      <span class="eq-badge">r = D·Δt/Δx² ≤ 0.5   (Stability criterion)</span>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  ROUTER
# ════════════════════════════════════════════════════════════════

if not st.session_state.intro_done:
    show_intro()
else:
    show_simulation()
