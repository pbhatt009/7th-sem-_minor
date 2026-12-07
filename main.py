"""Streamlit interface for the 1D and 2D seat-transmitted WBV models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import calculation_1d as calc1d
import calculation_2d as calc2d


@st.cache_data(show_spinner=False, max_entries=64)
def cached_simulate_1d(masses, stiffnesses, dampings, time, seat_acceleration):
    return calc1d.simulate(masses, stiffnesses, dampings, time, seat_acceleration)


@st.cache_data(show_spinner=False, max_entries=64)
def cached_simulate_2d(masses, kx, cx, kz, cz, time, backrest_acceleration,
                       seat_acceleration, kxz=None, cxz=None):
    return calc2d.simulate(masses, kx, cx, kz, cz, time, backrest_acceleration,
                           seat_acceleration, kxz, cxz)


st.set_page_config(page_title="Seat WBV Analyzer", page_icon="〰️", layout="wide")
st.markdown("""
<style>
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDataEditor"] input {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    background-color: #000000 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] * {
    color: #FFFFFF !important;
    background-color: #000000 !important;
}
[data-testid="stWidgetLabel"] {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    padding: 0.1rem 0.3rem !important;
    border-radius: 0.25rem !important;
}
[data-testid="stWidgetLabel"] * {
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar.form("graph_label_colors"):
    st.subheader("Graph label colors")
    legend_text_color = st.color_picker("Label font", "#FFFFFF", key="legend_text_color_picker")
    legend_background_color = st.color_picker("Label box", "#000000", key="legend_background_color_picker")
    apply_legend_colors = st.form_submit_button("Apply graph label colors")
if apply_legend_colors:
    st.session_state["legend_text_color"] = legend_text_color
    st.session_state["legend_background_color"] = legend_background_color

SEGMENTS = ["Pelvis", "Abdomen", "Thorax", "Neck", "Head"]
IMAGE_DIR = Path(__file__).resolve().parent
GRAPH_COLORS = ["#005A9C", "#C43C00", "#007A5E", "#7B3F98", "#8A6D00", "#0C7489"]
INPUT_COLOR = "#4A5568"
DEFAULTS = pd.DataFrame({
    "Segment": SEGMENTS,
    "Mass (kg)": [7.4, 3.8, 23.8, 1.2, 4.7],
    "k_vertical (N/m)": [80000, 60000, 45000, 30000, 25000],
    "c_vertical (N·s/m)": [1200, 1000, 1200, 500, 400],
    "k_fore_aft (N/m)": [70000, 50000, 40000, 25000, 20000],
    "c_fore_aft (N·s/m)": [1100, 900, 1100, 450, 350],
    "k_coupling (N/m)": [0, 0, 0, 0, 0],
    "c_coupling (N·s/m)": [0, 0, 0, 0, 0],
})


def signal(frequency, amp, duration, dt, kind, seed):
    t = np.arange(0, duration + dt / 2, dt)
    if kind == "Sine":
        u = amp * np.sin(2 * np.pi * frequency * t)
    elif kind == "Multi-tone":
        u = amp * (np.sin(2*np.pi*frequency*t) + 0.5*np.sin(2*np.pi*min(2*frequency, 20)*t)) / 1.5
    elif kind == "Chirp":
        f1, f2 = max(0.2, frequency / 4), min(20.0, frequency * 2)
        phase = 2*np.pi*(f1*t + (f2-f1)*t*t/(2*duration))
        u = amp * np.sin(phase)
    else:
        rng = np.random.default_rng(seed)
        white = rng.normal(0, 1, len(t))
        # Mild low-pass shaping for a smooth, broadband base input.
        u = amp * np.convolve(white, np.ones(8)/8, mode="same")
        u = u / max(np.max(np.abs(u)), 1e-12)
    return t, u


def trace(x, y, name, color=None):
    return go.Scatter(x=x, y=y, name=name, line={"color": color} if color else {})


def style_figure(fig):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font={"color": "#111827"},
        legend={
            "bgcolor": st.session_state.get("legend_background_color", "#000000"),
            "font": {"color": st.session_state.get("legend_text_color", "#FFFFFF")},
        },
    )
    fig.update_xaxes(color="#111827", gridcolor="#D9E1E8")
    fig.update_yaxes(color="#111827", gridcolor="#D9E1E8")
    return fig


def time_figure(t, input_acc, outputs, title, y_title):
    fig = go.Figure()
    fig.add_trace(trace(t, input_acc, "Base input", INPUT_COLOR))
    for i, output in enumerate(outputs):
        name, values = output[:2]
        color = output[2] if len(output) > 2 else GRAPH_COLORS[i % len(GRAPH_COLORS)]
        fig.add_trace(trace(t, values, name, color))
    fig.update_layout(title=title, xaxis_title="Time (s)", yaxis_title=y_title,
                      hovermode="x unified", legend_title="Signal", height=390)
    return style_figure(fig)


def response_figure(t, values, names, title, ylabel, colors=None):
    fig = go.Figure()
    for i, name in enumerate(names):
        color = colors[i] if colors else GRAPH_COLORS[i % len(GRAPH_COLORS)]
        fig.add_trace(trace(t, values[i], name, color))
    fig.update_layout(title=title, xaxis_title="Time (s)", yaxis_title=ylabel,
                      hovermode="x unified", height=390)
    return style_figure(fig)


def frf_figure(freq, responses, labels, title, colors=None):
    fig = go.Figure()
    for i, (values, label) in enumerate(zip(responses, labels)):
        color = colors[i] if colors else GRAPH_COLORS[i % len(GRAPH_COLORS)]
        fig.add_trace(trace(freq, values, label, color))
    fig.update_layout(title=title, xaxis_title="Frequency (Hz)",
                      yaxis_title="Acceleration transmissibility (magnitude)",
                      hovermode="x unified", height=390)
    return style_figure(fig)


def psd_figure(t, signals, names, title, colors=None):
    fig = go.Figure()
    dt = float(np.mean(np.diff(t)))
    for i, (values, name) in enumerate(zip(signals, names)):
        centered = np.asarray(values) - np.mean(values)
        spectrum = np.fft.rfft(centered * np.hanning(len(centered)))
        freq = np.fft.rfftfreq(len(centered), dt)
        psd = (np.abs(spectrum) ** 2) * (2 * dt / max(np.sum(np.hanning(len(centered)) ** 2), 1e-12))
        color = colors[i] if colors else GRAPH_COLORS[i % len(GRAPH_COLORS)]
        fig.add_trace(trace(freq[1:], psd[1:], name, color))
    fig.update_layout(title=title, xaxis_title="Frequency (Hz)", yaxis_title="Acceleration PSD (m²/s⁴/Hz)",
                      xaxis_range=[0, 20], yaxis_type="log", hovermode="x unified", height=350)
    return style_figure(fig)


def peak_displacement(time, values):
    peak_index = int(np.argmax(np.abs(values)))
    return abs(float(values[peak_index])), float(values[peak_index]), float(time[peak_index])


def displacement_figure(t, outputs, title):
    fig = go.Figure()
    for name, values, color in outputs:
        peak_index = int(np.argmax(np.abs(values)))
        peak_value = float(values[peak_index])
        peak_time = float(t[peak_index])
        fig.add_trace(trace(t, values, name, color))
        fig.add_trace(go.Scatter(
            x=[peak_time], y=[peak_value], mode="markers",
            marker={"color": color, "size": 10}, name=f"{name} peak",
            showlegend=False,
            hovertemplate=f"{name} peak: {peak_value:.3f} mm at {peak_time:.3f} s<extra></extra>",
        ))
        fig.add_annotation(
            x=peak_time, y=peak_value,
            text=f"max |d| = {abs(peak_value):.2f} mm<br>at {peak_time:.2f} s",
            showarrow=True, arrowcolor=color, font={"color": "#111827"},
        )
    fig.update_layout(
        title=title, xaxis_title="Time (s)", yaxis_title="Relative displacement (mm)",
        hovermode="x unified", height=390,
    )
    return style_figure(fig)


def metrics_block(response, labels, input_acc):
    aa = response["absolute_acceleration"]
    rows = []
    for i, label in enumerate(labels):
        rms = float(np.sqrt(np.mean(aa[i]**2)))
        peak = float(np.max(np.abs(aa[i])))
        rows.append({"Segment": label, "RMS |a| (m/s²)": rms,
                     "Peak |a| (m/s²)": peak,
                     "RMS transmissibility": rms / max(float(np.sqrt(np.mean(input_acc**2))), 1e-12)})
    st.dataframe(pd.DataFrame(rows).style.format({
        "RMS |a| (m/s²)": "{:.4g}", "Peak |a| (m/s²)": "{:.4g}", "RMS transmissibility": "{:.4g}"
    }), width='stretch', hide_index=True)


def parse_sweep(text, fallback):
    try:
        values = [float(v.strip()) for v in text.split(",") if v.strip()]
        return values if len(values) >= 2 else fallback
    except ValueError:
        return fallback


def sweep_value_label(parameter, value):
    unit = " kg" if parameter == "Mass" else "×"
    return f"{parameter} = {value:g}{unit}"


def sweep_ui(mode, t, u, frame, labels, selected_index):
    st.subheader("Parametric comparison")
    with st.form(f"{mode}_sweep_inputs"):
        cols = st.columns([1, 1.4, 1])
        parameter = cols[0].selectbox("Parameter to vary", ["Mass", "Vertical stiffness", "Vertical damping"], key=f"{mode}_sweep_parameter")
        defaults = {"Mass": "80, 100, 120", "Vertical stiffness": "0.7, 1.0, 1.3", "Vertical damping": "0.7, 1.0, 1.3"}
        values_text = cols[1].text_input("Values (mass in kg; k/c as multipliers)", defaults[parameter], key=f"{mode}_sweep_values")
        segment = cols[2].selectbox("Segment", labels, index=selected_index, key=f"{mode}_sweep_segment")
        run_sweep = st.form_submit_button("Run parameter comparison")
    result_key = f"{mode}_sweep_result"
    if run_sweep:
        idx = labels.index(segment)
        values = parse_sweep(values_text, [80, 100, 120] if parameter == "Mass" else [0.7, 1, 1.3])
        ylines, legends, summary = [], [], []
        with st.spinner("Running parameter comparison..."):
            for value in values:
                masses = frame["Mass (kg)"].to_numpy(float).copy()
                kz = frame["k_vertical (N/m)"].to_numpy(float).copy()
                cz = frame["c_vertical (N·s/m)"].to_numpy(float).copy()
                if parameter == "Mass": masses[idx] = value
                elif parameter == "Vertical stiffness": kz[idx] *= value
                else: cz[idx] *= value
                result = cached_simulate_1d(masses, kz, cz, t, u)
                ylines.append(result["absolute_acceleration"][idx])
                legends.append(sweep_value_label(parameter, value))
                summary.append({"Value": value, "RMS |a| (m/s²)": float(np.sqrt(np.mean(ylines[-1]**2))),
                                "Peak |a| (m/s²)": float(np.max(np.abs(ylines[-1])))})
        st.session_state[result_key] = {
            "response": np.asarray(ylines), "legends": legends, "summary": summary,
            "segment": segment, "parameter": parameter,
        }
    sweep_result = st.session_state.get(result_key)
    if sweep_result is None:
        st.caption("Choose sweep settings and run the parameter comparison to view results.")
        return
    sweep_colors = [GRAPH_COLORS[i % len(GRAPH_COLORS)] for i in range(len(sweep_result["legends"]))]
    st.plotly_chart(response_figure(
        t, sweep_result["response"], sweep_result["legends"],
        f"{sweep_result['segment']}: {sweep_result['parameter']} comparison",
        "Absolute acceleration (m/s²)", sweep_colors), width='stretch')
    st.subheader("Individual comparison graphs")
    for i, row in enumerate(sweep_result["summary"]):
        label = sweep_value_label(sweep_result["parameter"], row["Value"])
        with st.expander(label):
            st.plotly_chart(response_figure(
                t, sweep_result["response"][i:i + 1], [label],
                f"{sweep_result['segment']}: {label}", "Absolute acceleration (m/s²)",
                [sweep_colors[i]]), width='stretch')
    st.dataframe(pd.DataFrame(sweep_result["summary"]).style.format("{:.4g}"), width='stretch', hide_index=True)
    st.caption("For the 2D view, the same sweep is applied to the vertical chain; both seat inputs remain active.")


def run_1d():
    st.header("1D vertical model")
    st.write("Seat-bottom vertical vibration → pelvis → abdomen → thorax → neck → head.")
    with st.form("1d_inputs"):
        left, right, diagram = st.columns([1.1, 1, 1.2])
        with left:
            st.subheader("Body and connection inputs")
            key = "wbv_1d_segments"
            if key not in st.session_state: st.session_state[key] = DEFAULTS[["Segment", "Mass (kg)", "k_vertical (N/m)", "c_vertical (N·s/m)"]].copy()
            edited = st.data_editor(st.session_state[key], num_rows="dynamic", width='stretch',
                                    key="wbv_1d_editor", column_config={"Segment": st.column_config.TextColumn("Segment")})
        with right:
            st.subheader("Seat input")
            c1, c2 = st.columns(2)
            kind = c1.selectbox("Signal", ["Sine", "Multi-tone", "Chirp", "Random"] , key="1d_signal")
            amp = c2.number_input("Peak acceleration (m/s²)", 0.01, 30.0, 1.0, 0.1, key="1d_amp")
            frequency = c1.number_input("Frequency / start (Hz)", 0.2, 20.0, 5.0, 0.1, key="1d_freq")
            duration = c2.number_input("Duration (s)", 1.0, 60.0, 10.0, 1.0, key="1d_duration")
            dt = c1.number_input("Time step (s)", 0.001, 0.05, 0.01, 0.001, format="%.3f", key="1d_dt")
            seed = c2.number_input("Random seed", 0, 99999, 7, key="1d_seed")
        with diagram:
            st.subheader("1D model diagram")
            st.image(str(IMAGE_DIR / "WBV_1D_Spring_Mass_Damper.png"), width="stretch")
        inputs_submitted = st.form_submit_button("Apply 1D inputs")
    st.session_state["wbv_1d_segments"] = edited.copy()
    if inputs_submitted:
        st.session_state.pop("1d_sweep_result", None)
    if edited.empty or edited.isnull().any().any(): st.warning("Enter complete segment rows before calculating."); return
    t, u = signal(frequency, amp, duration, dt, kind, seed)
    labels = edited["Segment"].astype(str).tolist()
    masses = edited["Mass (kg)"].to_numpy(float)
    ks = edited["k_vertical (N/m)"].to_numpy(float)
    cs = edited["c_vertical (N·s/m)"].to_numpy(float)
    try: result = cached_simulate_1d(masses, ks, cs, t, u)
    except (ValueError, np.linalg.LinAlgError) as e: st.error(str(e)); return
    freq = np.linspace(0.1, 20, 350)
    frf = calc1d.frequency_response(masses, ks, cs, freq)
    modes = calc1d.natural_frequencies(masses, ks, cs)
    st.subheader("Response and comparisons")
    st.plotly_chart(time_figure(t, u, [(f"{name} absolute acceleration", result["absolute_acceleration"][i],
                                      GRAPH_COLORS[i % len(GRAPH_COLORS)]) for i, name in enumerate(labels)],
                                "Seat input and body acceleration", "Acceleration (m/s²)"), width='stretch')
    st.subheader("Individual body-part acceleration graphs")
    for i, name in enumerate(labels):
        with st.expander(f"{name} acceleration"):
            st.plotly_chart(time_figure(
                t, u, [(f"{name} absolute acceleration", result["absolute_acceleration"][i],
                        GRAPH_COLORS[i % len(GRAPH_COLORS)])],
                f"{name}: absolute acceleration", "Acceleration (m/s²)"), width='stretch')
    st.subheader("Relative displacement by body part")
    displacement_rows = []
    for i, name in enumerate(labels):
        peak_mm, signed_peak_mm, peak_time = peak_displacement(t, result["displacement"][i] * 1000)
        displacement_rows.append({
            "Body part": name,
            "Max |displacement| (mm)": peak_mm,
            "Value at peak (mm)": signed_peak_mm,
            "Time at peak (s)": peak_time,
        })
    st.dataframe(pd.DataFrame(displacement_rows).style.format({
        "Max |displacement| (mm)": "{:.3f}",
        "Value at peak (mm)": "{:.3f}",
        "Time at peak (s)": "{:.3f}",
    }), width='stretch', hide_index=True)
    for i, name in enumerate(labels):
        peak_mm = displacement_rows[i]["Max |displacement| (mm)"]
        with st.expander(f"{name} displacement — max |d|: {peak_mm:.2f} mm"):
            st.plotly_chart(displacement_figure(
                t, [(name, result["displacement"][i] * 1000, GRAPH_COLORS[i % len(GRAPH_COLORS)])],
                f"{name}: relative displacement vs time"), width='stretch')
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(frf_figure(freq, [frf[i] for i in range(len(labels))], labels,
                                   "Frequency response: acceleration transmissibility",
                                   [GRAPH_COLORS[i % len(GRAPH_COLORS)] for i in range(len(labels))]), width='stretch')
    with col2:
        selector, chart = st.columns([1, 2.5])
        selected_part = selector.selectbox(
            "1D PSD body part", labels, index=len(labels) - 1, key="1d_psd_segment")
        selected_index = labels.index(selected_part)
        chart.plotly_chart(psd_figure(
            t, [u, result["absolute_acceleration"][selected_index]],
            ["Seat input", selected_part],
            f"Acceleration power spectral density: {selected_part}",
            [INPUT_COLOR, GRAPH_COLORS[selected_index % len(GRAPH_COLORS)]]), width='stretch')
    st.caption("Undamped natural-frequency estimates (Hz): " + ", ".join(f"{v:.2f}" for v in modes))
    st.subheader("Segment response metrics")
    metrics_block(result, labels, u)
    sweep_ui("1d", t, u, edited, labels, len(labels)-1)


def run_2d():
    st.header("2D coupled model: vertical + fore-aft")
    st.write("Seat-bottom input drives the vertical axis; seat-back input drives the fore-aft axis. Each segment has one DOF per axis.")
    cols = ["Segment", "Mass (kg)", "k_vertical (N/m)", "c_vertical (N·s/m)", "k_fore_aft (N/m)", "c_fore_aft (N·s/m)", "k_coupling (N/m)", "c_coupling (N·s/m)"]
    with st.form("2d_inputs"):
        left, right, diagram = st.columns([1.2, 1, 1.6])
        with left:
            key = "wbv_2d_segments"
            if key not in st.session_state: st.session_state[key] = DEFAULTS[cols].copy()
            edited = st.data_editor(st.session_state[key], num_rows="dynamic", width='stretch', key="wbv_2d_editor")
            st.caption("Each k/c row connects that segment to the segment below; the pelvis row connects to the seat base. Coupling values act between x and z on the same segment.")
        with right:
            st.subheader("Seat-bottom and seat-back inputs")
            kind = st.selectbox("Signal for both directions", ["Sine", "Multi-tone", "Chirp", "Random"], key="2d_signal")
            c1, c2 = st.columns(2)
            seat_amp = c1.number_input("Seat-bottom peak (m/s²)", 0.01, 30.0, 1.0, 0.1, key="2d_seat_amp")
            back_amp = c2.number_input("Seat-back peak (m/s²)", 0.0, 30.0, 0.5, 0.1, key="2d_back_amp")
            frequency = c1.number_input("Frequency / start (Hz)", 0.2, 20.0, 5.0, 0.1, key="2d_freq")
            duration = c2.number_input("Duration (s)", 1.0, 60.0, 10.0, 1.0, key="2d_duration")
            dt = c1.number_input("Time step (s)", 0.001, 0.05, 0.01, 0.001, format="%.3f", key="2d_dt")
            phase = c2.number_input("Backrest phase offset (deg)", -180.0, 180.0, 0.0, 5.0, key="2d_phase")
            seed = c1.number_input("Random seed", 0, 99999, 7, key="2d_seed")
        with diagram:
            st.subheader("2D model diagram")
            st.image(str(IMAGE_DIR / "WBV_2D_Spring_Mass_Damper.png"), width="stretch")
        inputs_submitted = st.form_submit_button("Apply 2D inputs")
    st.session_state["wbv_2d_segments"] = edited.copy()
    if inputs_submitted:
        st.session_state.pop("2d_sweep_result", None)
    if edited.empty or edited.isnull().any().any(): st.warning("Enter complete segment rows before calculating."); return
    t, seat_u = signal(frequency, seat_amp, duration, dt, kind, seed)
    _, back_base = signal(frequency, back_amp, duration, dt, kind, seed + 1)
    if kind == "Sine": back_u = back_amp * np.sin(2*np.pi*frequency*t + np.deg2rad(phase))
    else: back_u = np.roll(back_base, int(phase / 360 * len(t)))
    labels = edited["Segment"].astype(str).tolist()
    m = edited["Mass (kg)"].to_numpy(float)
    kz, cz = edited["k_vertical (N/m)"].to_numpy(float), edited["c_vertical (N·s/m)"].to_numpy(float)
    kx, cx = edited["k_fore_aft (N/m)"].to_numpy(float), edited["c_fore_aft (N·s/m)"].to_numpy(float)
    kxz, cxz = edited["k_coupling (N/m)"].to_numpy(float), edited["c_coupling (N·s/m)"].to_numpy(float)
    try: result = cached_simulate_2d(m, kx, cx, kz, cz, t, back_u, seat_u, kxz, cxz)
    except (ValueError, np.linalg.LinAlgError) as e: st.error(str(e)); return
    n = len(labels); freq = np.linspace(0.1, 20, 350)
    frf = calc2d.frequency_response(m, kx, cx, kz, cz, freq, kxz, cxz)
    modes = calc2d.natural_frequencies(m, kx, cx, kz, cz, kxz, cxz)
    st.subheader("Response and comparisons")
    horiz = result["absolute_acceleration"][0::2]
    vertical = result["absolute_acceleration"][1::2]
    st.plotly_chart(time_figure(
        t, seat_u, [("Seat-back input", back_u, "#7B3F98"),
                    (f"{labels[-1]} vertical", vertical[-1], GRAPH_COLORS[0]),
                    (f"{labels[-1]} fore-aft", horiz[-1], GRAPH_COLORS[1])],
        f"Inputs and {labels[-1]} response", "Acceleration (m/s²)"), width='stretch')
    st.subheader("Individual body-part acceleration graphs")
    for i, name in enumerate(labels):
        with st.expander(f"{name} acceleration"):
            st.plotly_chart(time_figure(
                t, seat_u, [("Seat-back input", back_u, "#F472B6"),
                            (f"{name} vertical", vertical[i], GRAPH_COLORS[0]),
                            (f"{name} fore-aft", horiz[i], GRAPH_COLORS[1])],
                f"{name}: absolute acceleration by axis", "Acceleration (m/s²)"), width='stretch')
    st.subheader("Relative displacement by body part")
    displacement_mm = result["displacement"] * 1000
    fore_aft_displacement = displacement_mm[0::2]
    vertical_displacement = displacement_mm[1::2]
    displacement_rows = []
    for i, name in enumerate(labels):
        max_x, value_x, time_x = peak_displacement(t, fore_aft_displacement[i])
        max_z, value_z, time_z = peak_displacement(t, vertical_displacement[i])
        displacement_rows.append({
            "Body part": name,
            "Max |fore-aft x| (mm)": max_x,
            "x at peak (mm)": value_x,
            "x peak time (s)": time_x,
            "Max |vertical z| (mm)": max_z,
            "z at peak (mm)": value_z,
            "z peak time (s)": time_z,
        })
    st.dataframe(pd.DataFrame(displacement_rows).style.format({
        "Max |fore-aft x| (mm)": "{:.3f}",
        "x at peak (mm)": "{:.3f}",
        "x peak time (s)": "{:.3f}",
        "Max |vertical z| (mm)": "{:.3f}",
        "z at peak (mm)": "{:.3f}",
        "z peak time (s)": "{:.3f}",
    }), width='stretch', hide_index=True)
    for i, name in enumerate(labels):
        peak_x = displacement_rows[i]["Max |fore-aft x| (mm)"]
        peak_z = displacement_rows[i]["Max |vertical z| (mm)"]
        with st.expander(f"{name} displacement — max |x|: {peak_x:.2f} mm, max |z|: {peak_z:.2f} mm"):
            st.plotly_chart(displacement_figure(
                t, [(f"{name} fore-aft x", fore_aft_displacement[i], GRAPH_COLORS[0]),
                    (f"{name} vertical z", vertical_displacement[i], GRAPH_COLORS[1])],
                f"{name}: relative x/z displacement vs time"), width='stretch')
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(frf_figure(freq, [frf[:,2*(n-1)+1,1], frf[:,2*(n-1),0]],
                                    [f"{labels[-1]} vertical ← seat", f"{labels[-1]} fore-aft ← backrest"],
                                    f"Frequency response at {labels[-1]}",
                                    [GRAPH_COLORS[0], GRAPH_COLORS[1]]), width='stretch')
    with c2:
        selector, chart = st.columns([1, 2.5])
        selected_part = selector.selectbox(
            "2D PSD body part", labels, index=n - 1, key="2d_psd_segment")
        selected_index = labels.index(selected_part)
        chart.plotly_chart(psd_figure(
            t, [seat_u, back_u, vertical[selected_index], horiz[selected_index]],
            ["Seat input", "Backrest input", f"{selected_part} vertical", f"{selected_part} fore-aft"],
            f"Acceleration power spectral density: {selected_part}",
            [INPUT_COLOR, "#7B3F98",
             GRAPH_COLORS[0], GRAPH_COLORS[1]]), width='stretch')
    st.caption("Undamped natural-frequency estimates (Hz): " + ", ".join(f"{v:.2f}" for v in modes))
    st.subheader("Segment response metrics")
    rows = []
    for i, name in enumerate(labels):
        for axis, arr, base in (("Vertical", vertical, seat_u), ("Fore-aft", horiz, back_u)):
            rms = float(np.sqrt(np.mean(arr[i]**2)))
            rows.append({"Segment": name, "Axis": axis, "RMS |a| (m/s²)": rms,
                         "Peak |a| (m/s²)": float(np.max(np.abs(arr[i]))),
                         "RMS transmissibility": rms / max(float(np.sqrt(np.mean(base**2))), 1e-12)})
    st.dataframe(pd.DataFrame(rows).style.format({"RMS |a| (m/s²)": "{:.4g}", "Peak |a| (m/s²)": "{:.4g}", "RMS transmissibility": "{:.4g}"}), width='stretch', hide_index=True)
    # Parametric plot on vertical chain with both axes present and the same live backrest signal.
    st.subheader("Parametric comparison: vertical parameter sweep")
    with st.form("2d_sweep_inputs"):
        cols = st.columns([1, 1.3, 1])
        parameter = cols[0].selectbox("Vary", ["Mass", "Vertical stiffness", "Vertical damping"], key="2d_sweep_parameter")
        default = "80, 100, 120" if parameter == "Mass" else "0.7, 1.0, 1.3"
        sweep_text = cols[1].text_input("Values (kg or multipliers)", default, key="2d_sweep_values")
        segment = cols[2].selectbox("Segment", labels, index=n-1, key="2d_sweep_segment")
        run_sweep = st.form_submit_button("Run 2D parameter comparison")
    if run_sweep:
        idx = labels.index(segment)
        values = parse_sweep(sweep_text, [80,100,120] if parameter == "Mass" else [0.7,1,1.3])
        lines, names = [], []
        with st.spinner("Running 2D parameter comparison..."):
            for value in values:
                mm, kk, cc = m.copy(), kz.copy(), cz.copy()
                if parameter == "Mass": mm[idx] = value
                elif parameter == "Vertical stiffness": kk[idx] *= value
                else: cc[idx] *= value
                altered = cached_simulate_2d(mm, kx, cx, kk, cc, t, back_u, seat_u, kxz, cxz)
                lines.append(altered["absolute_acceleration"][2*idx+1])
                names.append(sweep_value_label(parameter, value))
        st.session_state["2d_sweep_result"] = {
            "response": np.asarray(lines), "names": names, "segment": segment,
            "parameter": parameter, "values": values,
        }
    sweep_result = st.session_state.get("2d_sweep_result")
    if sweep_result is not None and "parameter" not in sweep_result:
        st.session_state.pop("2d_sweep_result", None)
        sweep_result = None
    if sweep_result is None:
        st.caption("Choose sweep settings and run the 2D parameter comparison to view results.")
    else:
        sweep_colors = [GRAPH_COLORS[i % len(GRAPH_COLORS)] for i in range(len(sweep_result["names"]))]
        st.plotly_chart(response_figure(
            t, sweep_result["response"], sweep_result["names"],
            f"{sweep_result['segment']}: {sweep_result['parameter']} comparison (vertical)",
            "Absolute acceleration (m/s²)", sweep_colors), width='stretch')
        st.subheader("Individual 2D comparison graphs")
        for i, label in enumerate(sweep_result["names"]):
            with st.expander(label):
                st.plotly_chart(response_figure(
                    t, sweep_result["response"][i:i + 1], [label],
                    f"{sweep_result['segment']}: {label} (vertical)",
                    "Absolute acceleration (m/s²)", [sweep_colors[i]]), width='stretch')


tabs = st.tabs(["1D · Seat bottom", "2D · Seat bottom + back"])
with tabs[0]: run_1d()
with tabs[1]: run_2d()

with st.expander("Model notes and limitations"):
    st.markdown("""
    - The starting chain covers pelvis through head. Add rows for equivalent limb masses if your chosen model needs them. It is a vertical/fore-aft translational lumped chain, not a finite-element anatomy model.
    - Displacements are relative to the moving seat base. Absolute body acceleration is relative acceleration plus base acceleration.
    - Each row's spring/damper connects that segment to the row below; the pelvis connects to the seat. The simplified 2D model adds an optional local coupling spring/damper between axis DOFs.
    - FRF curves show absolute body acceleration divided by base acceleration for unit harmonic input. PSD curves are calculated from the simulated time history.
    - The reference finite-element study reports low-order resonance and acceleration PSD, including approximately 5.3 Hz for its whole-body model. This value is a comparison point, not a calibration target for arbitrary user parameters.
    - The attached facial-stress paper is unrelated to WBV and is not used in this model.
    """)
