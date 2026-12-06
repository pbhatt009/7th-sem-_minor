# Seat-Transmitted Whole-Body Vibration Analyzer

A compact Streamlit app with two editable spring–mass–damper models:

- **1D:** vertical vibration entering through the seat bottom.
- **2D:** vertical vibration through the seat bottom and fore-aft vibration through the seat back, with optional coupling between the two directions.

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

## Files

- `main.py` — Streamlit inputs, state, calculations orchestration, metrics, and Plotly charts.
- `calculation_1d.py` — 1D matrix assembly, time response, frequency response, and undamped modes.
- `calculation_2d.py` — coupled two-axis matrix assembly and matching analyses.
- `requirements.txt` — minimal dependencies.

Input tables are kept in Streamlit `session_state`, so edited segment properties remain available while switching between views during the session. Use the data editor to change segment names, masses, spring stiffnesses, damping coefficients, and (in 2D) axis coupling. Add or remove rows to change the number of lumped segments.

## Model equations

For relative body coordinates `x` measured from the moving seat base, the 1D model is

```text
M x_ddot + C x_dot + K x = -M Γ a_base(t)
```

`M`, `C`, and `K` are assembled from the segment masses and the serial spring/damper links. `Γ` is a vector of ones for a base input applied to every modeled coordinate. Absolute body acceleration is `x_ddot + Γ a_base`.

The 2D model uses the same equation with two coordinates per segment (`fore-aft x` and `vertical z`) and two base inputs. Its optional `k_coupling` and `c_coupling` links act between those two coordinates within a segment. The matrices are linear and time invariant. Initial displacement and velocity are zero.

## Inputs and plots

Input signals can be sine, multi-tone, chirp, or random. The app shows input and body acceleration over time, acceleration transmissibility versus frequency, simulated acceleration PSD, undamped natural frequencies, segment RMS/peak acceleration and transmissibility, and a parameter sweep for mass, vertical stiffness, or vertical damping. In 2D the sweep varies the vertical parameter while both base signals remain active.

All units are SI: kg, N/m, N·s/m, seconds, hertz, and m/s². Damping values may be zero; masses and main-axis stiffnesses must be positive. The `k/c` row for each segment connects that segment to the row below; the pelvis connects to the seat.

## Interpretation and limits

This is a teaching and comparative engineering model, not a clinically validated biomechanical model. The starting chain covers pelvis through head; it does not represent arms and legs unless you add equivalent segment rows. It has no anatomical joints, rotation, posture-dependent geometry, nonlinear tissues, contact loss, or detailed lumbar vertebrae/intervertebral discs. The two-axis coupling is a simple linear approximation. Use measured seat/back acceleration when available and compare outputs with independent data before using them for engineering decisions.

The relevant attached article (Guo & Zhang, *World Neurosurgery*, 2022, DOI: 10.1016/j.wneu.2022.04.037) validates a detailed finite-element model and discusses whole-body resonance and acceleration PSD. It reports a whole-body vertical resonance near 5.3 Hz for its specific FE model. The value is a contextual reference, not a universal target. A lumped model cannot produce the article's tissue stress, disc pressure, or strain fields. The other attached article concerns stress recognition from facial action units and is unrelated to WBV.

## Default values

The editable starting masses approximate the pelvis, abdomen, thorax, neck, and head values tabulated in the WBV reference. Stiffness and damping values are example starting assumptions, not values validated by that article. Replace them with your own assumptions or identified/measured values and document their source.
