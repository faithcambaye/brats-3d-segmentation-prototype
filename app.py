import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter, label, binary_closing
from skimage.measure import marching_cubes

st.set_page_config(
    page_title="3D Brain Tumor Segmentation Prototype",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp h1, .stApp button, .stApp input {
    font-family: 'IBM Plex Sans', system-ui, sans-serif; }
.stApp { background: #07090d; color: #d7dee7; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: #0c1016; border-right: 1px solid #1d2633; }
.stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp label p { color: #d7dee7; }
.block-container { padding-top: 2rem; max-width: 1600px; }
.stApp button { background: #0e131a; border-color: #1d2633; color: #d7dee7; }
.stApp button[kind="primary"], .stApp [data-testid="stBaseButton-primary"] {
    background: #2fb4ff; border-color: #2fb4ff; width: 100%; padding: .7rem; }
.stApp button[kind="primary"] p, .stApp [data-testid="stBaseButton-primary"] p {
    color: #07090d; font-weight: 600; }
[data-testid="stExpander"] { border-color: #1d2633; }
.title { font-size: 1.6rem; font-weight: 600; }
.muted { color: #8b98a8; font-size: .9rem; }
.intro { max-width: 640px; margin: 1rem auto; line-height: 1.6; }
.card { background: #0e131a; border: 1px solid #1d2633; border-left: 3px solid;
        border-radius: 6px; padding: .7rem .9rem; margin-bottom: .6rem; }
.card span { color: #8b98a8; font-size: .85rem; }
.card b { display: block; font-weight: 500; font-size: 1.4rem; }
.view { border-bottom: 1px solid #1d2633; padding-bottom: .25rem; }
.view span { color: #8b98a8; font-size: .85rem; margin-left: .5rem; }
[data-testid="stImage"] img { border: 1px solid #1d2633; border-radius: 4px; background: #000; }
</style>
""", unsafe_allow_html=True)

MODALITIES = ["T1", "T1ce", "T2", "FLAIR"]
MODALITY_LABELS = {
    "T1": "T1 (basic structure)",
    "T1ce": "T1ce (contrast-enhanced)",
    "T2": "T2 (fluid-sensitive)",
    "FLAIR": "FLAIR (fluid-attenuated)",
}
# Provisional BraTS interpretation inferred from the nested ground-truth masks:
# Channel 1 contains Channel 0, and Channel 0 contains Channel 2.
# This is consistent with WT ⊇ TC ⊇ ET, but should be checked against
# the original training-label encoding before being treated as definitive.
CHANNELS = [
    ("Tumor Core (TC) · Channel 0", "#ffad32",
     "Tumor core: the central tumor region, excluding surrounding edema."),
    ("Whole Tumor (WT) · Channel 1", "#35baff",
     "Whole tumor: tumor core plus surrounding edema/infiltrated region."),
    ("Enhancing Tumor (ET) · Channel 2", "#ff4d78",
     "Enhancing tumor: the contrast-enhancing tumor component."),
]
VIEWS = [("Axial", "Top-down view"), ("Coronal", "Front-to-back view"),
         ("Sagittal", "Side view")]
DEFAULTS = {
    "show_intro": True, "mode": "Prediction", "modality": "FLAIR",
    "opacity": 0.5, "crosshair": True, "show_brain_surface": True,
    "mesh_smoothing": 0.8, "mesh_step": 2, "brain_opacity": 0.10,
    "tumor_opacity": 0.88,
}
for index, (_, color, _) in enumerate(CHANNELS):
    DEFAULTS[f"show_channel_{index}"] = True
    DEFAULTS[f"color_channel_{index}"] = color
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def set_intro(show):
    st.session_state.show_intro = show


def card(where, title, value, color, tip=""):
    where.markdown(
        f'<div class="card" style="border-left-color:{color}" title="{tip}">'
        f'<span>{title}</span><b>{value}</b></div>',
        unsafe_allow_html=True,
    )


# Intro screen: no model/data loading until the user enters the viewer.
if st.session_state.show_intro:
    _, middle, _ = st.columns([1, 3, 1])
    with middle:
        st.markdown(
            '<div class="intro"><div class="title">Explore brain tumor segmentation</div>'
            '<p class="muted">Developed by Faith Ambaye</p>'
            '<p class="muted">Model and data copy from Darien Schettler on Kaggle</p>'
            '<p>Explore anonymized brain MRI scans, inspect the AI segmentation in 2D, '
            'and compare the model output with the physician-provided masks in 3D.</p>'
            '<p class="muted">Tumor labels use a provisional BraTS channel mapping inferred '
            'from the nested reference masks. Confirm against the original training-label '
            'encoding before clinical or scientific interpretation.</p></div>',
            unsafe_allow_html=True,
        )
        for name, color, meaning in CHANNELS:
            card(st, name, meaning, color)
        st.button("Explore the scans", type="primary", on_click=set_intro, args=(False,))
        st.caption("Research and educational prototype. Not for clinical diagnosis.")
    st.stop()


@st.cache_resource
def load_session():
    return ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])


@st.cache_resource(max_entries=4, show_spinner="The AI is reading this scan...")
def run_case(path_str: str):
    with np.load(path_str) as data:
        image = data["image"].astype(np.float32)
        ground_truth = data["label"] > 0
    session = load_session()
    start = time.perf_counter()
    output = session.run(None, {"mri": image[None, ...]})[0][0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    prediction = output >= 0
    if image.ndim != 4 or image.shape[0] != 4:
        raise ValueError(f"Expected MRI shape (4, X, Y, Z); received {image.shape}")
    if ground_truth.shape != prediction.shape or prediction.shape[0] != 3:
        raise ValueError(
            f"Ground-truth shape {ground_truth.shape} does not match prediction "
            f"shape {prediction.shape}. Expected three channels."
        )
    return image, ground_truth, prediction, elapsed_ms


@st.cache_data(max_entries=16)
def normalize(path_str: str, channel: int):
    vol = run_case(path_str)[0][channel]
    brain = vol != 0
    if not brain.any():
        return np.zeros_like(vol)
    lo, hi = np.percentile(vol[brain], [0.5, 99.5])
    out = np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1)
    out[~brain] = 0
    return out


def take(vol, plane, x, y, z):
    if plane == "Axial":
        section = vol[..., z]
    elif plane == "Coronal":
        section = vol[..., y, :]
    else:
        section = vol[..., x, :, :]
    return section.swapaxes(-1, -2)[..., ::-1, :]


def hex_rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def render(gray, masks, plane, pos, shape):
    base = take(gray, plane, *pos)
    rgb = np.repeat(base[..., None], 3, axis=-1)
    layer = np.zeros_like(rgb)
    covered = np.zeros(base.shape, bool)
    slices = take(masks, plane, *pos)
    # Later channels paint over earlier channels where masks overlap.
    for index, (name, _, _) in enumerate(CHANNELS):
        if st.session_state[f"show_channel_{index}"]:
            layer[slices[index]] = hex_rgb(st.session_state[f"color_channel_{index}"])
            covered |= slices[index]
    alpha = st.session_state.opacity
    rgb[covered] = (1 - alpha) * rgb[covered] + alpha * layer[covered]

    scale = 4
    img = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    if st.session_state.crosshair:
        x, y, z = pos
        _, ny, nz = shape
        col, row = {
            "Axial": (x, ny - 1 - y),
            "Coronal": (x, nz - 1 - z),
            "Sagittal": (y, nz - 1 - z),
        }[plane]
        cx, cy = col * scale + scale // 2, row * scale + scale // 2
        tint = np.array([0.55, 0.95, 0.65], np.float32)
        for line, center in ((img[cy, :], cx), (img[:, cx], cy)):
            keep = np.abs(np.arange(len(line)) - center) > 4 * scale
            line[keep] = 0.55 * line[keep] + 0.45 * tint

    size = max(shape) * scale
    pad_h, pad_w = size - img.shape[0], size - img.shape[1]
    img = np.pad(
        img,
        ((pad_h // 2, pad_h - pad_h // 2),
         (pad_w // 2, pad_w - pad_w // 2), (0, 0)),
    )
    return np.clip(img, 0, 1)


def jump_to(mask):
    if not np.any(mask):
        return
    for axis, key in enumerate(("x", "y", "z")):
        other_axes = tuple(a for a in range(3) if a != axis)
        st.session_state[key] = int(mask.sum(axis=other_axes).argmax())


def calculate_metrics(gt, pred):
    gt = np.asarray(gt, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    tp = int(np.logical_and(gt, pred).sum())
    fp = int(np.logical_and(~gt, pred).sum())
    fn = int(np.logical_and(gt, ~pred).sum())
    denom = 2 * tp + fp + fn
    dice = (2 * tp / denom) if denom else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return dice, precision, recall, tp, fp, fn


def create_surface(mask, spacing=(1.0, 1.0, 1.0), smoothing=0.8, step=2):
    """Create a mesh in voxel coordinates; physical spacing is not in NPZ by default."""
    mask = np.asarray(mask, dtype=np.float32)
    if int(mask.sum()) < 4:
        return None
    smooth_mask = gaussian_filter(mask, sigma=float(smoothing)) if smoothing > 0 else mask
    if smooth_mask.max() < 0.5:
        return None
    try:
        vertices, faces, _, _ = marching_cubes(
            smooth_mask, level=0.5, step_size=int(step)
        )
        vertices = vertices * np.asarray(spacing, dtype=float)
        return vertices, faces
    except (ValueError, RuntimeError):
        return None


def create_brain_mask(flair):
    # This is a rough visualization shell from nonzero FLAIR voxels, not a
    # validated anatomical brain extraction.
    brain = np.asarray(flair) != 0
    components, count = label(brain)
    if count == 0:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    brain = components == int(np.argmax(sizes))
    return binary_closing(brain, iterations=2)


def build_3d_comparison(image, ground_truth, prediction):
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("PHYSICIAN GROUND TRUTH", "AI MODEL PREDICTION"),
        horizontal_spacing=0.035,
    )
    # No spacing metadata is currently read from the NPZ, so explicitly use voxels.
    spacing = (1.0, 1.0, 1.0)
    if st.session_state.show_brain_surface:
        brain_mask = create_brain_mask(image[3])
        if brain_mask is not None:
            brain_mesh = create_surface(brain_mask, spacing, smoothing=1.5, step=3)
            if brain_mesh is not None:
                vertices, faces = brain_mesh
                for col in (1, 2):
                    fig.add_trace(go.Mesh3d(
                        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                        color="#b9c2ce", opacity=st.session_state.brain_opacity,
                        name="Estimated brain surface", showlegend=False,
                        hoverinfo="skip",
                    ), row=1, col=col)

    for index, (channel_name, default_color, meaning) in enumerate(CHANNELS):
        if not st.session_state[f"show_channel_{index}"]:
            continue
        color = st.session_state[f"color_channel_{index}"]
        for masks, prefix, col in (
            (ground_truth, "Ground truth", 1),
            (prediction, "AI prediction", 2),
        ):
            mesh = create_surface(
                masks[index], spacing,
                smoothing=st.session_state.mesh_smoothing,
                step=st.session_state.mesh_step,
            )
            if mesh is None:
                continue
            vertices, faces = mesh
            fig.add_trace(go.Mesh3d(
                x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                color=color, opacity=st.session_state.tumor_opacity,
                name=f"{prefix} — {channel_name}",
                legendgroup=channel_name, showlegend=True,
                hovertemplate=f"{prefix} — {channel_name}<extra></extra>",
            ), row=1, col=col)

    camera = dict(eye=dict(x=1.65, y=1.65, z=1.25), up=dict(x=0, y=0, z=1))
    axis = dict(
        title="Position (voxels)", showbackground=False, showgrid=True,
        zeroline=False, showspikes=False,
    )
    fig.update_layout(
        title=dict(text="3D Segmentation: Ground Truth vs AI", x=0.5, xanchor="center"),
        height=760, autosize=True,
        paper_bgcolor="#10131a", plot_bgcolor="#10131a",
        font=dict(color="white", size=11),
        legend=dict(title="Click legend items to hide/show", bgcolor="rgba(20,24,32,0.8)",
                    orientation="h", y=-0.08, x=0.5, xanchor="center"),
        scene=dict(camera=camera, xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data"),
        scene2=dict(camera=camera, xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data"),
        margin=dict(l=0, r=0, t=85, b=85),
    )
    return fig


# --------------------------- Main application ---------------------------
st.markdown(
    '<div class="title">Brain Tumor Segmentation Prototype</div>'
    '<p class="muted">Research and educational prototype — not for clinical diagnosis.</p>',
    unsafe_allow_html=True,
)
with st.sidebar:
    st.button("About / Intro", on_click=set_intro, args=(True,))

sample_files = sorted(Path("samples").glob("*.npz"))
if not sample_files:
    st.error("No .npz files found. Add at least one to the samples/ folder.")
    st.stop()

with st.sidebar:
    chosen = st.selectbox("Sample patient", sample_files, key="patient",
                          format_func=lambda p: p.stem)
    st.radio("Scan type", MODALITIES, key="modality", format_func=MODALITY_LABELS.get,
             help="Each MRI modality highlights different tissue characteristics.")

try:
    image, ground_truth, prediction, elapsed_ms = run_case(str(chosen))
except Exception as exc:
    st.error(f"Could not load this sample or run the model: {exc}")
    st.stop()

shape = image.shape[1:]
new_case = st.session_state.get("case") != str(chosen)
if new_case or "x" not in st.session_state:
    st.session_state.case = str(chosen)
    for key, length in zip(("x", "y", "z"), shape):
        st.session_state[key] = length // 2

# Shared controls apply to both 2D and 3D views.
with st.sidebar:
    st.markdown("**Tumor output channels**")
    for index, (name, _, meaning) in enumerate(CHANNELS):
        st.toggle(name, key=f"show_channel_{index}", help=meaning)
    selected_masks = ground_truth if st.session_state.mode == "Ground truth" else prediction
    combined_target = np.any(selected_masks, axis=0)
    st.button("Jump to largest tumor slice", on_click=jump_to, args=(combined_target,),
              disabled=not combined_target.any())
    st.markdown("**Move through the brain (2D)**")
    st.slider("Side view position", 0, shape[0] - 1, key="x")
    st.slider("Front-to-back position", 0, shape[1] - 1, key="y")
    st.slider("Top-down position", 0, shape[2] - 1, key="z")
    with st.expander("Display settings", expanded=False):
        st.slider("2D overlay opacity", 0.0, 1.0, step=0.05, key="opacity")
        st.toggle("2D crosshairs", key="crosshair")
        for index, (name, _, _) in enumerate(CHANNELS):
            st.color_picker(f"{name} color", key=f"color_channel_{index}")
        st.button("Re-run inference", on_click=run_case.clear)

# Color key and metrics use channel names, not unverified WT/TC/ET labels.
legend_cols = st.columns(3)
for col, (index, (name, _, meaning)) in zip(legend_cols, enumerate(CHANNELS)):
    color = st.session_state[f"color_channel_{index}"]
    col.markdown(f'<span style="color:{color}">●</span> **{name}**', unsafe_allow_html=True)
    col.caption(meaning)

# Tabs retain the original multiplanar 2D viewer and add the 3D comparison.
tab_2d, tab_3d = st.tabs(["2D MRI Viewer", "3D Comparison"])

with tab_2d:
    st.radio("Outline to show", ["Prediction", "Ground truth", "Side by side"],
             key="mode", horizontal=True)
    st.caption("Prediction is the AI model output. Ground truth is the provided reference mask.")
    position = (st.session_state.x, st.session_state.y, st.session_state.z)
    gray = normalize(str(chosen), MODALITIES.index(st.session_state.modality))
    rows = {
        "Prediction": [("AI prediction", prediction)],
        "Ground truth": [("Ground truth reference", ground_truth)],
        "Side by side": [("Ground truth reference", ground_truth),
                         ("AI prediction", prediction)],
    }[st.session_state.mode]
    for title, masks in rows:
        st.markdown(f"**{title}**")
        cols = st.columns(3)
        for col, (plane, caption) in zip(cols, VIEWS):
            col.markdown(f'<div class="view">{plane}<span>{caption}</span></div>',
                         unsafe_allow_html=True)
            col.image(render(gray, masks, plane, position, shape), output_format="PNG",
                      use_container_width=True)

    st.markdown("**AI agreement with reference masks**")
    st.caption("Metrics are calculated independently for each raw output channel over the full 3D volume.")
    metric_cols = st.columns(3)
    for index, (name, _, meaning) in enumerate(CHANNELS):
        dice, precision, recall, tp, fp, fn = calculate_metrics(
            ground_truth[index], prediction[index]
        )
        color = st.session_state[f"color_channel_{index}"]
        card(metric_cols[index], f"{name} Dice", f"{dice:.3f}", color,
             "Dice overlap between this prediction channel and its reference channel.")
        metric_cols[index].caption(f"Precision {precision:.3f} · Recall {recall:.3f}")
    st.caption(f"AI processing time on CPU: {elapsed_ms:,.0f} ms")

with tab_3d:
    st.markdown("### 3D surface comparison")
    st.caption(
        "Left: reference segmentation. Right: AI prediction. Orange = Tumor Core (TC); "
        "blue = Whole Tumor (WT); pink = Enhancing Tumor (ET). This channel mapping is "
        "inferred from nested reference-mask structure and remains provisional pending "
        "confirmation from the original training-label encoding. Axes are voxel coordinates, not millimeters."
    )
    control_cols = st.columns(4)
    control_cols[0].slider("Surface smoothing", 0.0, 2.0, step=0.1, key="mesh_smoothing")
    control_cols[1].select_slider("Mesh detail", options=[1, 2, 3, 4], key="mesh_step")
    control_cols[2].slider("Tumor opacity", 0.1, 1.0, step=0.05, key="tumor_opacity")
    control_cols[3].slider("Brain opacity", 0.0, 0.35, step=0.01, key="brain_opacity")
    st.checkbox("Show estimated brain surface", key="show_brain_surface")
    with st.spinner("Building 3D surfaces..."):
        fig = build_3d_comparison(image, ground_truth, prediction)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "scrollZoom": True})

    st.markdown("### Channel-level performance")
    metric_cols = st.columns(3)
    for index, (name, _, meaning) in enumerate(CHANNELS):
        dice, precision, recall, tp, fp, fn = calculate_metrics(
            ground_truth[index], prediction[index]
        )
        color = st.session_state[f"color_channel_{index}"]
        card(metric_cols[index], name, f"Dice {dice:.3f}", color)
        metric_cols[index].caption(
            f"Precision {precision:.3f} · Recall {recall:.3f} · "
            f"TP {tp:,} · FP {fp:,} · FN {fn:,}"
        )

    st.warning(
        "Label interpretation is provisional: the provided reference masks show "
        "Channel 1 ⊇ Channel 0 ⊇ Channel 2, which is consistent with WT ⊇ TC ⊇ ET. "
        "The app therefore displays Channel 1 as WT, Channel 0 as TC, and Channel 2 "
        "as ET. Confirm this against the model's original training-label encoding "
        "before presenting the mapping as definitive."
    )
