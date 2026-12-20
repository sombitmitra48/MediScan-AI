import io, json, os, time, zipfile
from datetime import datetime
import numpy as np, pandas as pd, cv2, pydicom, torch, torch.nn as nn, streamlit as st, altair as alt
from PIL import Image
from torchvision import models
from torchvision.transforms import v2

ART = os.environ.get("MEDISCAN_ARTIFACTS", "artifacts")
MLFLOW_LOGGED = os.path.exists("mlflow.db") or os.path.isdir("mlruns")
SIZE = 320
NORM = v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALLOWED = ["jpg", "jpeg", "png", "dcm"]
C0, C1 = "Normal", "Lung Opacity"
CYAN, GREEN, RED, AMBER, VIOLET = "#0891b2", "#16a34a", "#dc2626", "#d97706", "#7c3aed"
MCOL = {"resnet50": CYAN, "efficientnet_b0": VIOLET, "ensemble": GREEN}
MNAME = {"resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0", "ensemble": "Ensemble"}

st.set_page_config(page_title="MediScan", page_icon="🫁", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
html,body,[class*="css"],.stApp{font-family:'Inter',sans-serif;color:#0f2540}
.stApp{background:#edf4fb}
.block-container{padding-top:1.1rem;max-width:1400px}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#e4eef9;border-right:1px solid #cddcee}
[data-testid="stSidebar"] .block-container{padding-top:1rem}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#f7fbff;border:1px solid #d0deef!important;border-radius:14px;box-shadow:0 2px 10px rgba(30,64,120,.06)}
.mono{font-family:'JetBrains Mono',monospace}
.brand{display:flex;gap:10px;align-items:center;padding:6px 4px 14px;border-bottom:1px solid #cddcee;margin-bottom:12px}
.brand .lg{width:38px;height:38px;border-radius:10px;background:#d9f7e8;border:1px solid #8be0b7;display:flex;align-items:center;justify-content:center;font-size:1.3rem}
.brand b{font-size:1.02rem;display:block;color:#0f2540}.brand span{font-size:.68rem;color:#0b72a8}
[data-testid="stSidebar"] .stButton>button{width:100%;justify-content:flex-start;text-align:left;border:1px solid transparent;background:transparent;color:#27415f;font-weight:500;padding:.5rem .8rem;border-radius:10px}
[data-testid="stSidebar"] .stButton>button:hover{background:#f5faff;color:#0f2540;border-color:#cddcee}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{background:#c9f7de;color:#0b6b3a;border:1px solid #7be3ad}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{background:#20e68a;color:#06311d;border:none;font-weight:700}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button[kind="primary"]:hover{background:#13d27a;color:#06311d}
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid #c3d3e6;background:#dce9f7;color:#1e3a5f;font-weight:600}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#8fb0d6;color:#0f2540}
.side-card{background:#f5faff;border:1px solid #cddcee;border-radius:12px;padding:10px 12px;font-size:.74rem;color:#4a6180;margin-top:8px}
.side-card .r{display:flex;justify-content:space-between;margin:3px 0}.side-card b{color:#0f2540;font-family:'JetBrains Mono',monospace;font-size:.72rem}
.ready{color:#15803d;font-weight:600}
.warn-card{background:#fff3cd;border:1px solid #f1d27a;border-radius:12px;padding:10px 12px;font-size:.78rem;color:#7a4b06;margin-top:8px}
.ph h1{margin:0;font-size:1.5rem;font-weight:700;color:#0f2540}.ph p{margin:2px 0 0;color:#4a6180;font-size:.86rem}
.pill{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.72rem;font-weight:600;border:1px solid}
.p-amber{color:#92580a;background:#fff0c7;border-color:#f1d27a}
.p-green{color:#0f7a3f;background:#d8f7e6;border-color:#8be0b7}
.p-red{color:#b4232c;background:#fde3e3;border-color:#f4a9a9}
.p-cyan{color:#0b6f93;background:#d9f0fa;border-color:#8cd0ea}
.p-gray{color:#475b75;background:#e3ecf6;border-color:#c3d3e6}
.hero .tag{display:inline-block;margin-bottom:10px}.hero h2{font-size:2.3rem;line-height:1.12;margin:0 0 10px;font-weight:800;color:#0f2540}
.hero p{color:#3d5573;max-width:560px;margin:0}
.tile{background:#f7fbff;border:1px solid #d0deef;border-radius:14px;padding:14px 16px;height:100%;box-shadow:0 2px 10px rgba(30,64,120,.06)}
.tile .tl{display:flex;justify-content:space-between;color:#3d5573;font-size:.78rem;font-weight:600}
.tile .tv{font-size:1.75rem;font-weight:800;margin:6px 0 2px}.tile .ts{font-size:.72rem;color:#0b72a8}
.ch{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:8px}
.ct{font-weight:700;font-size:1.02rem;color:#0f2540}.cs{font-size:.78rem;color:#0b72a8;margin-top:2px}
.mini{background:#dbe8f6;border:1px solid #c3d3e6;border-radius:10px;padding:8px 12px}
.mini .l{font-size:.68rem;font-weight:700;letter-spacing:.04em}.mini .v{font-size:1.2rem;font-weight:800;color:#0f2540}
.row{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #dbe6f3;font-size:.82rem}.row:last-child{border:none}
.row span{color:#4a6180}.row b{font-family:'JetBrains Mono',monospace;font-size:.78rem;color:#0f2540}
.pred{background:#eaf3fc;border:1px solid #d0deef;border-radius:12px;padding:14px;margin:6px 0 12px}
.plabel{font-size:1.45rem;font-weight:800;line-height:1.15;margin:4px 0 10px}.plabel.pos{color:#dc2626}.plabel.neg{color:#15803d}
.bar{height:8px;border-radius:5px;background:#d5e2f1;overflow:hidden;margin:5px 0 10px}.bar>div{height:100%;border-radius:5px}
.bar2{position:relative;height:10px;border-radius:6px;background:#d5e2f1;margin:8px 0 4px}.bar2>.f{height:100%;border-radius:6px}.bar2>.t{position:absolute;top:-4px;width:2px;height:18px;background:#d97706}
.scale{height:9px;border-radius:5px;background:linear-gradient(90deg,#1e3a8a,#22d3ee,#fde047,#f87171);margin:4px 0}
.scale-l{display:flex;justify-content:space-between;font-size:.7rem;color:#4a6180}
.chip{display:inline-block;padding:4px 12px;border-radius:8px;font-size:.74rem;font-weight:600;margin-right:6px;background:#dce9f7;border:1px solid #c3d3e6;color:#3d5573}
.chip.on{background:#c9f7de;border-color:#7be3ad;color:#0b6b3a}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;text-align:center;align-items:center;font-size:.76rem;color:#4a6180}
.cm .c{border-radius:10px;padding:16px 4px;font-weight:800;font-size:1.25rem;color:#0f2540}
.empty{text-align:center;color:#4a6180;padding:34px 10px;font-size:.85rem}.empty b{display:block;color:#0f2540;font-size:1rem;margin:8px 0 4px}
table.t{width:100%;border-collapse:collapse;font-size:.82rem;color:#0f2540}table.t th{color:#4a6180;font-weight:600;text-align:left;padding:8px 10px;border-bottom:1px solid #d0deef;font-size:.74rem}
table.t td{padding:10px;border-bottom:1px solid #e3ecf6}
.stack span{display:inline-block;margin:3px 4px 0 0;padding:3px 10px;border-radius:6px;background:#e3ecf6;border:1px solid #c3d3e6;font-family:'JetBrains Mono',monospace;font-size:.72rem;color:#1e3a5f}
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed #5fb7e0;border-radius:12px;background:#eaf6fd}
.qi{display:flex;justify-content:space-between;background:#eaf3fc;border:1px solid #d0deef;border-radius:8px;padding:6px 10px;margin:4px 0;font-size:.76rem;color:#27415f}
</style>""", unsafe_allow_html=True)

# ---------------- generic helpers ----------------
def img(x, **kw):
    try: st.image(x, width="stretch", **kw)
    except TypeError: st.image(x, use_container_width=True, **kw)

def chart(c):
    try: st.altair_chart(c, width="stretch")
    except TypeError: st.altair_chart(c, use_container_width=True)

def load_json(name):
    p = os.path.join(ART, name)
    return json.load(open(p)) if os.path.exists(p) else None

def load_csv(name, **kw):
    p = os.path.join(ART, name)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None

def tile(label, value, sub="", icon="", color="#0f2540"):
    return f'<div class="tile"><div class="tl"><span>{label}</span><span>{icon}</span></div><div class="tv" style="color:{color}">{value}</div><div class="ts">{sub}</div></div>'

def tiles(items):
    for c, it in zip(st.columns(len(items)), items): c.markdown(tile(*it), unsafe_allow_html=True)

def ctitle(t, sub=None, tag=None):
    st.markdown(f'<div class="ch"><div><div class="ct">{t}</div>' + (f'<div class="cs">{sub}</div>' if sub else '') + '</div>' +
                (f'<span class="pill {tag[1]}">{tag[0]}</span>' if tag else '') + '</div>', unsafe_allow_html=True)

def pill(t, kind="p-gray"): return f'<span class="pill {kind}">{t}</span>'

def html_table(df):
    h = "".join(f"<th>{c}</th>" for c in df.columns)
    b = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in df.itertuples(index=False))
    return f'<table class="t"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'

def chips(label, options, key):
    try:
        v = st.segmented_control(label, options, default=options[0], key=key, label_visibility="collapsed")
    except Exception:
        v = st.radio(label, options, horizontal=True, key=key, label_visibility="collapsed")
    return v or options[0]

def empty_state(title_, text, icon="🕘"):
    st.markdown(f'<div class="empty"><div style="font-size:1.8rem">{icon}</div><b>{title_}</b>{text}</div>', unsafe_allow_html=True)

metrics = load_json("test_metrics_nvo.json")
DEFAULT_THR = round(metrics["threshold"], 2) if metrics else 0.47

# ---------------- model + analysis ----------------
@st.cache_resource
def load_models():
    out = {}
    for name in ("resnet50", "efficientnet_b0"):
        p = os.path.join(ART, f"{name}_nvo_best.pt")
        repo = os.environ.get("MEDISCAN_WEIGHTS_REPO")          # optional: download weights from a Hugging Face model repo (for hosts with no large-file storage)
        if not os.path.exists(p) and repo:
            try:
                from huggingface_hub import hf_hub_download
                p = hf_hub_download(repo_id=repo, filename=f"{name}_nvo_best.pt")
            except Exception:
                return None
        if not os.path.exists(p): return None
        if name == "resnet50":
            m = models.resnet50(weights=None); m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, 2))
        else:
            m = models.efficientnet_b0(weights=None); m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 2))
        m.load_state_dict(torch.load(p, map_location=DEVICE)); out[name] = m.to(DEVICE).eval()
    return out

def read_image(name, data):
    """uint8 grayscale + metadata; same handling as training (MONOCHROME1 inverted, non-uint8 min-max scaled)."""
    n = name.lower(); view = None
    if n.endswith((".dcm", ".dicom")):
        d = pydicom.dcmread(io.BytesIO(data)); a = d.pixel_array; fmt = "DICOM"; view = getattr(d, "ViewPosition", None) or None
        if getattr(d, "PhotometricInterpretation", "") == "MONOCHROME1": a = a.max() - a
        if a.dtype != np.uint8: a = ((a - a.min()) / max(a.max() - a.min(), 1) * 255).astype(np.uint8)
    elif n.endswith((".png", ".jpg", ".jpeg")):
        a = np.array(Image.open(io.BytesIO(data)).convert("L")); fmt = "PNG" if n.endswith(".png") else "JPEG"
    else:
        raise ValueError("Unsupported file type (use JPEG, PNG or DICOM)")
    if a.ndim != 2 or min(a.shape) < 64:
        raise ValueError(f"Unexpected image shape {a.shape}")
    return a, dict(dims=f"{a.shape[1]}×{a.shape[0]}", fmt=fmt, view=view, kb=len(data) / 1024)

def to_tensor(gray):
    g = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(g).float().div(255).unsqueeze(0).repeat(3, 1, 1)
    return NORM(x).unsqueeze(0).to(DEVICE), g

def predict(ms, x):
    with torch.no_grad():
        ps = {k: torch.softmax(m(x).float(), 1)[0, 1].item() for k, m in ms.items()}
    ps["ensemble"] = (ps["resnet50"] + ps["efficientnet_b0"]) / 2
    return ps

def gradcam(model, layer, x, cls=1):
    store = {}
    def fwd(mod, inp, out):
        store["a"] = out; out.register_hook(lambda g: store.__setitem__("g", g))
    h = layer.register_forward_hook(fwd)
    try:
        with torch.enable_grad():
            xi = x.clone().requires_grad_(True); model.zero_grad(); out = model(xi); out[0, cls].backward()
    finally:
        h.remove()
    w = store["g"].mean((2, 3), keepdim=True)
    cam = torch.relu((w * store["a"]).sum(1)).detach()[0].cpu().numpy()
    cam = cv2.resize(cam, (SIZE, SIZE)); return (cam - cam.min()) / (cam.max() + 1e-8)

def colorize(cam): return cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
def blend(gray, heat, a): return ((1 - a) * np.stack([gray] * 3, -1) + a * heat).astype(np.uint8)

@st.cache_data(show_spinner=False, max_entries=300)
def analyze(name, data, with_cam, _ms):
    try:
        gray, meta = read_image(name, data); x, g = to_tensor(gray)
        t = time.perf_counter(); ps = predict(_ms, x); lat = time.perf_counter() - t
        cam = heat = ov = lat_cam = None
        if with_cam:
            t = time.perf_counter()
            cam = gradcam(_ms["efficientnet_b0"], _ms["efficientnet_b0"].features[-1], x); lat_cam = time.perf_counter() - t
            heat = colorize(cam); ov = blend(g, heat, 0.5)
        return dict(ok=True, name=name, g=g, heat=heat, ov=ov, ps=ps, lat=lat, lat_cam=lat_cam, meta=meta)
    except Exception as e:
        return dict(ok=False, name=name, err=str(e))

def label_of(r): return int(r["ps"]["ensemble"] >= THRESHOLD)
def cls_name(l): return C1 if l else C0

# ---------------- session memory (state + local file) ----------------
STORE = ".mediscan_session.json"
PERSIST = os.environ.get("MEDISCAN_PERSIST", "0" if os.environ.get("SPACE_ID") else "1") == "1"   # off by default on a Hugging Face Space (shared server)

def save_session():
    if not PERSIST: return
    try:
        json.dump(dict(pool=st.session_state.pool, runs=st.session_state.runs,
                       runsig=[[k, list(n), c, t] for (k, n, c, t) in st.session_state.runsig]), open(STORE, "w"))
    except Exception:
        pass

if "pool" not in st.session_state:
    st.session_state.pool, st.session_state.runs, st.session_state.runsig, st.session_state.uk = {}, [], set(), 0
    st.session_state.page = "overview"
    if PERSIST and os.path.exists(STORE):
        try:
            D = json.load(open(STORE)); st.session_state.pool = D["pool"]
            st.session_state.runs = [{("lung_opacity" if k in ("flagged_opacity", "target1") else k): v for k, v in r_.items()} for r_ in D["runs"]]   # migrate old column name
            st.session_state.runsig = {(k, tuple(n), c, t) for k, n, c, t in D["runsig"]}
        except Exception:
            pass

def remember(results, source):
    for r in results:
        if r["ok"]:
            key = f"{r['name']}|{r['g'].tobytes()[:64].hex()}"
            if key not in st.session_state.pool:
                st.session_state.pool[key] = dict(file=r["name"], p=r["ps"]["ensemble"], p_resnet50=r["ps"]["resnet50"],
                                                  p_efficientnet_b0=r["ps"]["efficientnet_b0"], lat_ms=r["lat"] * 1000,
                                                  lat_cam_ms=(r["lat_cam"] or 0) * 1000, source=source)
                save_session()

def log_run(kind, results, cam_on):
    ok = [r for r in results if r["ok"]]
    sig = (kind, tuple(r["name"] for r in results), cam_on, THRESHOLD)
    if sig in st.session_state.runsig or not results: return
    st.session_state.runsig.add(sig)
    ps = np.array([r["ps"]["ensemble"] for r in ok]) if ok else np.array([])
    st.session_state.runs.append({
        "run": len(st.session_state.runs) + 1, "time": datetime.now().strftime("%H:%M:%S"), "mode": kind, "images": len(results),
        "errors": len(results) - len(ok), "threshold": THRESHOLD, "grad_cam": cam_on,
        "lung_opacity": int((ps >= THRESHOLD).sum()) if len(ps) else 0, "mean_p": round(float(ps.mean()), 3) if len(ps) else None,
        "mean_pred_ms": round(float(np.mean([r["lat"] for r in ok]) * 1000), 0) if ok else None,
        "mean_gradcam_ms": round(float(np.mean([r["lat_cam"] for r in ok if r["lat_cam"]]) * 1000), 0) if cam_on and ok else None})
    save_session()

def go(p): st.session_state.page = p

# ---------------- sidebar ----------------
ms = load_models()
NAV = [("overview", "▦  Overview"), ("single", "🖼  Single Image Analysis"), ("batch", "🗂  Batch Analysis"),
       ("eval", "📊  Model Evaluation"), ("exp", "🧪  Experiments & Training"), ("about", "ℹ️  About & Limitations")]
with st.sidebar:
    st.markdown('<div class="brand"><div class="lg">🫁</div><div><b>MediScan</b><span>Intelligent Chest X-ray Analysis</span></div></div>', unsafe_allow_html=True)
    for k, lab in NAV:
        st.button(lab, key=f"nav_{k}", type="primary" if st.session_state.page == k else "secondary", on_click=go, args=(k,))
    st.write("")
    with st.expander("Settings"):
        THRESHOLD = st.slider("Decision threshold", 0.05, 0.95, DEFAULT_THR, 0.01, key="thr",
                              help="Default was chosen on validation data. Changing it is exploratory: it trades recall against specificity.")
        a, b = st.columns(2)
        if a.button("Clear uploads"): st.session_state.uk += 1; st.rerun()
        if b.button("Reset session"):
            st.session_state.pool, st.session_state.runs, st.session_state.runsig = {}, [], set(); st.session_state.uk += 1; save_session(); st.rerun()
    st.markdown(f'<div class="side-card"><div class="r"><span>Active Model</span><span class="ready">● {"Ready" if ms else "Missing"}</span></div>'
                f'<div class="r"><b>ResNet50 / EffNet-B0</b></div><div class="r"><span>Execution Device</span><b>{str(DEVICE).upper()}</b></div>'
                f'<div class="r"><span>Classification</span><b>Binary (0 / 1)</b></div><div class="r"><span>Threshold</span><b>{THRESHOLD:.2f}</b></div></div>'
                '<div class="warn-card">⚠ Research prototype only. Not a medical device or clinical diagnosis. Do not upload identifiable patient data.</div>', unsafe_allow_html=True)
uk = st.session_state.uk; page = st.session_state.page

def header(title_, sub, key):
    l, m, r = st.columns([5, 1.5, 1.4])
    l.markdown(f'<div class="ph"><h1>{title_}</h1><p>{sub}</p></div>', unsafe_allow_html=True)
    m.markdown('<div style="text-align:right;padding-top:8px">' + pill("● Research Prototype", "p-amber") + '</div>', unsafe_allow_html=True)
    r.button("🖼 Analyse an X-ray", key=f"hdr_{key}", type="primary", on_click=go, args=("single",))
    st.write("")

def need_models():
    if ms is None:
        st.error(f"Model checkpoints not found in '{ART}/'. Expected resnet50_nvo_best.pt and efficientnet_b0_nvo_best.pt.")
        return True
    return False

def side_by_side(g, ov):
    a = np.stack([g] * 3, -1).copy(); b = ov.copy()
    cv2.putText(a, "Original", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2); cv2.putText(b, "Grad-CAM", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return np.hstack([a, b])

def png_bytes(arr):
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "PNG"); return buf.getvalue()

hist = {n: load_csv(f"{n}_nvo_history.csv") for n in ("resnet50", "efficientnet_b0")}
cmpdf = load_csv("model_comparison_nvo.csv", index_col=0)
preds = load_csv("test_predictions_nvo.csv")

# ================= OVERVIEW =================
if page == "overview":
    header("Overview Dashboard", "Model readiness, session activity and quick access to radiographic analysis.", "ov")
    with st.container(border=True):
        st.markdown('<div class="hero"><span class="tag pill p-green">Welcome to MediScan</span><h2>Intelligent Chest<br>X-ray Analysis</h2>'
                    '<p>AI-powered classification with visual explainability. Upload one radiograph or a batch to evaluate Normal vs Lung opacity predictions with Grad-CAM activation maps.</p></div>', unsafe_allow_html=True)
        b1, b2, _ = st.columns([1.1, 1, 4])
        b1.button("🖼 Analyse an X-ray", key="ov_a", type="primary", on_click=go, args=("single",)); b2.button("🗂 Batch Analysis", key="ov_b", on_click=go, args=("batch",))
    st.write("")
    pool = pd.DataFrame(list(st.session_state.pool.values()))
    n_all = len(pool); n1 = int((pool.p >= THRESHOLD).sum()) if n_all else 0; n0 = n_all - n1
    ntrain = sum(h is not None for h in hist.values())
    tiles([("Total Images Analysed", n_all, "This session" if n_all else "Awaiting first X-ray upload", "🗓", CYAN),
           ("Normal Predictions", n0, "Session total", "✔", GREEN), ("Lung Opacity Predictions", n1, "Session total", "🫁", RED),
           ("Training Experiments", ntrain if ntrain else "—", "ResNet50 and EfficientNet-B0 runs recorded" if ntrain else "No history files found", "🧪", VIOLET)])
    st.write("")
    c1, c2 = st.columns([1.9, 1])
    with c1:
        with st.container(border=True):
            ctitle("Model Performance Overview", f"Held-out test metrics · RSNA Stage 2 · ensemble · n = {metrics['n']['test']:,}" if metrics else "Metrics unavailable (test_metrics_nvo.json not found)")
            if metrics:
                t = metrics["test"]; f1 = t.get("f1", 2 * t["precision"] * t["recall"] / (t["precision"] + t["recall"]))
                for c, (l, v, col) in zip(st.columns(5), [("ACCURACY", t["accuracy"], CYAN), ("PRECISION", t["precision"], AMBER), ("RECALL", t["recall"], CYAN), ("F1-SCORE", f1, GREEN), ("ROC-AUC", t["roc_auc"], VIOLET)]):
                    c.markdown(f'<div class="mini"><div class="l" style="color:{col}">{l}</div><div class="v">{v:.3f}</div></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="cs" style="margin-top:10px">Scope: Normal vs Lung opacity only. Precision and recall are for the Lung opacity class. '
                            f'{metrics["notnormal_flagged_as_opacity"]:.0%} of held-out "Not Normal" patients were still flagged as opacity.</div>', unsafe_allow_html=True)
    with c2:
        with st.container(border=True):
            ctitle("Prediction Distribution", "Session split across binary classes", (f"{n_all} scans", "p-gray"))
            dd = pd.DataFrame({"cls": [C0, C1], "n": [n0, n1]}) if n_all else pd.DataFrame({"cls": ["No data"], "n": [1]})
            arc = alt.Chart(dd).mark_arc(innerRadius=52, outerRadius=78).encode(theta="n:Q", color=alt.Color("cls:N", legend=alt.Legend(title=None, orient="bottom"),
                  scale=alt.Scale(domain=[C0, C1, "No data"], range=[GREEN, RED, "#d3deec"])), tooltip=["cls", "n"])
            txt = alt.Chart(pd.DataFrame({"t": [f"{(n1 / n_all):.0%}" if n_all else "0%"]})).mark_text(size=22, fontWeight="bold", color="#0f2540").encode(text="t:N")
            chart((arc + txt).properties(height=210))
    d1, d2 = st.columns([1.9, 1])
    with d1:
        with st.container(border=True):
            ctitle("Recent Analysis History", "Latest single-image and batch runs in this session")
            runs = st.session_state.runs
            if runs:
                R = pd.DataFrame(runs[-6:][::-1]).reindex(columns=["time", "mode", "images", "lung_opacity", "threshold", "mean_pred_ms"]).fillna("—").rename(columns={"time": "Time", "mode": "Mode", "images": "Images", "lung_opacity": "Lung Opacity", "threshold": "Threshold", "mean_pred_ms": "Mean prediction (ms)"})
                st.markdown(html_table(R), unsafe_allow_html=True)
            else:
                empty_state("No analyses recorded yet", "Upload a chest radiograph in Single Image Analysis or start a Batch Analysis to see runs here.")
                st.button("Start First Analysis →", key="ov_s", on_click=go, args=("single",))
    with d2:
        with st.container(border=True):
            ctitle("Model Architecture", None, ("Grad-CAM Ready", "p-green"))
            st.markdown('<div class="row"><span>Backbones</span><b>ResNet50 + EfficientNet-B0</b></div><div class="row"><span>Explainability layer</span><b>Last conv block (EfficientNet-B0)</b></div>'
                        f'<div class="row"><span>Input size</span><b>{SIZE}×{SIZE}</b></div><div class="row"><span>Training cohort</span><b>RSNA Stage 2</b></div>', unsafe_allow_html=True)
        with st.container(border=True):
            ctitle("System Status", None, ("Operational" if ms else "Models missing", "p-green" if ms else "p-red"))
            st.markdown(f'<div class="row"><span>Compute</span><b>{str(DEVICE).upper()} inference</b></div><div class="row"><span>Supported input</span><b>DICOM, PNG, JPG</b></div>', unsafe_allow_html=True)

# ================= SINGLE =================
elif page == "single":
    header("Single Image Analysis", "Upload a frontal chest X-ray for binary lung opacity classification and Grad-CAM visual explainability.", "si")
    r = None
    if not need_models():
        f = st.file_uploader("Upload a chest X-ray (JPEG, PNG or DICOM)", type=ALLOWED, key=f"single_{uk}")
        if f:
            with st.spinner("Processing…"): r = analyze(f.name, f.getvalue(), True, ms)
            if not r["ok"]: st.error(f"Could not process **{f.name}**: {r['err']}"); r = None
        if r: remember([r], "single"); log_run("single", [r], True)
    state = "Completed" if r else "Empty"
    s1, s2, s3 = st.columns([3.6, 0.9, 1.5])
    s1.markdown('<span class="cs" style="margin-right:8px">Workspace State:</span>' + "".join(f'<span class="chip {"on" if s == state else ""}">{s}</span>' for s in ["Empty", "Uploading", "Processing", "Completed"]), unsafe_allow_html=True)
    if s2.button("↺ Reset", key="si_reset"): st.session_state.uk += 1; st.rerun()
    if r:
        one = pd.DataFrame([dict(file=r["name"], p_opacity=round(r["ps"]["ensemble"], 4), p_resnet50=round(r["ps"]["resnet50"], 4), p_efficientnet_b0=round(r["ps"]["efficientnet_b0"], 4),
                                 prediction=cls_name(label_of(r)), threshold=round(THRESHOLD, 4), dimensions=r["meta"]["dims"], format=r["meta"]["fmt"], view=r["meta"]["view"])])
        s3.download_button("⬇ Download Results", one.to_csv(index=False).encode(), "mediscan_result.csv", "text/csv", key="si_dl")
    st.write("")
    left, right = st.columns([2.1, 1], gap="medium")
    with left:
        with st.container(border=True):
            if r:
                m = r["meta"]; ctitle("Radiograph & Grad-CAM Explainability", f'{r["name"]} · {m["dims"]} · {m["fmt"]}' + (f' · {m["view"]} view' if m["view"] else ""), ("Final conv block", "p-cyan"))
                mode = chips("View mode", ["Side-by-Side", "Interactive Overlay"], "si_mode")
                if mode == "Side-by-Side":
                    i1, i2 = st.columns(2)
                    with i1: img(r["g"], caption="Original chest X-ray (320×320 input)", clamp=True)
                    with i2: img(r["ov"], caption="Grad-CAM heatmap overlay (EfficientNet-B0)")
                else:
                    al = st.slider("Heatmap opacity", 0, 100, 50, key="si_alpha") / 100
                    _, mid, _ = st.columns([1, 2, 1])
                    with mid: img(blend(r["g"], r["heat"], al))
                st.markdown('<div class="mini" style="margin-top:8px"><span class="cs">Activation Intensity Scale</span><div class="scale"></div><div class="scale-l"><span>Low (0.0)</span><span>High (1.0)</span></div></div>', unsafe_allow_html=True)
            else:
                ctitle("Radiograph & Grad-CAM Explainability", "Upload an image to begin", ("Final conv block", "p-cyan"))
                empty_state("No radiograph loaded", "Upload a JPEG, PNG or DICOM chest X-ray above.", "🫁")
    with right:
        with st.container(border=True):
            if r:
                p = r["ps"]["ensemble"]; lbl = label_of(r); conf = max(p, 1 - p)
                ctitle("Predicted Classification", None, (C1 if lbl else C0, "p-red" if lbl else "p-green"))
                st.markdown(f'<div class="pred"><div class="cs">Model Output (not a diagnosis)</div><div class="plabel {"pos" if lbl else "neg"}">{cls_name(lbl)}</div>'
                            f'<div class="cs">Confidence Score</div><div style="font-size:1.7rem;font-weight:800">{conf:.1%}</div></div>'
                            f'<div class="cs">Class Probability Distribution</div>'
                            f'<div class="row" style="border:none;padding-bottom:0"><span style="color:#0f2540">{C1}</span><b style="color:{RED}">{p:.1%}</b></div><div class="bar"><div style="width:{p*100:.1f}%;background:{RED}"></div></div>'
                            f'<div class="row" style="border:none;padding-bottom:0"><span style="color:#0f2540">{C0}</span><b style="color:{GREEN}">{1-p:.1%}</b></div><div class="bar"><div style="width:{(1-p)*100:.1f}%;background:{GREEN}"></div></div>'
                            f'<div class="bar2"><div class="f" style="width:{p*100:.1f}%;background:{RED if p >= THRESHOLD else GREEN}"></div><div class="t" style="left:{THRESHOLD*100:.1f}%"></div></div>'
                            f'<div class="cs">Yellow marker = decision threshold {THRESHOLD:.2f}</div>', unsafe_allow_html=True)
            else:
                ctitle("Predicted Classification"); empty_state("Awaiting analysis", "The prediction and confidence appear here.", "⏳")
        with st.container(border=True):
            ctitle("Inference Metadata")
            lat = f'{r["lat"]*1000:.0f} ms + {r["lat_cam"]*1000:.0f} ms Grad-CAM' if r else "—"
            per = f'{r["ps"]["resnet50"]:.3f} / {r["ps"]["efficientnet_b0"]:.3f}' if r else "—"
            st.markdown(f'<div class="row"><span>Architecture</span><b>ResNet50 + EffNet-B0</b></div><div class="row"><span>P(opacity) ResNet50 / EffNet-B0</span><b>{per}</b></div>'
                        f'<div class="row"><span>Execution Device</span><b>{str(DEVICE).upper()}</b></div><div class="row"><span>Explainability</span><b>Grad-CAM</b></div>'
                        f'<div class="row"><span>Classification Threshold</span><b>{THRESHOLD:.2f}</b></div><div class="row"><span>Latency (first run)</span><b>{lat}</b></div>', unsafe_allow_html=True)
        st.markdown('<div class="warn-card">AI prediction only. Grad-CAM highlights regions influencing model confidence and is not a medical diagnosis. The model knows only Normal vs Lung opacity; other abnormalities may be wrongly flagged.</div>', unsafe_allow_html=True)

# ================= BATCH =================
elif page == "batch":
    header("Batch Analysis", "Process many chest X-rays at once with Grad-CAM explainability and structured report export.", "ba")
    fs, res = None, []
    top = st.container()
    left, right = st.columns([1, 1.3], gap="medium")
    with left:
        with st.container(border=True):
            ctitle("Multi-File X-ray Upload", "JPG, JPEG, PNG or DICOM cohorts. Remove files with the × in the uploader.")
            fs = st.file_uploader("Upload multiple chest X-rays", type=ALLOWED, accept_multiple_files=True, key=f"batch_{uk}", label_visibility="collapsed")
            if fs:
                st.markdown(f'<div class="cs" style="margin:6px 0">Selected Queue ({len(fs)} files)</div>' +
                            "".join(f'<div class="qi"><span class="mono">{x.name[:34]}</span><span>{x.name.rsplit(".",1)[-1].upper()} · {x.size/1024/1024:.1f} MB</span></div>' for x in fs[:5]) +
                            (f'<div class="cs">+ {len(fs)-5} more</div>' if len(fs) > 5 else ""), unsafe_allow_html=True)
                if len(fs) > 100: st.warning("More than 100 files: processing on CPU will be slow.")
    cam_on = True
    with right:
        with st.container(border=True):
            ctitle("Batch Processing Status", None, ("Idle" if not fs else "Processing", "p-gray"))
            cam_on = st.checkbox("Generate Grad-CAM for each image (slower on CPU)", value=True, key="ba_cam")
            ph = st.empty()
            if not fs:
                ph.markdown('<div class="cs">Upload images to start. Results appear below and feed the Evaluation and Overview pages.</div>', unsafe_allow_html=True)
            elif not need_models():
                bar = ph.progress(0.0, text="Analysing images…")
                for i, f in enumerate(fs):
                    res.append(analyze(f.name, f.getvalue(), cam_on, ms)); bar.progress((i + 1) / len(fs), text=f"Analysed {i+1}/{len(fs)}")
                ph.markdown(f'<div class="cs">{len(res)} of {len(fs)} images processed on {str(DEVICE).upper()}{" · Grad-CAM heatmaps generated" if cam_on else ""}</div>'
                            f'<div class="bar"><div style="width:100%;background:{GREEN}"></div></div>', unsafe_allow_html=True)
    ok = [x for x in res if x["ok"]]; bad = [x for x in res if not x["ok"]]
    if res: remember(res, "batch"); log_run("batch", res, cam_on)
    n1 = sum(label_of(x) for x in ok)
    # exports
    df = pd.DataFrame([dict(file=x["name"], p_opacity=round(x["ps"]["ensemble"], 4), p_resnet50=round(x["ps"]["resnet50"], 4), p_efficientnet_b0=round(x["ps"]["efficientnet_b0"], 4),
                            prediction=cls_name(label_of(x)), threshold=round(THRESHOLD, 4), dimensions=x["meta"]["dims"], format=x["meta"]["fmt"], view=x["meta"]["view"]) for x in ok] +
                      [dict(file=x["name"], prediction=f"ERROR: {x['err']}") for x in bad])
    with top:
        e1, e2, e3, _ = st.columns([1.1, 1.3, 1.5, 3])
        e1.download_button("⬇ Download CSV Report", df.to_csv(index=False).encode() if res else b"", "mediscan_predictions.csv", "text/csv", disabled=not res, key="ba_csv")
        zc = io.BytesIO(); zf = io.BytesIO()
        if ok and cam_on:
            with zipfile.ZipFile(zc, "w") as z:
                for x in ok: z.writestr(f"gradcam/{os.path.splitext(x['name'])[0]}_overlay.png", png_bytes(x["ov"]))
            with zipfile.ZipFile(zf, "w") as z:
                z.writestr("predictions.csv", df.to_csv(index=False))
                for x in ok:
                    stem = os.path.splitext(x["name"])[0]; z.writestr(f"gradcam/{stem}_overlay.png", png_bytes(x["ov"])); z.writestr(f"heatmaps/{stem}_heatmap.png", png_bytes(x["heat"]))
        e2.download_button("⬇ All Grad-CAM Images (ZIP)", zc.getvalue(), "mediscan_gradcam.zip", "application/zip", disabled=not (ok and cam_on), key="ba_zc")
        e3.download_button("⬇ Complete ZIP Report", zf.getvalue(), "mediscan_report.zip", "application/zip", type="primary", disabled=not (ok and cam_on), key="ba_zf")
    st.write("")
    tiles([("Total Images", len(fs) if fs else 0, "", "", "#0f2540"), ("Processed", len(ok), "", "", CYAN), ("Normal", len(ok) - n1, "", "", GREEN), ("Lung Opacity", n1, "", "", RED), ("Failed", len(bad), "", "", "#0f2540")])
    if ok:
        st.write("")
        f1c, f2c, f3c = st.columns([2.2, 1.6, 1.4])
        with f1c: flt = chips("Filter", ["All", C0, C1], "ba_flt")
        q = f2c.text_input("Search", placeholder="Search by filename…", label_visibility="collapsed")
        srt = f3c.selectbox("Sort", ["Upload order", "Confidence: High to Low", "Confidence: Low to High", "P(opacity): High to Low"], label_visibility="collapsed")
        show = [x for x in ok if (flt == "All" or cls_name(label_of(x)) == flt) and q.lower() in x["name"].lower()]
        conf = lambda x: max(x["ps"]["ensemble"], 1 - x["ps"]["ensemble"])
        if srt == "Confidence: High to Low": show = sorted(show, key=conf, reverse=True)
        elif srt == "Confidence: Low to High": show = sorted(show, key=conf)
        elif srt.startswith("P("): show = sorted(show, key=lambda x: x["ps"]["ensemble"], reverse=True)
        st.caption(f"Showing {len(show)} of {len(ok)} images")
        cols = st.columns(3)
        for i, x in enumerate(show):
            lbl = label_of(x); p = x["ps"]["ensemble"]
            with cols[i % 3]:
                with st.container(border=True):
                    img(side_by_side(x["g"], x["ov"]) if cam_on else x["g"], clamp=True)
                    st.markdown(f'<div class="row" style="border:none"><span class="mono" style="color:#0f2540">{x["name"][:26]}</span><b>{max(p, 1-p):.1%}</b></div>' +
                                pill(cls_name(lbl), "p-red" if lbl else "p-green"), unsafe_allow_html=True)
                    with st.popover("View Details"):
                        if cam_on: img(x["ov"])
                        st.write(f"**{x['name']}** · {x['meta']['dims']} · {x['meta']['fmt']}" + (f" · {x['meta']['view']} view" if x["meta"]["view"] else ""))
                        st.write(f"P(lung opacity): **{p:.3f}** (threshold {THRESHOLD:.2f})")
                        st.write(f"ResNet50 {x['ps']['resnet50']:.3f} · EfficientNet-B0 {x['ps']['efficientnet_b0']:.3f}")
                        st.caption(f"Latency: prediction {x['lat']*1000:.0f} ms" + (f" · Grad-CAM {x['lat_cam']*1000:.0f} ms" if x["lat_cam"] else ""))
    for x in bad: st.error(f"{x['name']}: {x['err']}")

# ================= EVALUATION =================
elif page == "eval":
    header("Model Evaluation", "Held-out test metrics, diagnostic curves and architecture benchmarks, plus results for your own uploads.", "ev")
    n_up = len(st.session_state.pool)
    t_up, t_bench = st.tabs([f"Your uploads ({n_up})", "Held-out test benchmark"])

    def curves(y, s):
        o = np.argsort(-s); ys = y[o]; tps = np.cumsum(ys); fps = np.cumsum(1 - ys)
        tpr = np.r_[0, tps / ys.sum()]; fpr = np.r_[0, fps / (1 - ys).sum()]
        auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))
        prec = tps / (tps + fps); rec = tps / ys.sum(); ap = float(np.sum((rec - np.r_[0, rec[:-1]]) * prec))
        return fpr, tpr, auc, rec, prec, ap

    with t_bench:
        if not metrics:
            st.info("test_metrics_nvo.json not found in the artifacts folder.")
        else:
            t = metrics["test"]; f1 = t.get("f1", 2 * t["precision"] * t["recall"] / (t["precision"] + t["recall"]))
            sub = f"Held-out test · n = {metrics['n']['test']:,}"
            tiles([("Accuracy", f"{t['accuracy']:.3f}", sub, "", CYAN), ("Precision", f"{t['precision']:.3f}", "Lung opacity class", "", AMBER), ("Recall (Sensitivity)", f"{t['recall']:.3f}", "Lung opacity class", "", CYAN),
                   ("F1-Score", f"{f1:.3f}", "Lung opacity class", "", GREEN), ("ROC-AUC", f"{t['roc_auc']:.3f}", "Ensemble", "", VIOLET)])
            st.write("")
            g1, g2, g3 = st.columns(3)
            with g1:
                with st.container(border=True):
                    ctitle("Confusion Matrix", f"Ensemble · threshold {metrics['threshold']:.2f}", ("2×2 Binary", "p-gray"))
                    st.markdown(f'<div class="cm"><div></div><div>Pred 0</div><div>Pred 1</div><div>Actual 0</div><div class="c" style="background:rgba(52,211,153,.30)">{t["tn"]}<div style="font-size:.65rem;font-weight:600">TN</div></div>'
                                f'<div class="c" style="background:rgba(248,113,113,.22)">{t["fp"]}<div style="font-size:.65rem;font-weight:600">FP</div></div><div>Actual 1</div>'
                                f'<div class="c" style="background:rgba(248,113,113,.22)">{t["fn"]}<div style="font-size:.65rem;font-weight:600">FN</div></div>'
                                f'<div class="c" style="background:rgba(52,211,153,.30)">{t["tp"]}<div style="font-size:.65rem;font-weight:600">TP</div></div></div>', unsafe_allow_html=True)
                    st.caption(f"Specificity {t['specificity']:.3f}")
            if preds is not None and {"y_true", "p_ensemble"} <= set(preds.columns):
                y = preds.y_true.values.astype(int); rows_roc, rows_pr, aucs, aps = [], [], {}, {}
                for k in ("resnet50", "efficientnet_b0", "ensemble"):
                    col = "p_" + k
                    if col in preds:
                        fpr, tpr, auc, rec, prec, ap = curves(y, preds[col].values); aucs[k], aps[k] = auc, ap
                        step = max(1, len(fpr) // 400)
                        rows_roc += [dict(model=MNAME[k], x=a, y=b) for a, b in zip(fpr[::step], tpr[::step])]; rows_pr += [dict(model=MNAME[k], x=a, y=b) for a, b in zip(rec[::step], prec[::step])]
                sc = alt.Scale(domain=list(MNAME.values()), range=[MCOL[k] for k in MNAME])
                with g2:
                    with st.container(border=True):
                        ctitle("ROC Curve", None, ("Ensemble AUC " + f"{aucs.get('ensemble', float('nan')):.3f}", "p-cyan"))
                        chart((alt.Chart(pd.DataFrame(rows_roc)).mark_line(strokeWidth=2.5).encode(x=alt.X("x:Q", title="False positive rate", scale=alt.Scale(domain=[0, 1])), y=alt.Y("y:Q", title="True positive rate", scale=alt.Scale(domain=[0, 1])),
                               color=alt.Color("model:N", scale=sc, legend=alt.Legend(title=None, orient="bottom"))) + alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#64748b").encode(x="x:Q", y="y:Q")).properties(height=230))
                with g3:
                    with st.container(border=True):
                        ctitle("Precision-Recall Curve", None, ("Ensemble AP " + f"{aps.get('ensemble', float('nan')):.3f}", "p-cyan"))
                        chart(alt.Chart(pd.DataFrame(rows_pr)).mark_line(strokeWidth=2.5).encode(x=alt.X("x:Q", title="Recall", scale=alt.Scale(domain=[0, 1])), y=alt.Y("y:Q", title="Precision", scale=alt.Scale(domain=[0.4, 1])),
                              color=alt.Color("model:N", scale=sc, legend=alt.Legend(title=None, orient="bottom"))).properties(height=230))
            else:
                with g2:
                    with st.container(border=True):
                        ctitle("ROC Curve", None, (f"AUC {t['roc_auc']:.3f}", "p-cyan")); p = os.path.join(ART, "roc_nvo.png")
                        if os.path.exists(p): img(p)
                with g3:
                    with st.container(border=True):
                        ctitle("Precision-Recall Curve"); empty_state("Not available", "Add test_predictions_nvo.csv to the artifacts folder (see export cell) to draw ROC and PR curves natively.", "📈")
            h1, h2 = st.columns(2)
            for col, (ycol, ttl) in zip((h1, h2), (("acc", "Training vs Validation Accuracy"), ("loss", "Training vs Validation Loss"))):
                with col:
                    with st.container(border=True):
                        mdl = st.radio("Model", [k for k, v in hist.items() if v is not None] or ["—"], horizontal=True, key=f"ev_m_{ycol}", label_visibility="collapsed", format_func=lambda k: MNAME.get(k, k))
                        ctitle(ttl, f"{MNAME.get(mdl, mdl)} · per epoch (stage 1 head, then fine-tune)")
                        H = hist.get(mdl)
                        if H is not None:
                            L = pd.concat([pd.DataFrame({"epoch": np.arange(1, len(H) + 1), "value": H[f"train_{ycol}"], "set": "Train"}), pd.DataFrame({"epoch": np.arange(1, len(H) + 1), "value": H[f"val_{ycol}"], "set": "Validation"})])
                            chart(alt.Chart(L).mark_line(point=True, strokeWidth=2.5).encode(x=alt.X("epoch:Q", title="Epoch"), y=alt.Y("value:Q", title=ycol.capitalize(), scale=alt.Scale(zero=False)),
                                  color=alt.Color("set:N", scale=alt.Scale(domain=["Train", "Validation"], range=[AMBER, RED]), legend=alt.Legend(title=None, orient="bottom"))).properties(height=220))
                        else: empty_state("No history file", "")
            with st.container(border=True):
                ctitle("Model Architecture Comparison", "Same held-out test patients for every row", ("T4 forward pass, batch 1", "p-gray"))
                lat = metrics.get("latency_ms_mean_median", {}); rows = []
                if cmpdf is not None:
                    for k in ("resnet50", "efficientnet_b0", "ensemble"):
                        if k in cmpdf.index:
                            c = cmpdf.loc[k]; ms_ = (f"{lat[k][0]:.1f} ms" if k in lat else (f"≈ {lat['resnet50'][0] + lat['efficientnet_b0'][0]:.1f} ms (sum)" if lat else "—"))
                            rows.append({"Model": MNAME[k], "Accuracy": f"{c.accuracy:.3f}", "Precision": f"{c.precision:.3f}", "Recall": f"{c.recall:.3f}", "F1-Score": f"{c.f1:.3f}", "ROC-AUC": f"{c.roc_auc:.3f}", "Inference time": ms_})
                if rows: st.markdown(html_table(pd.DataFrame(rows)), unsafe_allow_html=True)
                else: st.info("model_comparison_nvo.csv not found.")
                st.caption("Inference time is forward pass only (no file decoding or Grad-CAM), 5 warm-up + 50 runs on a Tesla T4; ensemble time is the sum of the two models.")
            appa = load_csv("appa_breakdown_nvo.csv"); ci = load_json("bootstrap_ci_nvo.json")
            if appa is not None or ci:
                q1, q2 = st.columns([1.6, 1])
                if appa is not None:
                    with q1:
                        with st.container(border=True):
                            ctitle("Performance by projection (AP vs PA)", "Ensemble on held-out test patients, from the DICOM ViewPosition tag", ("Bias check", "p-gray"))
                            A_ = appa.copy()
                            for c_ in ("opacity_share", "accuracy", "precision", "recall", "specificity", "roc_auc"):
                                if c_ in A_: A_[c_] = A_[c_].map(lambda v: "—" if v != v else f"{v:.3f}")
                            A_ = A_[["view", "n", "opacity_share", "accuracy", "recall", "specificity", "roc_auc"]].rename(columns={"view": "View", "n": "n", "opacity_share": "Opacity share", "accuracy": "Accuracy", "recall": "Recall", "specificity": "Specificity", "roc_auc": "ROC-AUC"})
                            st.markdown(html_table(A_), unsafe_allow_html=True)
                            st.caption("Groups with few images give very uncertain estimates. Differences between views are observations, not proven causes.")
                if ci:
                    with q2:
                        with st.container(border=True):
                            ctitle("95% bootstrap confidence intervals", f"{ci.get('resamples', '')} resamples over test patients", ("Ensemble", "p-cyan"))
                            st.markdown("".join(f'<div class="row"><span>{lab}</span><b>{ci[k][0]:.3f} – {ci[k][1]:.3f}</b></div>' for k, lab in (("accuracy", "Accuracy"), ("recall", "Recall"), ("specificity", "Specificity"), ("roc_auc", "ROC-AUC")) if k in ci), unsafe_allow_html=True)
            st.warning(f"Out-of-scope check: {metrics['notnormal_flagged_as_opacity']:.1%} of held-out 'No Lung Opacity / Not Normal' patients (never seen in training) were flagged as lung opacity. Positive outputs must not be read as pneumonia.")

    with t_up:
        pool = list(st.session_state.pool.values())
        if not pool:
            empty_state("Nothing analysed yet in this session", "Upload images on the Single Image or Batch page and their results will appear here.", "🗂")
        else:
            d = pd.DataFrame(pool); d["idx"] = np.arange(1, len(d) + 1); d["pct"] = d.p * 100; d["pred"] = np.where(d.p >= THRESHOLD, C1, C0)
            tiles([("Images analysed", len(d), "This session", "", CYAN), (C1, int((d.p >= THRESHOLD).sum()), f"{(d.p >= THRESHOLD).mean():.0%} of images", "", RED),
                   ("Mean P(opacity)", f"{d.p.mean():.3f}", "", "", AMBER), ("Median prediction time", f"{d.lat_ms.median():.0f} ms", "", "", GREEN)])
            st.markdown("##### Optional: add true labels to measure accuracy on your uploads")
            st.caption("CSV with a file column (file name or patient ID) and a label column (0/1, or Normal / Lung opacity).")
            lab_file = st.file_uploader("Labels CSV", type=["csv"], key=f"labels_{uk}")
            truth = None
            if lab_file:
                try:
                    L = pd.read_csv(lab_file); cols = {c.lower(): c for c in L.columns}
                    fc = next((cols[c] for c in ("file", "filename", "patientid", "image", "name") if c in cols), None)
                    lc = next((cols[c] for c in ("label", "target", "class", "truth") if c in cols), None)
                    if not fc or not lc: raise ValueError("need a file column and a label column")
                    pos = {"1", "opacity", "lung opacity", "lung_opacity", "positive", "pos"}; neg = {"0", "normal", "negative", "neg"}
                    mp = lambda v: 1 if str(v).strip().lower() in pos else 0 if str(v).strip().lower() in neg else np.nan
                    L["stem"] = L[fc].astype(str).map(lambda s: os.path.splitext(s)[0].lower()); L["y"] = L[lc].map(mp)
                    d["stem"] = d.file.map(lambda s: os.path.splitext(s)[0].lower())
                    mm = d.merge(L[["stem", "y"]].dropna().drop_duplicates("stem"), on="stem", how="inner")
                    if mm.empty: raise ValueError("no label matched any analysed file name")
                    truth = mm; st.success(f"Matched {len(mm)} of {len(d)} analysed images to labels.")
                except Exception as e:
                    st.error(f"Could not use the labels file: {e}")
            dom, rng = [C1, C0], [RED, GREEN]
            if truth is not None:
                y = truth.y.astype(int).values; s = truth.p.values; yh = (s >= THRESHOLD).astype(int)
                tn_, fp_, fn_, tp_ = int(((y == 0) & (yh == 0)).sum()), int(((y == 0) & (yh == 1)).sum()), int(((y == 1) & (yh == 0)).sum()), int(((y == 1) & (yh == 1)).sum())
                div = lambda a, b: a / b if b else float("nan")
                prec, rec, spec = div(tp_, tp_ + fp_), div(tp_, tp_ + fn_), div(tn_, tn_ + fp_); auc = None
                if len(set(y)) == 2: _, _, auc, _, _, _ = curves(y, s)
                st.markdown(f"##### Performance on your {len(y)} labelled upload(s)")
                if len(y) < 30: st.warning("Fewer than 30 labelled images: these numbers are very uncertain and should not be compared with the held-out test results.")
                tiles([(lab, "n/a" if v != v else f"{v:.3f}", "", "", col) for lab, v, col in [("Accuracy", (tp_ + tn_) / len(y), CYAN), ("Precision", prec, AMBER), ("Recall", rec, CYAN), ("Specificity", spec, GREEN), ("ROC-AUC", auc if auc is not None else float("nan"), VIOLET)]])
                st.markdown(f'<div class="cm" style="max-width:420px;margin-top:10px"><div></div><div>Pred 0</div><div>Pred 1</div><div>Actual 0</div><div class="c" style="background:rgba(52,211,153,.30)">{tn_}</div><div class="c" style="background:rgba(248,113,113,.22)">{fp_}</div>'
                            f'<div>Actual 1</div><div class="c" style="background:rgba(248,113,113,.22)">{fn_}</div><div class="c" style="background:rgba(52,211,153,.30)">{tp_}</div></div>', unsafe_allow_html=True)
                tc = {(0, 0): "True negative", (1, 1): "True positive", (0, 1): "False positive", (1, 0): "False negative"}
                d = d.merge(truth[["file", "y"]], on="file", how="left")
                d["pred"] = [tc[(int(a), int(b))] if a == a else "Unlabelled" for a, b in zip(d.y, (d.p >= THRESHOLD).astype(int))]
                dom, rng = ["True positive", "False positive", "True negative", "False negative", "Unlabelled"], [RED, CYAN, GREEN, AMBER, "#64748b"]
            st.markdown("##### Probability of lung opacity per image")
            pts = alt.Chart(d).mark_circle(size=90, opacity=.9).encode(x=alt.X("idx:Q", title="Image # (order analysed)"), y=alt.Y("pct:Q", title="P(lung opacity) %", scale=alt.Scale(domain=[0, 100])),
                  color=alt.Color("pred:N", scale=alt.Scale(domain=dom, range=rng), legend=alt.Legend(title=None, orient="bottom")), tooltip=["file", alt.Tooltip("pct:Q", format=".1f"), "pred"])
            chart((pts + alt.Chart(pd.DataFrame({"y": [THRESHOLD * 100]})).mark_rule(color=AMBER, strokeDash=[6, 4]).encode(y="y:Q")).properties(height=300))
            ths = np.linspace(0.05, 0.95, 19); sweep = pd.DataFrame({"threshold": ths, "% flagged as Lung Opacity": [(d.p >= t_).mean() * 100 for t_ in ths]})
            s1, s2 = st.columns(2)
            with s1:
                st.markdown("##### Threshold vs share flagged"); chart(alt.Chart(sweep).mark_line(point=True, color=CYAN).encode(x="threshold:Q", y="% flagged as Lung Opacity:Q").properties(height=220))
            with s2:
                st.markdown("##### Distribution of probabilities"); chart(alt.Chart(d).mark_bar(color=CYAN).encode(x=alt.X("pct:Q", bin=alt.Bin(maxbins=10), title="P(lung opacity) %"), y="count():Q").properties(height=220))
            with st.expander("Per-image table"): st.dataframe(d[["file", "p", "p_resnet50", "p_efficientnet_b0", "pred", "source", "lat_ms", "lat_cam_ms"]].round(3), hide_index=True)

# ================= EXPERIMENTS =================
elif page == "exp":
    header("Experiments & Training", "Training runs, hyperparameters and telemetry recorded for ResNet50 and EfficientNet-B0, plus this session's inference runs.", "ex")
    runs_t = []
    for k, H in hist.items():
        if H is None: continue
        tr = (metrics or {}).get("training", {}).get(k, {}); lrs = " → ".join(f"{v:.0e}".replace("e-0", "e-") for v in H.groupby("stage", sort=False).lr.first())
        b = H.loc[H.val_auc.idxmax()]
        runs_t.append(dict(key=k, Architecture=MNAME[k], LR=lrs, Epochs=len(H), best_auc=float(b.val_auc), val_acc=float(b.val_acc), val_loss=float(b.val_loss), secs=tr.get("train_seconds")))
    best = max(runs_t, key=lambda r: r["best_auc"]) if runs_t else None
    tiles([("Training Runs", len(runs_t) if runs_t else "—", "Recorded from history files", "🧪", CYAN), ("Best Validation ROC-AUC", f"{best['best_auc']:.4f}" if best else "—", best["Architecture"] if best else "", "🏆", GREEN),
           ("Final Selected Model", MNAME.get((metrics or {}).get("final_model", ""), "—"), "Chosen on validation AUC", "✔", VIOLET), ("Training Status", "Completed" if runs_t else "—", ("Tracking: MLflow (local store)" if MLFLOW_LOGGED else "Tracking: local files (MLflow pending)"), "●", AMBER)])
    st.write("")
    with st.container(border=True):
        ctitle("Experiment History", "Tracked training runs on the Normal vs Lung opacity task", (("Store: MLflow (local)" if MLFLOW_LOGGED else "Store: local files"), "p-gray"))
        if runs_t:
            T = pd.DataFrame([{"Run": r["key"] + "_nvo", "Architecture": r["Architecture"], "Learning rate (per stage)": r["LR"], "Batch size": 32, "Epochs run": r["Epochs"],
                               "Best val AUC": f"{r['best_auc']:.4f}", "Val acc @ best": f"{r['val_acc']:.3f}", "Val loss @ best": f"{r['val_loss']:.3f}",
                               "Duration": f"{r['secs']/60:.1f} min" if r["secs"] else "—", "Status": "Completed"} for r in runs_t])
            st.markdown(html_table(T), unsafe_allow_html=True)
        else:
            empty_state("No experiment records available", "Place the *_nvo_history.csv files in the artifacts folder.", "🧪")
    st.write("")
    if runs_t:
        ch = st.columns(4)
        for col, (c_, ttl) in zip(ch, [("train_loss", "Training Loss"), ("val_loss", "Validation Loss"), ("train_acc", "Training Accuracy"), ("val_acc", "Validation Accuracy")]):
            L = pd.concat([pd.DataFrame({"epoch": np.arange(1, len(H) + 1), "value": H[c_], "model": MNAME[k]}) for k, H in hist.items() if H is not None])
            with col:
                with st.container(border=True):
                    ctitle(ttl)
                    chart(alt.Chart(L).mark_line(strokeWidth=2.3).encode(x=alt.X("epoch:Q", title="Epoch"), y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)),
                          color=alt.Color("model:N", scale=alt.Scale(domain=list(MNAME.values())[:2], range=[CYAN, VIOLET]), legend=alt.Legend(title=None, orient="bottom"))).properties(height=170))
        st.write("")
        with st.container(border=True):
            sel = st.selectbox("Run details", [r["key"] for r in runs_t], format_func=lambda k: MNAME[k] + " (" + k + "_nvo)")
            r = next(x for x in runs_t if x["key"] == sel)
            ctitle("Experiment Details Panel", f"{MNAME[sel]}")
            ft = "layer4 unfrozen" if sel == "resnet50" else "features 6–8 unfrozen"
            st.markdown(f'<div class="row"><span>Hyperparameters</span><b>Adam · LR {r["LR"]} · batch 32 · dropout 0.3 · label smoothing 0.05</b></div>'
                        f'<div class="row"><span>Model configuration</span><b>ImageNet-pretrained · stage 1 head only, stage 2 {ft} · class-weighted CE · early stopping (patience 3)</b></div>'
                        f'<div class="row"><span>Training duration</span><b>{(r["secs"] or 0)/60:.1f} min on Tesla T4</b></div><div class="row"><span>Checkpoint</span><b>{sel}_nvo_best.pt</b></div>'
                        f'<div class="row"><span>Dataset configuration</span><b>RSNA Stage 2 · Normal vs Lung opacity · {SIZE}×{SIZE} · patient-level split</b></div>'
                        f'<div class="row"><span>Selection metric</span><b>Validation ROC-AUC (test set untouched)</b></div>', unsafe_allow_html=True)
    st.write("")
    sw = load_csv("sweep_results_nvo.csv")
    if sw is not None and "best_val_auc" in sw:
        with st.container(border=True):
            ctitle("Hyperparameter Sweep", "EfficientNet-B0, one factor changed at a time, compared on validation ROC-AUC only (test set not used)", ("Shortened protocol", "p-gray"))
            b0 = sw.loc[sw.name == "baseline", "best_val_auc"]
            noise = abs(float(b0.iloc[0]) - float(sw.loc[sw.name == "baseline_seed7", "best_val_auc"].iloc[0])) if (len(b0) and (sw.name == "baseline_seed7").any()) else None
            S = sw.copy(); S["Δ vs baseline"] = (S.best_val_auc - float(b0.iloc[0])).map(lambda v: f"{v:+.4f}") if len(b0) else "—"
            S = S.sort_values("best_val_auc", ascending=False)
            T_ = pd.DataFrame({"Run": S.name, "LR": S.lr.map(lambda v: f"{v:g}"), "Dropout": S.dropout, "Batch": S.bs, "Augmentation": S.aug, "Val AUC": S.best_val_auc.map(lambda v: f"{v:.4f}"),
                               "Δ vs baseline": S["Δ vs baseline"], "Val acc": S.val_acc_at_best.map(lambda v: f"{v:.3f}"), "Epochs": S.epochs_run, "Minutes": S.minutes.map(lambda v: f"{v:.1f}")})
            st.markdown(html_table(T_), unsafe_allow_html=True)
            if noise is not None: st.caption(f"Baseline seed-to-seed spread: {noise:.4f} AUC. Differences smaller than this are not meaningful. The final models were not changed by this sweep.")
    st.write("")
    with st.container(border=True):
        ctitle("This Session's Inference Runs", "Logged automatically for every single-image or batch analysis")
        if st.session_state.runs:
            R = pd.DataFrame(st.session_state.runs); st.markdown(html_table(R), unsafe_allow_html=True)
            st.download_button("⬇ Download run log (CSV)", R.to_csv(index=False).encode(), "mediscan_session_runs.csv", "text/csv")
        else:
            empty_state("No inference runs yet", "Analyse an image to log a run.", "🕘")

# ================= ABOUT =================
else:
    nn_rate = (metrics or {}).get("notnormal_flagged_as_opacity", 0.661)
    header("About & Limitations", "System documentation, dataset provenance, architecture details and responsible-AI boundaries.", "ab")
    st.markdown('<div style="background:rgba(251,191,36,.10);border:1px solid rgba(251,191,36,.45);border-radius:14px;padding:16px 20px"><b style="color:#b45309">⚠ Limitations and Responsible AI</b><br>'
                '<span style="color:#7a4b06;font-size:.9rem">This is a research prototype, not a medical device. Predictions are not medical diagnoses and must not be used as a substitute for professional clinical evaluation.</span></div>', unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            ctitle("About MediScan"); st.markdown('<div class="cs" style="font-size:.88rem">An AI-assisted chest radiograph classification prototype built to explore visual explainability in medical imaging. '
                '<b>Two ImageNet-pretrained CNNs (ResNet50, EfficientNet-B0) are fine-tuned on public RSNA data; their probabilities are averaged and Grad-CAM highlights the regions that most influence the score.</b></div>', unsafe_allow_html=True)
    with b:
        with st.container(border=True):
            ctitle("Project Objective", "Binary classification of frontal chest X-rays")
            st.markdown(f'<div style="display:flex;gap:10px"><div style="flex:1;background:rgba(52,211,153,.15);border:1px solid rgba(52,211,153,.4);border-radius:10px;padding:10px"><div class="cs">Class 0</div><b style="color:{GREEN}">Normal</b></div>'
                        f'<div style="flex:1;background:rgba(248,113,113,.15);border:1px solid rgba(248,113,113,.4);border-radius:10px;padding:10px"><div class="cs">Class 1</div><b style="color:{RED}">Lung Opacity</b></div></div>'
                        '<div class="cs" style="margin-top:8px">"No Lung Opacity / Not Normal" patients were excluded from training, validation and test.</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            ctitle("Dataset"); st.markdown('<b>RSNA Pneumonia Detection Challenge, Stage 2</b><div class="cs" style="margin-top:6px">Public labelled DICOM chest radiographs (26,684 patients). Used here: Normal (8,851) and Lung Opacity (6,012) patients, split by patient into 70/15/15.</div>', unsafe_allow_html=True)
    with c2:
        with st.container(border=True):
            ctitle("Model Architecture")
            st.markdown('<div class="row"><span>ResNet50</span><b>Residual CNN</b></div><div class="row"><span>EfficientNet-B0</span><b>Compound scaled</b></div><div class="row"><span>Ensemble</span><b>Mean of probabilities</b></div>', unsafe_allow_html=True)
    with c3:
        with st.container(border=True):
            ctitle("Technology Stack")
            st.markdown('<div class="stack">' + "".join(f"<span>{x}</span>" for x in ["Python", "PyTorch", "Torchvision", "Streamlit", "Pandas", "NumPy", "OpenCV", "PyDICOM", "Altair", "Grad-CAM"]) + '<span style="opacity:.6">MLflow</span></div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        with st.container(border=True):
            ctitle("Dataset Limitations")
            st.markdown('<div class="cs" style="font-size:.86rem">Single public source and a single split; no external validation. Acquisition protocols, scanner hardware, patient demographics and projection (AP vs PA) may differ in other settings and degrade accuracy. '
                        'Labels are derived from radiologist annotations and contain noise. No demographic or AP/PA subgroup analysis was performed.</div>', unsafe_allow_html=True)
    with d2:
        with st.container(border=True):
            ctitle("Model Limitations")
            st.markdown(f'<div class="cs" style="font-size:.86rem">The model separates Normal from annotated lung opacity only. On held-out "Not Normal" patients it flagged about <b>{nn_rate:.0%}</b> as opacity, so other abnormalities (for example effusion or atelectasis) can trigger positives. '
                        'Grad-CAM gives coarse attention maps, not precise lesion segmentation, and does not prove clinical reasoning. Resizing to 320×320 loses fine detail.</div>', unsafe_allow_html=True)
