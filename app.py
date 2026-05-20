"""
ClassroomAI — YOLOv8 Custom Model + MediaPipe Hybrid
Classes: sleeping, raisehand, telephone, lookingaround,
         lookingboard, read, writing, stand
"""

import streamlit as st
import cv2, numpy as np, time, json, os, sys, tempfile
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from utils.yolo_detector import HybridDetector, CLASS_META, DEFAULT_META
from utils.comparison_tab import render_comparison_tab
from utils.video_utils import encode_h264, make_video_writer, video_bytes_for_streamlit

st.set_page_config(
    page_title="ClassroomAI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
:root{
  --bg0:#06080F; --bg1:#0C1018; --bg2:#111826;
  --border:#1A2540; --border2:#243050;
  --blue:#2F8EFF; --cyan:#00D4FF; --green:#00E5A0;
  --red:#FF3B5C; --yellow:#FFB800; --orange:#FF7A30;
  --purple:#C060FF; --muted:#5A6A88; --dim:#2A3550; --text:#D8E4F8;
}
html,body,[data-testid="stApp"]{
  background:var(--bg0)!important;font-family:'DM Sans',sans-serif;color:var(--text);
}
[data-testid="stSidebar"]{background:var(--bg1)!important;border-right:1px solid var(--border)!important;}
[data-testid="stSidebar"] *{color:var(--text)!important;}

.hdr{background:linear-gradient(135deg,#06080F,#0C1525 60%,#0A1220);
  border:1px solid var(--border2);border-radius:14px;padding:24px 32px;
  margin-bottom:20px;position:relative;overflow:hidden;}
.hdr::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,transparent,var(--blue),var(--cyan),transparent);}
.hdr-title{font-size:2rem;font-weight:700;letter-spacing:-.5px;
  background:linear-gradient(135deg,var(--blue),var(--cyan));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;}
.hdr-sub{color:var(--muted);font-size:.86rem;margin-top:5px;font-weight:300;}
.badge{display:inline-block;padding:3px 11px;border-radius:20px;font-size:.68rem;
  font-weight:600;letter-spacing:.5px;margin-right:5px;}
.b-live{background:rgba(0,229,160,.12);color:var(--green);border:1px solid rgba(0,229,160,.3);}
.b-yolo{background:rgba(47,142,255,.12);color:var(--blue);border:1px solid rgba(47,142,255,.3);}
.b-mp{background:rgba(0,212,255,.12);color:var(--cyan);border:1px solid rgba(0,212,255,.3);}
.b-custom{background:rgba(192,96,255,.2);color:var(--purple);border:1px solid rgba(192,96,255,.4);}

/* Metric grid */
.mgrid{display:grid;gap:12px;margin:12px 0;}
.mc{background:var(--bg1);border:1px solid var(--border);border-radius:11px;
  padding:16px 18px;position:relative;overflow:hidden;transition:border-color .2s;}
.mc:hover{border-color:var(--blue);}
.mc::after{content:'';position:absolute;bottom:0;left:0;right:0;height:2px;}
.mc-g::after{background:var(--green);} .mc-r::after{background:var(--red);}
.mc-y::after{background:var(--yellow);} .mc-o::after{background:var(--orange);}
.mc-p::after{background:var(--purple);} .mc-b::after{background:var(--blue);}
.mc-c::after{background:var(--cyan);}
.mic{font-size:1.4rem;margin-bottom:5px;}
.mlb{font-size:.65rem;color:var(--muted);text-transform:uppercase;letter-spacing:1.2px;}
.mva{font-size:1.9rem;font-weight:700;font-family:'DM Mono',monospace;line-height:1;}
.v-g{color:var(--green);} .v-r{color:var(--red);} .v-y{color:var(--yellow);}
.v-o{color:var(--orange);} .v-p{color:var(--purple);} .v-b{color:var(--blue);}
.v-c{color:var(--cyan);}

/* Alert */
.abox{border-radius:8px;padding:10px 14px;margin-bottom:6px;
  font-size:.83rem;display:flex;align-items:center;gap:8px;}
.a-sleep{background:rgba(255,59,92,.08);border:1px solid rgba(255,59,92,.3);color:#FCA5A5;}
.a-hand{background:rgba(0,212,255,.08);border:1px solid rgba(0,212,255,.3);color:#A5F3FF;}
.a-phone{background:rgba(192,96,255,.08);border:1px solid rgba(192,96,255,.3);color:#DDB3FF;}
.a-look{background:rgba(0,130,230,.08);border:1px solid rgba(0,130,230,.3);color:#BAD8FF;}
.a-none{background:var(--bg2);border:1px solid var(--border);color:var(--dim);
  text-align:center;padding:16px;}

.panel{background:var(--bg2);border:1px solid var(--border);border-radius:11px;
  padding:16px 18px;margin-bottom:13px;}
.pt{font-size:.68rem;text-transform:uppercase;letter-spacing:1.5px;
  color:var(--muted);font-weight:600;margin-bottom:11px;}

[data-testid="stTabs"] [data-baseweb="tab-list"]{
  background:var(--bg1)!important;border-radius:11px 11px 0 0;
  padding:5px 7px 0;border-bottom:1px solid var(--border);gap:4px;}
[data-testid="stTabs"] button{background:transparent!important;color:var(--muted)!important;
  border-radius:7px 7px 0 0!important;font-weight:500;font-size:.82rem;}
[data-testid="stTabs"] button[aria-selected="true"]{
  background:var(--bg2)!important;color:var(--cyan)!important;
  border-bottom:2px solid var(--cyan)!important;}
.stButton>button{
  background:linear-gradient(135deg,var(--blue),#1A6FD4)!important;
  color:#fff!important;border:none!important;border-radius:8px!important;
  font-weight:600!important;font-family:'DM Sans',sans-serif!important;
  transition:all .2s;}
.stButton>button:hover{transform:translateY(-1px);
  box-shadow:0 4px 16px rgba(47,142,255,.4)!important;}
hr{border-color:var(--border)!important;}
::-webkit-scrollbar{width:4px;}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
.empty-box{background:var(--bg1);border:2px dashed var(--border);
  border-radius:13px;height:300px;display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:10px;}
.modbadge{background:var(--bg2);border:1px solid var(--border2);
  border-radius:8px;padding:9px 13px;font-size:.76rem;
  font-family:'DM Mono',monospace;color:var(--cyan);margin-bottom:11px;}
.legend-row{display:flex;align-items:center;gap:8px;padding:5px 0;font-size:.8rem;}
.lc{width:12px;height:12px;border-radius:3px;flex-shrink:0;}
.footer{text-align:center;color:var(--dim);font-size:.68rem;
  padding:16px;border-top:1px solid var(--border);margin-top:24px;}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────
def _init():
    D = {"detector":None,"cam_running":False,"cam_history":[],
         "session_start":None,"custom_model_path":None,
         "last_video_result":None,
         "student_history": {},
         "focus_pinned_id": None,
         "report_snapshots": [],
         "cmp_last_result": None,   # reset on restart — stale media refs
         "cmp_rtdetr_det": None,
         "cmp_rtdetr_path": None,
         }
    for k,v in D.items():
        if k not in st.session_state: st.session_state[k]=v
_init()

output_dir = ROOT/"outputs"/"demo_results"
output_dir.mkdir(parents=True, exist_ok=True)


def get_det() -> HybridDetector:
    if st.session_state.detector is None:
        with st.spinner("🧠 Loading model…"):
            st.session_state.detector = HybridDetector(
                custom_model_path=st.session_state.custom_model_path,
        	use_tracking=True,
            )
    return st.session_state.detector

def rgb(f): return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)

def alert_class(a):
    a=a.lower()
    if "sleeping" in a:                          return "a-sleep"
    if "raising_hand" in a or "hand" in a:       return "a-hand"
    if "phone" in a or "lookingtelephone" in a:  return "a-phone"
    return "a-look"

def render_alerts(alerts):
    if not alerts:
        st.markdown('<div class="abox a-none">✓ No active alerts</div>',
                    unsafe_allow_html=True); return
    st.markdown("".join(
        f'<div class="abox {alert_class(a)}">{a}</div>'
        for a in alerts[:8]), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:16px 0 8px;">
      <div style="font-size:2rem;">🎓</div>
      <div style="font-size:1.05rem;font-weight:700;color:#2F8EFF;">ClassroomAI</div>
      <div style="font-size:.65rem;color:#5A6A88;letter-spacing:1px;"></div>
    </div><hr>""", unsafe_allow_html=True)

    # ── Model Upload ─────────────────────────────────────────
    st.markdown("**🤖 YOLO Model**")
    mfile = st.file_uploader(
        "Upload your trained .pt file",
        type=["pt"],
        help="YOLOv8 best.pt — sleeping, lookingtelephone, lookingaround, raising_hand, etc."
    )
    if mfile:
        save_path = output_dir/mfile.name
        save_path.write_bytes(mfile.getbuffer())
        if st.session_state.custom_model_path != str(save_path):
            st.session_state.custom_model_path = str(save_path)
            st.session_state.detector = None
            st.success(f"✅ {mfile.name} loaded!")
            st.rerun()

    det = st.session_state.detector
    if det:
        st.markdown(f'<div class="modbadge">🔧 {det.model_info}</div>',
                    unsafe_allow_html=True)
        if det.class_names:
            st.markdown("**Detected classes:**")
            cls_html = ""
            for cn in det.class_names:
                meta = CLASS_META.get(cn, DEFAULT_META)
                r,g,b_ = meta["color"][2],meta["color"][1],meta["color"][0]
                cls_html += (f'<div class="legend-row">'
                             f'<div class="lc" style="background:rgb({r},{g},{b_})"></div>'
                             f'{meta["emoji"]} {cn}</div>')
            st.markdown(cls_html, unsafe_allow_html=True)
    else:
        st.info("ℹ️ COCO / Haar mode runs without a custom model.")

    col_r1,col_r2 = st.columns(2)
    with col_r1:
        if st.button("🔄 Reload"):
            st.session_state.detector = None; st.rerun()
    with col_r2:
        if st.button("🗑️ Reset"):
            st.session_state.detector = None
            st.session_state.custom_model_path = None; st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**⚙️ YOLO Parameters**")
    yconf = st.slider("Confidence Threshold", 0.20, 0.85, 0.40, 0.05)
    iou   = st.slider("IOU Threshold",        0.20, 0.80, 0.45, 0.05)
    track = st.checkbox("Object Tracking (ID)", value=True)

    st.markdown("**⚙️ MediaPipe Parameters**")
    st.caption("(EAR / pose activates in COCO / Haar mode)")
    ear_t = st.slider("EAR Threshold", 0.15, 0.35, 0.22, 0.01)
    yaw_t = st.slider("Yaw Angle °",   15,   45,   25,   1)

    if det:
        det.YOLO_CONF   = yconf
        det.IOU_THRESH  = iou
        det.USE_TRACKING= track
        det.EAR_THRESH  = ear_t
        det.YAW_THRESH  = yaw_t

    st.markdown("<hr>", unsafe_allow_html=True)
    flist = list(output_dir.glob("*"))
    st.markdown(f"**📁 Outputs:** `{len(flist)}` files")
    if st.button("🗑️ Clear Outputs"):
        for f in flist:
            if f.suffix not in [".pt"]: f.unlink(missing_ok=True)
        st.rerun()


# ─────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────
det_now = st.session_state.detector
mode_badge = (f'<span class="badge b-custom">✨ CUSTOM MODEL</span>'
              if (det_now and det_now._yolo_mode=="custom")
              else f'<span class="badge b-yolo"></span>')

st.markdown(f"""
<div class="hdr">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;">
    <div>
      <div class="hdr-title">🎓 ClassroomAI</div>
      <div class="hdr-sub"></div>
      <div style="margin-top:9px;">
        <span class="badge b-live"></span>
        {mode_badge}
        <span class="badge b-mp"></span>
      </div>
    </div>
    <div style="color:#2A3550;font-size:.75rem;font-family:'DM Mono',monospace;text-align:right;">
      {datetime.now().strftime("%d.%m.%Y<br>%H:%M")}
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  Dynamic metric cards — based on model classes
# ─────────────────────────────────────────────────────────────
def render_metrics(res, col_count=5):
    cls_order = ["sleeping","lookingtelephone","lookingaround",
                 "raising_hand","lookingboard","lookingcomputer","reading","stand"]
    all_cls = list(dict.fromkeys(cls_order + list(res.by_class.keys())))
    cols = st.columns(min(col_count, len(all_cls)+1))

    cols[0].metric("👥 Total", res.total)

    for i,cn in enumerate(all_cls[:col_count-1]):
        meta = CLASS_META.get(cn, DEFAULT_META)
        cnt  = res.by_class.get(cn,0)
        alert_cls = ("sleeping","lookingtelephone","lookingaround")
        cols[i+1].metric(f"{meta['emoji']} {meta['label']}", cnt,
                         delta=f"+{cnt}" if cnt and cn in alert_cls else None,
                         delta_color="inverse" if cn in ("sleeping","lookingtelephone") else "normal")


# ─────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────
tab_live, tab_vid, tab_img, tab_report, tab_res, tab_about, tab_compare = st.tabs([
        "📹 Live Camera",
        "🎬 Demo Video",
        "🖼️ Demo Image",
        "📊 Report & Students",
        "🗂️ Archive",
        "ℹ️ System Info",
        "⚔️ Model Comparison",
    ])


# ══════════════════════════════════════════════════════════════
#  TAB 1 — LIVE CAMERA
# ══════════════════════════════════════════════════════════════
with tab_live:
    c1,c2 = st.columns([1,2])
    with c1:
        cam_idx = st.selectbox("Camera",     [0,1,2,3],
                               format_func=lambda x:f"Camera {x}")
        res_sel = st.selectbox("Resolution", ["640×480","1280×720","1920×1080"])
        rw,rh   = map(int, res_sel.replace("×","x").split("x"))
        ca,cb   = st.columns(2)
        with ca:
            if st.button("▶ Start", width="stretch",
                         disabled=st.session_state.cam_running):
                st.session_state.cam_running   = True
                st.session_state.session_start = time.time()
                st.session_state.cam_history   = []
                st.rerun()
        with cb:
            if st.button("⏹ Stop", width="stretch",
                         disabled=not st.session_state.cam_running):
                st.session_state.cam_running = False
                st.rerun()

    with c2:
        if st.session_state.session_start:
            el = time.time()-st.session_state.session_start
            m,s = divmod(int(el),60)
            det_c = st.session_state.detector
            st.markdown(f"""
            <div class="panel"><div class="pt">SESSION INFO</div>
              <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;">
                <div><span style="color:var(--muted);font-size:.7rem;">Duration</span><br>
                  <span style="color:var(--blue);font-family:'DM Mono';font-size:1.05rem;">{m:02d}:{s:02d}</span></div>
                <div><span style="color:var(--muted);font-size:.7rem;">Status</span><br>
                  <span>{'🟢 Active' if st.session_state.cam_running else '🔴 Stopped'}</span></div>
                <div><span style="color:var(--muted);font-size:.7rem;">Engine</span><br>
                  <span style="color:var(--cyan);font-size:.8rem;">{det_c._yolo_mode.upper() if det_c else '—'}</span></div>
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.info("ℹ️ Press **▶ Start** to begin live analysis.")

    st.markdown("---")

    if st.session_state.cam_running:
        detector = get_det()
        frame_ph  = st.empty()
        metric_ph = st.empty()
        alert_ph  = st.empty()

        cap = cv2.VideoCapture(cam_idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,rw)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,rh)
        cap.set(cv2.CAP_PROP_FPS,30)

        if not cap.isOpened():
            st.error(f"❌ Camera {cam_idx} could not be opened!")
            st.session_state.cam_running=False
        else:
            fc=0
            while st.session_state.cam_running:
                ret,frame = cap.read()
                if not ret: break
                ann,res = detector.analyze_frame(frame)
                pinned = st.session_state.focus_pinned_id
                if pinned is not None:
                    for p in res.persons:
                        pid_p = p.track_id if p.track_id >= 0 else p.pid
                        if int(pid_p) == int(pinned):
                            x1p,y1p,x2p,y2p = p.bbox
                            cv2.rectangle(ann,(x1p-4,y1p-4),(x2p+4,y2p+4),(0,0,255),3)
                            cv2.putText(ann,f"FOCUS #{pinned}",
                                        (x1p,y1p-18),cv2.FONT_HERSHEY_DUPLEX,
                                        0.65,(0,0,255),2,cv2.LINE_AA)
                            break
                frame_ph.image(rgb(ann),channels="RGB",
                               width="stretch",caption="🔴 LIVE")
                with metric_ph.container():
                    render_metrics(res)
                with alert_ph.container():
                    render_alerts(res.alerts)
                if fc%20==0:
                    row = {"t":round(time.time()-st.session_state.session_start,1),
                           "total":res.total, "fps":res.fps}
                    row.update(res.by_class)
                    st.session_state.cam_history.append(row)
                    t_now = row["t"]
                    for p in res.persons:
                        pid = p.track_id if p.track_id >= 0 else p.pid
                        hist_key = int(pid)
                        if hist_key not in st.session_state.student_history:
                            st.session_state.student_history[hist_key] = []
                        st.session_state.student_history[hist_key].append(
                            (t_now, p.cls_name)
                        )
                    st.session_state.report_snapshots.append(
                        (t_now, dict(res.by_class))
                    )
                fc+=1; time.sleep(0.025)
        cap.release()
    else:
        st.markdown("""<div class="empty-box">
          <div style="font-size:2.5rem;opacity:.2;">📹</div>
          <div style="color:var(--dim);">Waiting for live camera</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TAB 2 — DEMO VIDEO
# ══════════════════════════════════════════════════════════════
with tab_vid:
    st.markdown('<div class="pt">🎬 VIDEO ANALYSIS</div>', unsafe_allow_html=True)

    if "last_video_result" in st.session_state and st.session_state.last_video_result:
        vr = st.session_state.last_video_result
        st.markdown("""
        <div style="background:#0a1a0a;border:1px solid #1a4a1a;border-radius:10px;
                    padding:14px 18px;margin-bottom:16px;">
          <span style="color:#00E5A0;font-weight:600;">✅ Last analysis result — persists until a new video is uploaded</span>
        </div>""", unsafe_allow_html=True)

        out_p = vr.get("out_path","")
        if out_p and Path(out_p).exists():
            st.markdown("### 🎬 Analyzed Video")
            with st.spinner("Video hazırlanıyor…"):
                vbytes = video_bytes_for_streamlit(out_p)
            if vbytes:
                st.video(vbytes)
            else:
                st.warning("Video oynatılamadı — lütfen indirerek izleyin.")
            with open(out_p,"rb") as vf:
                st.download_button(
                    "⬇️ Download Analyzed Video (MP4)",
                    vf, file_name=Path(out_p).name,
                    mime="video/mp4", width="stretch"
                )

        st.markdown("---")

        hist = vr.get("hist",[])
        if hist:
            import pandas as pd
            st.markdown("### 📊 Analysis Statistics")

            df = pd.DataFrame(hist)
            cls_cols = [c for c in df.columns if c not in ("frame","time","total")]

            summ_cols = st.columns(len(cls_cols)+1) if cls_cols else st.columns(2)
            summ_cols[0].metric("🎬 Processed Frames", vr.get("total_frames",0))
            for i,cc in enumerate(cls_cols):
                meta = CLASS_META.get(cc, DEFAULT_META)
                mx   = int(df[cc].max()) if cc in df else 0
                avg  = float(df[cc].mean()) if cc in df else 0
                summ_cols[i+1].metric(
                    f"{meta['emoji']} {meta['label']}",
                    f"max {mx}",
                    delta=f"avg {avg:.1f}",
                    delta_color="normal"
                )

            if cls_cols:
                st.markdown("**📈 Time Series**")
                st.line_chart(df.set_index("time")[cls_cols])

            st.markdown("**⏱️ Duration Summary**")
            total_rows = len(df)
            summary_rows = []
            for cc in cls_cols:
                if cc in df:
                    active_pct = (df[cc]>0).sum() / total_rows * 100
                    meta = CLASS_META.get(cc, DEFAULT_META)
                    summary_rows.append({
                        "Class":        f"{meta['emoji']} {meta['label']}",
                        "Active Time %": f"{active_pct:.1f}%",
                        "Max Persons":   int(df[cc].max()),
                        "Avg Persons":   f"{df[cc].mean():.1f}",
                    })
            if summary_rows:
                st.dataframe(
                    pd.DataFrame(summary_rows),
                    width="stretch",
                    hide_index=True
                )

        json_p = vr.get("json_path","")
        if json_p and Path(json_p).exists():
            with open(json_p,"rb") as jf:
                st.download_button(
                    "⬇️ Download JSON Report",
                    jf, file_name=Path(json_p).name,
                    mime="application/json"
                )

        st.markdown("---")
        if st.button("🗑️ Clear Result & Upload New Video"):
            st.session_state.last_video_result = None
            st.rerun()

    else:
        cu, cc_ = st.columns([3,2])
        with cu:
            vfile = st.file_uploader("Upload Video",
                                     type=["mp4","avi","mov","mkv","webm"])
        with cc_:
            skip  = st.slider("Frame Skip", 1, 8, 2, 1,
                               help="Process every Nth frame — lower=slower but more precise")
            prev_v = st.checkbox("Preview While Processing", value=True)

        if vfile:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(vfile.read()); tmp_path = tmp.name

            cap_i = cv2.VideoCapture(tmp_path)
            fps_v  = cap_i.get(cv2.CAP_PROP_FPS) or 25.0
            tot_v  = int(cap_i.get(cv2.CAP_PROP_FRAME_COUNT))
            wv     = int(cap_i.get(cv2.CAP_PROP_FRAME_WIDTH))
            hv     = int(cap_i.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap_i.release()

            c1,c2,c3,c4 = st.columns(4)
            c1.metric("🎞️ FPS",      f"{fps_v:.1f}")
            c2.metric("📐 Size",     f"{wv}×{hv}")
            c3.metric("🎬 Frames",   tot_v)
            c4.metric("⏱️ Duration", f"{tot_v/fps_v:.0f}s")

            if st.button("🚀 START ANALYSIS — AUTO SAVE", width="stretch"):
                ALERT_CLASSES_SET = {"sleeping","lookingtelephone","lookingaround"}
                detector = get_det()
                ts_str   = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = str(output_dir / f"video_{ts_str}.mp4")

                writer = make_video_writer(out_path, fps_v, wv, hv)

                cap   = cv2.VideoCapture(tmp_path)
                prog  = st.progress(0, "Starting…")
                fph   = st.empty()
                hist  = []; fi = 0; last_res = None
                t0    = time.time()
                vid_student_history: dict = {}
                vid_last_bbox: dict = {}
                vid_alert_snaps: dict = {}
                _last_snap_t: dict = {}
                SNAP_MIN_INTERVAL = 5.0

                while True:
                    ret, frame = cap.read()
                    if not ret: break

                    if fi % skip == 0:
                        ann, res = detector.analyze_frame(frame)
                        last_res = res
                    else:
                        ann = frame
                        res = last_res

                    writer.write(ann)

                    step = max(1, tot_v // 200)
                    if fi % step == 0:
                        pct = fi / max(tot_v, 1)
                        elapsed = time.time() - t0
                        eta = (elapsed / max(fi,1)) * (tot_v - fi)
                        prog.progress(
                            pct,
                            f"Processing {pct*100:.1f}%  •  {fi}/{tot_v} frames"
                            f"  •  FPS:{res.fps if res else 0:.0f}"
                            f"  •  ETA:{eta:.0f}s"
                        )
                        if prev_v and fi % (step*2) == 0:
                            fph.image(rgb(ann), channels="RGB",
                                      width="stretch",
                                      caption=f"Processing… {pct*100:.1f}%")

                    if res and fi % 10 == 0:
                        t_sn = round(fi / fps_v, 2)
                        row = {"frame": fi, "time": t_sn, "total": res.total}
                        row.update(res.by_class)
                        hist.append(row)
                        for p in res.persons:
                            pid_v = p.track_id if p.track_id >= 0 else p.pid
                            key_v = int(pid_v)
                            if key_v not in vid_student_history:
                                vid_student_history[key_v] = []
                            vid_student_history[key_v].append((t_sn, p.cls_name))
                            bx1,by1,bx2,by2 = p.bbox
                            vid_last_bbox[key_v] = ((bx1+bx2)/2.0, (by1+by2)/2.0)

                            if p.cls_name in ALERT_CLASSES_SET:
                                snap_key = (key_v, p.cls_name)
                                last_t   = _last_snap_t.get(snap_key, -999)
                                if t_sn - last_t >= SNAP_MIN_INTERVAL:
                                    _last_snap_t[snap_key] = t_sn
                                    snap_frame = frame.copy()
                                    for other in res.persons:
                                        if other.track_id == p.track_id: continue
                                        ox1,oy1,ox2,oy2 = other.bbox
                                        ox1,oy1 = max(0,ox1),max(0,oy1)
                                        ox2,oy2 = (min(snap_frame.shape[1],ox2),
                                                   min(snap_frame.shape[0],oy2))
                                        if ox2>ox1 and oy2>oy1:
                                            roi = snap_frame[oy1:oy2,ox1:ox2]
                                            blurred = cv2.GaussianBlur(roi,(51,51),0)
                                            snap_frame[oy1:oy2,ox1:ox2] = blurred
                                    sx1,sy1,sx2,sy2 = p.bbox
                                    meta_p = CLASS_META.get(p.cls_name, DEFAULT_META)
                                    col_p  = meta_p["color"]
                                    cv_lbl = meta_p["cv_label"]
                                    cv2.rectangle(snap_frame,(sx1,sy1),(sx2,sy2), col_p, 2)
                                    tag_p = f"S{key_v} {cv_lbl}"
                                    (tw,th),_ = cv2.getTextSize(tag_p, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                                    cv2.rectangle(snap_frame,(sx1, sy1-th-8),(sx1+tw+8, sy1), col_p, -1)
                                    cv2.putText(snap_frame, tag_p,(sx1+4, sy1-4),
                                                cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)
                                    cv2.putText(snap_frame, f"{t_sn:.1f}s",
                                                (10, snap_frame.shape[0]-10),
                                                cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1,cv2.LINE_AA)
                                    snap_fn = (output_dir /
                                               f"snap_{ts_str}_s{key_v}"
                                               f"_{p.cls_name}_{int(t_sn)}s.jpg")
                                    cv2.imwrite(str(snap_fn), snap_frame)
                                    if key_v not in vid_alert_snaps:
                                        vid_alert_snaps[key_v] = {}
                                    if p.cls_name not in vid_alert_snaps[key_v]:
                                        vid_alert_snaps[key_v][p.cls_name] = []
                                    vid_alert_snaps[key_v][p.cls_name].append({
                                        "t": t_sn,
                                        "img_path": str(snap_fn),
                                    })

                    fi += 1

                cap.release()
                writer.release()

                prog.progress(1.0, "✅ Complete! Preparing results…")
                fph.empty()

                json_path = str(output_dir / f"video_stats_{ts_str}.json")
                with open(json_path, "w", encoding="utf-8") as jf:
                    json.dump({
                        "output_video":    out_path,
                        "processed_at":    ts_str,
                        "total_frames":    fi,
                        "video_info":      {"fps":fps_v,"width":wv,"height":hv},
                        "timeline":        hist,
                        "student_history": {
                            str(k): v for k,v in vid_student_history.items()
                        },
                    }, jf, indent=2, ensure_ascii=False)

                st.session_state.last_video_result = {
                    "out_path":        out_path,
                    "json_path":       json_path,
                    "hist":            hist,
                    "total_frames":    fi,
                    "ts":              ts_str,
                    "student_history": vid_student_history,
                    "last_bbox":       vid_last_bbox,
                    "alert_snaps":     vid_alert_snaps,
                    "fps":             fps_v,
                }

                try: os.unlink(tmp_path)
                except: pass

                st.rerun()

        else:
            st.markdown("""<div class="empty-box">
              <div style="font-size:2.2rem;opacity:.2;">🎬</div>
              <div style="color:var(--dim);">Upload a video file</div>
              <div style="color:var(--dim);font-size:.75rem;">MP4 · AVI · MOV · MKV</div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TAB 4 — REPORT & STUDENT TRACKING
# ══════════════════════════════════════════════════════════════
with tab_report:
    import pandas as pd
    from collections import Counter
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.gridspec as gridspec

    FOCUS_CLASSES = {"lookingboard","lookingcomputer","reading","raising_hand"}
    ALERT_CLASSES = {"sleeping","lookingtelephone","lookingaround"}

    CLS_COLORS = {
        "sleeping":        "#FF3B5C",
        "lookingtelephone":"#FF7A30",
        "lookingaround":   "#FFB800",
        "lookingboard":    "#00E5A0",
        "lookingcomputer": "#00D4FF",
        "reading":         "#2F8EFF",
        "raising_hand":    "#C060FF",
        "stand":           "#8899BB",
    }

    def focus_score(records):
        if not records: return 0.0
        return round(sum(1 for _,c in records if c in FOCUS_CLASSES)/len(records)*100, 1)

    def dominant_class(records):
        if not records: return "—"
        return Counter(c for _,c in records).most_common(1)[0][0]

    def make_donut(cnt_map, title="", center_label=None):
        labels, sizes, colors = [], [], []
        for cn, n in cnt_map.most_common():
            meta = CLASS_META.get(cn, DEFAULT_META)
            labels.append(meta['label'])
            sizes.append(n)
            colors.append(CLS_COLORS.get(cn, "#8899BB"))
        if not sizes:
            return None
        fig, ax = plt.subplots(figsize=(4.8, 4.8), facecolor="#06080F")
        ax.set_facecolor("#06080F")
        total = sum(sizes)
        wedges, texts = ax.pie(
            sizes, labels=None, colors=colors,
            startangle=90,
            wedgeprops=dict(linewidth=2.5, edgecolor="#06080F", width=0.42),
            pctdistance=0.82,
        )
        for w in wedges:
            w.set_linewidth(2.5)
        ax.text(0, 0.08, str(total), ha="center", va="center",
                color="white", fontsize=22, fontweight="bold",
                fontfamily="monospace")
        ax.text(0, -0.25, "observations", ha="center", va="center",
                color="#5A6A88", fontsize=8)
        legend_labels = [f"{l}  {n}" for l, n in zip(labels, sizes)]
        ax.legend(wedges, legend_labels, loc="lower center",
                  bbox_to_anchor=(0.5, -0.22), ncol=2,
                  fontsize=7.5, framealpha=0, labelcolor="white",
                  handlelength=1.2, handleheight=0.8)
        if title:
            ax.set_title(title, color="white", fontsize=10, pad=12, fontweight="600")
        plt.tight_layout(pad=1.5)
        return fig

    def make_donut_class(cls_cols, df_main):
        cnt_map: Counter = Counter()
        for cn in cls_cols:
            if cn in df_main.columns:
                cnt_map[cn] = int(df_main[cn].sum())
        cnt_map = Counter({k: v for k, v in cnt_map.items() if v > 0})
        return make_donut(cnt_map, title="Class-Wide Distribution")

    def make_radar(cls_cols, df_main):
        cats = []
        vals = []
        for cn in cls_cols:
            if cn in df_main.columns:
                meta = CLASS_META.get(cn, DEFAULT_META)
                cats.append(meta["cv_label"])
                vals.append(round(float(df_main[cn].mean()), 2))
        if len(cats) < 3:
            return None
        N = len(cats)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        vals_r = vals + vals[:1]

        fig, ax = plt.subplots(figsize=(4.8, 4.8), subplot_kw=dict(polar=True),
                               facecolor="#06080F")
        ax.set_facecolor("#0C1018")
        ax.plot(angles, vals_r, color="#2F8EFF", linewidth=2, linestyle="solid")
        ax.fill(angles, vals_r, color="#2F8EFF", alpha=0.18)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(cats, color="white", size=7.5)
        ax.tick_params(colors="#5A6A88")
        ax.spines["polar"].set_color("#1A2540")
        ax.set_facecolor("#0C1018")
        ax.yaxis.set_tick_params(labelcolor="#5A6A88", labelsize=6)
        ax.grid(color="#1A2540", linewidth=0.7)
        ax.set_title("Radar — Avg. Persons", color="white", fontsize=9, pad=14)
        plt.tight_layout()
        return fig

    def make_class_bar(cls_cols, df_main):
        avg_vals, colors_bar, labels_bar = [], [], []
        for cn in cls_cols:
            if cn not in df_main.columns: continue
            meta = CLASS_META.get(cn, DEFAULT_META)
            avg_vals.append(round(df_main[cn].mean(), 2))
            colors_bar.append(CLS_COLORS.get(cn, "#8899BB"))
            labels_bar.append(meta["label"])
        if not avg_vals: return None
        order = sorted(range(len(avg_vals)), key=lambda i: avg_vals[i])
        fig, ax = plt.subplots(figsize=(6, max(3, len(avg_vals)*0.65)),
                               facecolor="#06080F")
        ax.set_facecolor("#0C1018")
        bars = ax.barh(
            [labels_bar[i] for i in order],
            [avg_vals[i]   for i in order],
            color=[colors_bar[i] for i in order],
            edgecolor="#06080F", linewidth=0.5,
            height=0.6
        )
        ax.bar_label(bars, fmt="%.2f", color="white", fontsize=8.5, padding=5)
        ax.tick_params(colors="white", labelsize=8)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Average number of persons", color="#5A6A88", fontsize=8)
        ax.set_facecolor("#0C1018")
        plt.tight_layout()
        return fig

    def make_timeline(recs, sid):
        if not recs: return None
        times = [r[0] for r in recs]
        clss  = [r[1] for r in recs]
        t_min, t_max = times[0], times[-1]

        fig, ax = plt.subplots(figsize=(10, 1.4), facecolor="#06080F")
        ax.set_facecolor("#0C1018")
        ax.set_xlim(t_min, t_max)
        ax.set_ylim(0, 1)
        ax.axis("off")
        for t, cls in zip(times, clss):
            col = CLS_COLORS.get(cls, "#8899BB")
            ax.axvline(t, color=col, linewidth=2.5, alpha=0.9)
        seen = list(dict.fromkeys(clss))
        patches = [mpatches.Patch(color=CLS_COLORS.get(c, "#8899BB"),
                                  label=CLASS_META.get(c, DEFAULT_META)["label"])
                   for c in seen]
        ax.legend(handles=patches, loc="upper center",
                  bbox_to_anchor=(0.5, -0.5), ncol=4,
                  fontsize=7, framealpha=0, labelcolor="white")
        ax.set_title(f"Student #{sid} — Behavior Timeline",
                     color="white", fontsize=9, pad=4)
        plt.tight_layout()
        return fig

    def make_focus_bar(df_sum):
        ids    = list(df_sum["Student"])
        scores = list(df_sum["_fs"])
        colors = ["#00E5A0" if s>=65 else ("#FFB800" if s>=35 else "#FF3B5C")
                  for s in scores]
        fig, ax = plt.subplots(figsize=(max(6, len(ids)*0.7), 3.5),
                               facecolor="#06080F")
        ax.set_facecolor("#0C1018")
        bars = ax.bar(ids, scores, color=colors, edgecolor="#06080F",
                      linewidth=0.5, width=0.65)
        ax.bar_label(bars, fmt="%d%%", color="white", fontsize=8, padding=3)
        ax.set_ylim(0, 110)
        ax.axhline(65, color="#00E5A0", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.axhline(35, color="#FFB800", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.tick_params(colors="white", labelsize=8)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Student ID", color="#5A6A88", fontsize=8)
        ax.set_ylabel("Focus %", color="#5A6A88", fontsize=8)
        ax.set_title("Focus Score Ranking", color="white", fontsize=9)
        plt.tight_layout()
        return fig

    def make_class_focus_pie(valid_hist):
        focus_n = alert_n = neutral_n = 0
        for recs in valid_hist.values():
            for _, c in recs:
                if c in FOCUS_CLASSES:   focus_n   += 1
                elif c in ALERT_CLASSES: alert_n   += 1
                else:                    neutral_n += 1
        total = focus_n + alert_n + neutral_n
        if total == 0:
            return None

        labels  = ["Focused", "Distracted", "Neutral"]
        sizes   = [focus_n, alert_n, neutral_n]
        colors  = ["#00E5A0", "#FF3B5C", "#FFB800"]
        explode = [0.04, 0.04, 0.02]

        valid = [(l, s, c, e) for l, s, c, e in zip(labels, sizes, colors, explode) if s > 0]
        if not valid:
            return None
        labels_, sizes_, colors_, explode_ = zip(*valid)

        fig, ax = plt.subplots(figsize=(5.4, 5.4), facecolor="#06080F")
        ax.set_facecolor("#06080F")

        wedges, texts, autotexts = ax.pie(
            sizes_,
            labels=None,
            colors=colors_,
            explode=explode_,
            autopct=lambda p: f"{p:.1f}%" if p > 2 else "",
            pctdistance=0.72,
            startangle=90,
            wedgeprops=dict(linewidth=3, edgecolor="#06080F", width=0.52),
        )
        for at in autotexts:
            at.set_color("white"); at.set_fontsize(11); at.set_fontweight("bold")

        ax.text(0,  0.12, str(total),  ha="center", va="center",
                color="white", fontsize=24, fontweight="bold", fontfamily="monospace")
        ax.text(0, -0.18, "total\nobservations", ha="center", va="center",
                color="#5A6A88", fontsize=7.5, linespacing=1.5)

        legend_labels = [
            f"{l}  —  {n:,} obs  ({n/total*100:.1f}%)"
            for l, n in zip(labels_, sizes_)
        ]
        ax.legend(wedges, legend_labels,
                  loc="lower center", bbox_to_anchor=(0.5, -0.20),
                  ncol=1, fontsize=8.5, framealpha=0, labelcolor="white",
                  handlelength=1.5, handleheight=1.0)
        ax.set_title("Class Focus Map", color="white",
                     fontsize=11, pad=14, fontweight="700")
        plt.tight_layout(pad=2.0)
        return fig

    def make_student_duration_heatmap(valid_hist):
        if not valid_hist:
            return None

        all_cls_ordered = ["lookingboard","lookingcomputer","reading","raising_hand",
                           "lookingaround","lookingtelephone","sleeping","stand"]
        present_cls = [cn for cn in all_cls_ordered
                       if any(c == cn for recs in valid_hist.values() for _, c in recs)]
        if not present_cls:
            return None

        ids = sorted(valid_hist.keys())
        n_students, n_cls = len(ids), len(present_cls)

        mat = np.zeros((n_students, n_cls), dtype=float)
        durations = []
        for i, sid in enumerate(ids):
            recs = valid_hist[sid]
            cnt  = Counter(c for _, c in recs)
            total_rec = max(len(recs), 1)
            for j, cn in enumerate(present_cls):
                mat[i, j] = cnt.get(cn, 0) / total_rec * 100
            span = round(recs[-1][0] - recs[0][0], 1) if len(recs) > 1 else 0
            durations.append(span)

        cls_labels     = [CLASS_META.get(cn, DEFAULT_META)["label"] for cn in present_cls]
        student_labels = [f"Std. {i+1}" for i in range(n_students)]

        fig_w = max(9, n_cls * 1.15 + 3.0)
        fig_h = max(4, n_students * 0.60 + 2.0)
        fig, (ax_heat, ax_bar) = plt.subplots(
            1, 2,
            figsize=(fig_w, fig_h),
            gridspec_kw={"width_ratios": [n_cls, 1.8], "wspace": 0.06},
            facecolor="#06080F"
        )

        from matplotlib.colors import LinearSegmentedColormap
        cmap_main = LinearSegmentedColormap.from_list(
            "main", ["#0C1018", "#1A3060", "#2F8EFF", "#00E5A0"], N=256)

        ax_heat.set_facecolor("#0C1018")
        ax_heat.imshow(mat, aspect="auto", cmap=cmap_main, vmin=0, vmax=100,
                       interpolation="nearest")

        for i in range(n_students):
            for j in range(n_cls):
                v = mat[i, j]
                if v >= 5:
                    ax_heat.text(j, i, f"{v:.0f}%", ha="center", va="center",
                                 color="white" if v < 65 else "#06080F",
                                 fontsize=7.5, fontweight="bold")

        for j, cn in enumerate(present_cls):
            bc = ("#00E5A0" if cn in FOCUS_CLASSES
                  else ("#FF3B5C" if cn in ALERT_CLASSES else "#5A6A88"))
            ax_heat.add_patch(plt.Rectangle(
                (j - 0.5, -0.5), 1.0, 0.18,
                color=bc, transform=ax_heat.transData, clip_on=False, zorder=5
            ))

        ax_heat.set_xticks(range(n_cls))
        ax_heat.set_xticklabels(cls_labels, color="white", fontsize=7.5, linespacing=1.3)
        ax_heat.set_yticks(range(n_students))
        ax_heat.set_yticklabels(student_labels, color="#8899BB", fontsize=8.5)
        ax_heat.tick_params(axis="x", length=0, pad=8)
        ax_heat.tick_params(axis="y", length=0)
        ax_heat.spines[:].set_visible(False)

        ax_bar.set_facecolor("#0C1018")
        max_dur = max(durations) if max(durations) > 0 else 1
        bar_colors = ["#00E5A0" if focus_score(valid_hist[sid]) >= 65
                      else ("#FFB800" if focus_score(valid_hist[sid]) >= 35 else "#FF3B5C")
                      for sid in ids]
        bars = ax_bar.barh(range(n_students), durations,
                           color=bar_colors, edgecolor="#06080F",
                           linewidth=0.5, height=0.55)
        for i, (bar, dur) in enumerate(zip(bars, durations)):
            ax_bar.text(dur + max_dur * 0.04, i, f"{dur:.0f}s",
                        va="center", ha="left", color="white", fontsize=7.5)
        ax_bar.set_xlim(0, max_dur * 1.35)
        ax_bar.set_ylim(-0.5, n_students - 0.5)
        ax_bar.set_yticks([])
        ax_bar.set_xlabel("Total duration (s)", color="#5A6A88", fontsize=7.5)
        ax_bar.tick_params(colors="#5A6A88", labelsize=7)
        ax_bar.spines[:].set_visible(False)
        ax_bar.set_title("Duration", color="white", fontsize=8, pad=6)

        fig.suptitle("Student Behavior & Duration Map",
                     color="white", fontsize=11, fontweight="700", y=1.02)
        plt.tight_layout()
        return fig

    # ── Data source ──────────────────────────────────────────
    snap         = st.session_state.report_snapshots
    s_hist_raw   = st.session_state.student_history
    vr           = st.session_state.last_video_result or {}
    video_hist   = vr.get("hist", [])
    vid_hist_raw = vr.get("student_history", {})
    alert_snaps  = vr.get("alert_snaps", {})

    has_live  = bool(snap)
    has_video = bool(video_hist)

    if not has_live and not has_video:
        st.info("📭 No data yet — run live camera or video analysis first.")
    else:
        src_opts = []
        if has_live:  src_opts.append("🔴 Live Session")
        if has_video: src_opts.append("🎬 Last Video Analysis")
        data_src = st.radio("Data Source", src_opts, horizontal=True)
        is_live  = "Live" in data_src

        if is_live:
            df_main  = pd.DataFrame([{"time":t,**bc} for t,bc in snap]).fillna(0)
            raw_hist = s_hist_raw
            a_snaps  = {}
        else:
            df_main  = pd.DataFrame(video_hist).fillna(0)
            raw_hist = vid_hist_raw
            a_snaps  = alert_snaps

        cls_cols   = [c for c in df_main.columns
                      if c not in ("frame","time","t","total","fps")]
        _total_obs = max((len(v) for v in raw_hist.values()), default=1)
        _min_obs   = max(5, int(_total_obs * 0.03))
        valid_hist = {k: v for k, v in raw_hist.items() if len(v) >= _min_obs}
        ghost_hist = {k: v for k, v in raw_hist.items() if len(v) < _min_obs}

        if ghost_hist and valid_hist:
            bbox_map = vr.get("last_bbox", {})

            def _bbox_dist(a_id, b_id):
                a = bbox_map.get(a_id)
                b = bbox_map.get(b_id)
                if a is None or b is None:
                    return float("inf")
                return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

            valid_keys = list(valid_hist.keys())
            for gk, gv in ghost_hist.items():
                if valid_keys:
                    best = min(valid_keys, key=lambda vk: _bbox_dist(gk, vk))
                    valid_hist[best] = valid_hist[best] + gv
                    valid_hist[best].sort(key=lambda x: x[0])

        st.caption(f"🔍 {len(raw_hist)} track IDs → **{len(valid_hist)}** valid students "
                   f"({len(ghost_hist)} ghosts merged to nearest person)" if ghost_hist
                   else f"🔍 {len(raw_hist)} track IDs → **{len(valid_hist)}** valid students")

        # ════════════════════════════════════════
        #  SECTION 1 — CLASS OVERVIEW
        # ════════════════════════════════════════
        st.markdown("---")
        st.markdown("## 📈 Class Overview")

        if cls_cols:
            tcol = "time" if "time" in df_main.columns else "t"

            col_donut, col_radar, col_bar = st.columns([1.2, 1.2, 1.6])

            with col_donut:
                st.markdown("**🍩 Distribution (Donut)**")
                fig_d = make_donut_class(cls_cols, df_main)
                if fig_d:
                    st.pyplot(fig_d, width="stretch")
                    plt.close(fig_d)

            with col_radar:
                st.markdown("**🕸️ Radar**")
                fig_r = make_radar(cls_cols, df_main)
                if fig_r:
                    st.pyplot(fig_r, width="stretch")
                    plt.close(fig_r)

            with col_bar:
                st.markdown("**📊 Average Persons**")
                fig_bar = make_class_bar(cls_cols, df_main)
                if fig_bar:
                    st.pyplot(fig_bar, width="stretch")
                    plt.close(fig_bar)

            st.markdown("**📉 Time Series (person count)**")
            st.line_chart(df_main.set_index(tcol)[cls_cols], width="stretch")

            with st.expander("📋 Detail Table"):
                act_rows = []
                for cn in cls_cols:
                    if cn not in df_main.columns: continue
                    meta = CLASS_META.get(cn, DEFAULT_META)
                    pct  = round((df_main[cn]>0).sum()/max(len(df_main),1)*100, 1)
                    act_rows.append({
                        "Behavior":    meta["emoji"]+" "+meta["label"],
                        "Avg Persons": round(df_main[cn].mean(),2),
                        "Max":         int(df_main[cn].max()),
                        "Active %":    pct,
                        "Type":        "📍 Focus" if cn in FOCUS_CLASSES
                                       else ("⚠️ Alert" if cn in ALERT_CLASSES else "○ Neutral"),
                    })
                st.dataframe(pd.DataFrame(act_rows).sort_values("Avg Persons",ascending=False),
                             width="stretch", hide_index=True)

        # ════════════════════════════════════════
        #  SECTION 2 — STUDENT ANALYSIS
        # ════════════════════════════════════════
        st.markdown("---")
        st.markdown("## 👤 Student Analysis")

        if not valid_hist:
            st.warning("⚠️ No valid student data (tracking must be enabled).")
        else:
            all_ids = sorted(valid_hist.keys())

            summary = []
            for sid in all_ids:
                recs = valid_hist[sid]
                fs   = focus_score(recs)
                dom  = dominant_class(recs)
                dm   = CLASS_META.get(dom, DEFAULT_META)
                summary.append({
                    "Student":     f"#{sid}",
                    "Focus":       f"{'🟢' if fs>=65 else '🟡' if fs>=35 else '🔴'} {fs}%",
                    "_fs":         fs,
                    "Dominant":    dm["emoji"]+" "+dm["label"],
                    "⚠️ Alerts":   sum(1 for _,c in recs if c in ALERT_CLASSES),
                    "✅ Focus":    sum(1 for _,c in recs if c in FOCUS_CLASSES),
                    "Observations":len(recs),
                    "Duration (s)":round(recs[-1][0]-recs[0][0],1) if len(recs)>1 else 0,
                })
            df_sum = pd.DataFrame(summary).sort_values("_fs", ascending=False)

            st.markdown("**🎯 Focus Score Ranking**")
            fig_fb = make_focus_bar(df_sum)
            if fig_fb:
                st.pyplot(fig_fb, width="stretch")
                plt.close(fig_fb)

            st.dataframe(df_sum.drop(columns=["_fs"]),
                         width="stretch", hide_index=True)

            st.markdown("---")
            st.markdown("### 🗺️ Class Focus & Behavior Map")

            col_focuspie, col_heatinfo = st.columns([1, 2])

            with col_focuspie:
                st.markdown(
                    '<div style="background:var(--bg2);border:1px solid var(--border2);'
                    'border-radius:10px;padding:14px 16px;">'
                    '<div style="color:#5A6A88;font-size:.66rem;text-transform:uppercase;'
                    'letter-spacing:1.3px;font-weight:600;margin-bottom:8px;">'
                    '🎯 WHOLE CLASS — FOCUS DISTRIBUTION</div>'
                    '<div style="color:#8899BB;font-size:.75rem;line-height:1.6;">'
                    'Student identities hidden;<br>'
                    'all observations shown in aggregate.<br>'
                    '<span style="color:#00E5A0;">●</span> Focused &nbsp;'
                    '<span style="color:#FF3B5C;">●</span> Distracted &nbsp;'
                    '<span style="color:#FFB800;">●</span> Neutral'
                    '</div></div>',
                    unsafe_allow_html=True
                )
                st.markdown("")
                fig_pie = make_class_focus_pie(valid_hist)
                if fig_pie:
                    st.pyplot(fig_pie, width="stretch")
                    plt.close(fig_pie)
                else:
                    st.info("Not enough data for pie chart.")

            with col_heatinfo:
                total_obs_all = sum(len(v) for v in valid_hist.values())
                focus_obs_all = sum(1 for v in valid_hist.values() for _, c in v if c in FOCUS_CLASSES)
                alert_obs_all = sum(1 for v in valid_hist.values() for _, c in v if c in ALERT_CLASSES)
                focus_pct_all = round(focus_obs_all / max(total_obs_all, 1) * 100, 1)
                alert_pct_all = round(alert_obs_all / max(total_obs_all, 1) * 100, 1)
                avg_dur_all   = round(
                    sum(
                        (v[-1][0] - v[0][0]) for v in valid_hist.values() if len(v) > 1
                    ) / max(sum(1 for v in valid_hist.values() if len(v) > 1), 1),
                    1
                )
                st.markdown(f"""
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px;">
                  <div style="background:rgba(0,229,160,.08);border:1px solid rgba(0,229,160,.25);
                       border-radius:9px;padding:12px 14px;">
                    <div style="color:#5A6A88;font-size:.63rem;text-transform:uppercase;
                         letter-spacing:1.2px;">Avg. Focus Rate</div>
                    <div style="color:#00E5A0;font-size:1.7rem;font-weight:700;
                         font-family:'DM Mono',monospace;">{focus_pct_all}%</div>
                  </div>
                  <div style="background:rgba(255,59,92,.08);border:1px solid rgba(255,59,92,.25);
                       border-radius:9px;padding:12px 14px;">
                    <div style="color:#5A6A88;font-size:.63rem;text-transform:uppercase;
                         letter-spacing:1.2px;">Alert Rate</div>
                    <div style="color:#FF3B5C;font-size:1.7rem;font-weight:700;
                         font-family:'DM Mono',monospace;">{alert_pct_all}%</div>
                  </div>
                  <div style="background:rgba(47,142,255,.08);border:1px solid rgba(47,142,255,.25);
                       border-radius:9px;padding:12px 14px;">
                    <div style="color:#5A6A88;font-size:.63rem;text-transform:uppercase;
                         letter-spacing:1.2px;">Students Tracked</div>
                    <div style="color:#2F8EFF;font-size:1.7rem;font-weight:700;
                         font-family:'DM Mono',monospace;">{len(valid_hist)}</div>
                  </div>
                  <div style="background:rgba(0,212,255,.08);border:1px solid rgba(0,212,255,.25);
                       border-radius:9px;padding:12px 14px;">
                    <div style="color:#5A6A88;font-size:.63rem;text-transform:uppercase;
                         letter-spacing:1.2px;">Avg. Duration</div>
                    <div style="color:#00D4FF;font-size:1.7rem;font-weight:700;
                         font-family:'DM Mono',monospace;">{avg_dur_all}s</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("**🌡️ Behavior & Duration Heatmap** *(anonymous student ranking)*")
            fig_heat = make_student_duration_heatmap(valid_hist)
            if fig_heat:
                st.pyplot(fig_heat, width="stretch")
                plt.close(fig_heat)
            else:
                st.info("Not enough student/behavior data for heatmap.")

            # ── Individual student detail ────────────────────
            st.markdown("---")
            st.markdown("### 🔍 Student Detail")

            def fmt_id(sid):
                recs = valid_hist[sid]
                fs   = focus_score(recs)
                dom  = dominant_class(recs)
                dm   = CLASS_META.get(dom, DEFAULT_META)
                icon = "🟢" if fs>=65 else ("🟡" if fs>=35 else "🔴")
                has_snap = bool(a_snaps.get(sid))
                snap_icon = " 📸" if has_snap else ""
                return f"#{sid}  {icon} {fs}%  —  {dm['emoji']} {dm['label']}  ({len(recs)} obs){snap_icon}"

            sel_id = st.selectbox("Select student:", options=all_ids,
                                  format_func=fmt_id, key="report_sel_id")

            if is_live:
                pa, pb = st.columns([1,2])
                with pa:
                    if st.button("📌 Focus on Camera", width="stretch"):
                        st.session_state.focus_pinned_id = sel_id
                        st.success(f"✅ #{sel_id} pinned")
                with pb:
                    if st.session_state.focus_pinned_id is not None:
                        st.info(f"📌 Focused on: #{st.session_state.focus_pinned_id}")
                        if st.button("❌ Remove Focus"):
                            st.session_state.focus_pinned_id = None
                            st.rerun()

            recs      = valid_hist[sel_id]
            fs        = focus_score(recs)
            dom       = dominant_class(recs)
            dmeta     = CLASS_META.get(dom, DEFAULT_META)
            total_obs = len(recs)
            alert_cnt = sum(1 for _,c in recs if c in ALERT_CLASSES)
            focus_cnt = sum(1 for _,c in recs if c in FOCUS_CLASSES)
            span      = round(recs[-1][0]-recs[0][0],1) if len(recs)>1 else 0
            fs_lbl    = "High Focus 🟢" if fs>=65 else ("Medium Focus 🟡" if fs>=35 else "Low Focus 🔴")

            st.markdown(f"#### Student #{sel_id} — {fs_lbl}")
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("🎯 Focus",    f"{fs}%")
            m2.metric("💡 Dominant", dmeta["emoji"]+" "+dmeta["label"])
            m3.metric("⚠️ Alerts",   str(alert_cnt))
            m4.metric("⏱️ Duration", f"{span}s")
            st.progress(int(fs), text=f"Focus rate: {fs}%")

            st.markdown("---")

            col_pie, col_tbl = st.columns([1, 2])
            cnt_map = Counter(c for _,c in recs)

            with col_pie:
                st.markdown("**🍩 Behavior Donut**")
                fig_pie = make_donut(cnt_map, f"#{sel_id}")
                if fig_pie:
                    st.pyplot(fig_pie, width="stretch")
                    plt.close(fig_pie)

            with col_tbl:
                st.markdown("**📊 Behavior Distribution**")
                dav_rows = []
                for cn, n in cnt_map.most_common():
                    meta = CLASS_META.get(cn, DEFAULT_META)
                    dav_rows.append({
                        "Behavior":    meta["emoji"]+" "+meta["label"],
                        "Observations":n,
                        "%":           round(n/total_obs*100,1),
                        "Type":        "📍 Focus" if cn in FOCUS_CLASSES
                                       else ("⚠️ Alert" if cn in ALERT_CLASSES else "○ Neutral"),
                    })
                st.dataframe(pd.DataFrame(dav_rows),
                             width="stretch", hide_index=True)

            st.markdown("**⏱️ Behavior Timeline**")
            fig_tl = make_timeline(recs, sel_id)
            if fig_tl:
                st.pyplot(fig_tl, width="stretch")
                plt.close(fig_tl)

            with st.expander("📋 All Time Records"):
                df_stu = pd.DataFrame(recs, columns=["Time (s)","_cls"])
                df_stu["Behavior"] = df_stu["_cls"].apply(
                    lambda c: CLASS_META.get(c,DEFAULT_META)["emoji"]
                              +" "+CLASS_META.get(c,DEFAULT_META)["label"])
                df_stu["Status"] = df_stu["_cls"].apply(
                    lambda c: "⚠️ Alert" if c in ALERT_CLASSES
                              else ("✅ Focus" if c in FOCUS_CLASSES else "○ Neutral"))
                st.dataframe(df_stu[["Time (s)","Behavior","Status"]],
                             width="stretch", hide_index=True, height=280)

            # ════════════════════════════════════════
            #  SNAPSHOT GALLERY
            # ════════════════════════════════════════
            snaps_for_sel = a_snaps.get(sel_id, {})
            if snaps_for_sel:
                st.markdown("---")
                st.markdown(f"### 📸 Student #{sel_id} — Alert Frames")

                total_snaps = sum(len(v) for v in snaps_for_sel.values())
                snap_meta_html = "".join(
                    f'<span style="background:{CLS_COLORS.get(c,"#8899BB")}22;'
                    f'border:1px solid {CLS_COLORS.get(c,"#8899BB")}55;'
                    f'border-radius:6px;padding:3px 10px;margin:2px;'
                    f'font-size:.75rem;color:{CLS_COLORS.get(c,"#8899BB")};">'
                    f'{CLASS_META.get(c,DEFAULT_META)["emoji"]} '
                    f'{CLASS_META.get(c,DEFAULT_META)["label"]} '
                    f'({len(snaps_for_sel[c])})</span>'
                    for c in snaps_for_sel
                )
                st.markdown(
                    f'<div style="margin-bottom:10px;">'
                    f'<span style="color:#5A6A88;font-size:.78rem;">Total {total_snaps} moments • '
                    f'Other students blurred • </span>'
                    f'{snap_meta_html}</div>',
                    unsafe_allow_html=True
                )

                cls_tabs = list(snaps_for_sel.keys())
                cls_tab_labels = [
                    f"{CLASS_META.get(c,DEFAULT_META)['emoji']} "
                    f"{CLASS_META.get(c,DEFAULT_META)['label']} "
                    f"({len(snaps_for_sel[c])})"
                    for c in cls_tabs
                ]

                if len(cls_tabs) > 1:
                    tab_objs = st.tabs(cls_tab_labels)
                else:
                    tab_objs = [st.container()]

                for tab_obj, cls_name in zip(tab_objs, cls_tabs):
                    with tab_obj:
                        snap_list   = snaps_for_sel[cls_name]
                        valid_snaps = [s for s in snap_list
                                       if Path(s["img_path"]).exists()]
                        if not valid_snaps:
                            st.info("No images found.")
                            continue

                        meta_c = CLASS_META.get(cls_name, DEFAULT_META)
                        clr_c  = CLS_COLORS.get(cls_name, "#8899BB")
                        st.markdown(
                            f'<div style="background:{clr_c}15;border-left:3px solid {clr_c};'
                            f'border-radius:0 6px 6px 0;padding:6px 12px;margin-bottom:10px;'
                            f'font-size:.8rem;color:{clr_c};">'
                            f'{meta_c["emoji"]} {meta_c["label"]} — '
                            f'{len(valid_snaps)} frames captured</div>',
                            unsafe_allow_html=True
                        )

                        COLS = 3
                        show_n = min(len(valid_snaps), 15)
                        for row_i in range(0, show_n, COLS):
                            row_s    = valid_snaps[row_i:row_i+COLS]
                            img_cols = st.columns(COLS)
                            for ci, snap_item in enumerate(row_s):
                                img_data = cv2.imread(snap_item["img_path"])
                                if img_data is not None:
                                    t_val = snap_item["t"]
                                    m_s, s_s = divmod(int(t_val), 60)
                                    cap_str = f"⏱ {m_s:02d}:{s_s:02d}"
                                    img_cols[ci].image(
                                        rgb(img_data),
                                        caption=cap_str,
                                        width="stretch"
                                    )
                                    import base64
                                    with open(snap_item["img_path"], "rb") as _sf:
                                        _b64 = base64.b64encode(_sf.read()).decode()
                                    _fname = Path(snap_item["img_path"]).name
                                    img_cols[ci].markdown(
                                        f'<a href="data:image/jpeg;base64,{_b64}" '
                                        f'download="{_fname}" '
                                        f'style="display:block;text-align:center;'
                                        f'background:#1A2540;color:#2F8EFF;'
                                        f'border:1px solid #243050;border-radius:6px;'
                                        f'padding:6px;font-size:.78rem;text-decoration:none;'
                                        f'margin-top:4px;">⬇️ {cap_str}</a>',
                                        unsafe_allow_html=True
                                    )

            elif not is_live:
                st.markdown("---")
                st.info(
                    f"📷 No alert frames captured for Student #{sel_id} — "
                    "either no alerts were detected or re-run video analysis."
                )

        st.markdown("---")
        if st.button("🗑️ Reset Report Data"):
            st.session_state.student_history  = {}
            st.session_state.report_snapshots = []
            st.session_state.focus_pinned_id  = None
            st.rerun()


with tab_img:
    st.markdown('<div class="pt">🖼️ IMAGE ANALYSIS</div>', unsafe_allow_html=True)
    imgs=st.file_uploader("Upload Image (multiple allowed)",
                           type=["jpg","jpeg","png","webp","bmp"],
                           accept_multiple_files=True)
    if imgs:
        detector=get_det()
        for imgf in imgs:
            st.markdown(f"**📷 {imgf.name}**")
            data=np.frombuffer(imgf.read(),dtype=np.uint8)
            frame=cv2.imdecode(data,cv2.IMREAD_COLOR)
            if frame is None: st.error(f"Could not read: {imgf.name}"); continue
            with st.spinner("Analyzing…"):
                ann,res=detector.analyze_frame(frame)
            co,ca_=st.columns(2)
            co.image(rgb(frame),caption="Original",width="stretch")
            ca_.image(rgb(ann), caption="Analysis", width="stretch")
            render_metrics(res)
            render_alerts(res.alerts)
            ts_str=datetime.now().strftime("%Y%m%d_%H%M%S")
            out_i=output_dir/f"img_{ts_str}.jpg"
            cv2.imwrite(str(out_i),ann)
            with open(str(out_i),"rb") as f:
                st.download_button(f"⬇️ {imgf.name}",f,
                                   file_name=out_i.name,mime="image/jpeg",
                                   key=f"dli_{imgf.name}{ts_str}")
            st.markdown("---")
    else:
        st.markdown("""<div class="empty-box">
          <div style="font-size:2.2rem;opacity:.2;">🖼️</div>
          <div style="color:var(--dim);">Upload an image</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TAB 5 — ARCHIVE
# ══════════════════════════════════════════════════════════════
with tab_res:
    st.markdown('<div class="pt">📊 RESULTS & ARCHIVE</div>', unsafe_allow_html=True)
    if st.button("🔄 Refresh"): st.rerun()

    if st.session_state.cam_history:
        st.markdown("### 📈 Live Session")
        import pandas as pd
        df=pd.DataFrame(st.session_state.cam_history)
        cls_c=[c for c in df.columns if c not in ("t","total","fps")]
        if cls_c: st.line_chart(df.set_index("t")[cls_c])

    st.markdown("---")
    all_f=sorted(output_dir.glob("*"),key=lambda f:f.stat().st_mtime,reverse=True)
    vids=[f for f in all_f if f.suffix in [".mp4",".avi"]]
    imgs_=[f for f in all_f if f.suffix in [".jpg",".jpeg",".png"]]
    jsons=[f for f in all_f if f.suffix==".json"]

    if not all_f:
        st.info("📭 No saved files yet.")
    else:
        if vids:
            st.markdown(f"**🎬 Videos ({len(vids)})**")
            for vf in vids[:5]:
                mb=vf.stat().st_size/1024/1024
                mt=datetime.fromtimestamp(vf.stat().st_mtime).strftime("%d.%m %H:%M")
                c1,c2,c3=st.columns([4,2,1])
                c1.markdown(f"`{vf.name}`")
                c2.markdown(f"<span style='color:#5A6A88;font-size:.76rem;'>{mb:.1f} MB · {mt}</span>",
                            unsafe_allow_html=True)
                with open(str(vf),"rb") as f:
                    c3.download_button("⬇️",f,file_name=vf.name,mime="video/mp4",key=f"dv_{vf.stem}")
        if imgs_:
            st.markdown(f"**🖼️ Images ({len(imgs_)})**")
            cols=st.columns(min(4,len(imgs_)))
            for i,imf in enumerate(imgs_[:8]):
                with cols[i%4]:
                    im=cv2.imread(str(imf))
                    if im is not None:
                        st.image(rgb(im),caption=imf.name[:18],width="stretch")
                        with open(str(imf),"rb") as f:
                            st.download_button("⬇️",f,file_name=imf.name,key=f"di_{imf.stem}")
        if jsons:
            st.markdown(f"**📊 JSON Reports ({len(jsons)})**")
            for jf in jsons[:3]:
                with st.expander(f"📄 {jf.name}"):
                    with open(str(jf)) as f: d=json.load(f)
                    st.json(d)
                    with open(str(jf)) as f:
                        st.download_button("⬇️ JSON",f,file_name=jf.name,
                                           mime="application/json",key=f"dj_{jf.stem}")


# ══════════════════════════════════════════════════════════════
#  TAB 6 — SYSTEM INFO
# ══════════════════════════════════════════════════════════════
with tab_about:
    det_ab = st.session_state.detector
    cls_list = det_ab.class_names if det_ab else ["sleeping","lookingtelephone","lookingaround",
                                                    "raising_hand","lookingboard",
                                                    "lookingcomputer","reading","stand"]
    rows=""
    for cn in cls_list:
        meta=CLASS_META.get(cn,DEFAULT_META)
        r,g,b_=meta["color"][2],meta["color"][1],meta["color"][0]
        rows+=(f'<tr><td style="padding:6px 12px;">'
               f'<span style="background:rgb({r},{g},{b_});padding:2px 8px;'
               f'border-radius:4px;font-size:.75rem;">{meta["emoji"]} {cn}</span></td>'
               f'<td style="padding:6px 12px;color:#8899BB;font-size:.82rem;">'
               f'{meta["label"]}</td>'
               f'<td style="padding:6px 12px;color:#8899BB;font-size:.82rem;">'
               f'{"⚠️ Alert" if meta["group"] in ("alert","warn") else "✓ Normal"}</td></tr>')

    st.markdown(f"""
    <div class="panel">
      <div class="pt">SUPPORTED CLASSES</div>
      <table style="width:100%;border-collapse:collapse;">
        <tr style="color:var(--muted);font-size:.68rem;text-transform:uppercase;
                   border-bottom:1px solid var(--border);">
          <th style="padding:4px 12px;text-align:left;">Class</th>
          <th style="padding:4px 12px;text-align:left;">Label</th>
          <th style="padding:4px 12px;text-align:left;">Group</th>
        </tr>
        {rows}
      </table>
    </div>

    <div class="panel">
      <div class="pt">HOW TO USE</div>
      <div style="color:#8899BB;font-size:.83rem;line-height:2;">
        <b>1.</b> Upload your <code>best.pt</code> model from the left panel<br>
        <b>2.</b> Model classes are automatically recognized and color-coded<br>
        <b>3.</b> sleeping, lookingtelephone, lookingaround, raising_hand are detected directly<br>
        <b>4.</b> lookingboard, lookingcomputer, reading, stand shown with bounding boxes<br>
        <b>5.</b> Without a model, COCO YOLO11n activates automatically<br>
        <b>6.</b> In COCO mode, EAR + head-pose computed via MediaPipe
      </div>
    </div>

    <div class="panel">
      <div class="pt">TECHNOLOGY STACK</div>
      <div style="display:flex;flex-wrap:wrap;gap:7px;">
    """ + "".join(
        f'<span style="background:var(--bg2);color:var(--blue);padding:4px 11px;'
        f'border-radius:18px;font-size:.74rem;border:1px solid var(--border2);">{t}</span>'
        for t in ["Python 3.10+","Streamlit","Ultralytics YOLOv8",
                  "MediaPipe","OpenCV","NumPy","Pandas"]
    ) + "</div></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TAB 7 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════
with tab_compare:
    render_comparison_tab(output_dir)


st.markdown('<div class="footer"></div>',
            unsafe_allow_html=True)
