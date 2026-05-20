"""
ClassroomAI v3.1 — YOLOv8 Özel Model + MediaPipe Hibrit
Sınıflar: sleeping, raisehand, telephone, lookingaround,
          lookingboard, read, writing, stand
"""

import streamlit as st
import cv2, numpy as np, time, json, os, sys, tempfile
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from utils.yolo_detector import HybridDetector, CLASS_META, DEFAULT_META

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
         "last_video_result":None}
    for k,v in D.items():
        if k not in st.session_state: st.session_state[k]=v
_init()

output_dir = ROOT/"outputs"/"demo_results"
output_dir.mkdir(parents=True, exist_ok=True)


def get_det() -> HybridDetector:
    if st.session_state.detector is None:
        with st.spinner("🧠 Model yükleniyor…"):
            st.session_state.detector = HybridDetector(
                custom_model_path=st.session_state.custom_model_path,
                use_tracking=True,
            )
    return st.session_state.detector

def rgb(f): return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)

def alert_class(a):
    a=a.lower()
    if "uyuyor" in a or "sleeping" in a:       return "a-sleep"
    if "el" in a or "raising_hand" in a:       return "a-hand"
    if "telefon" in a or "lookingtelephone" in a: return "a-phone"
    return "a-look"

def render_alerts(alerts):
    if not alerts:
        st.markdown('<div class="abox a-none">✓ Aktif uyarı yok</div>',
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
      <div style="font-size:.65rem;color:#5A6A88;letter-spacing:1px;">v3.1 · YOLOv8 Özel Model</div>
    </div><hr>""", unsafe_allow_html=True)

    # ── Model Yükleme ────────────────────────────────────────
    st.markdown("**🤖 YOLOv8 Modeli**")
    mfile = st.file_uploader(
        "Eğittiğiniz .pt dosyasını yükleyin",
        type=["pt"],
        help="YOLOv8 best.pt — sleeping, lookingtelephone, lookingaround, raising_hand vb."
    )
    if mfile:
        save_path = output_dir/mfile.name
        save_path.write_bytes(mfile.getbuffer())
        if st.session_state.custom_model_path != str(save_path):
            st.session_state.custom_model_path = str(save_path)
            st.session_state.detector = None
            st.success(f"✅ {mfile.name} yüklendi!")
            st.rerun()

    det = st.session_state.detector
    if det:
        st.markdown(f'<div class="modbadge">🔧 {det.model_info}</div>',
                    unsafe_allow_html=True)
        if det.class_names:
            st.markdown("**Tespit edilen sınıflar:**")
            cls_html = ""
            for cn in det.class_names:
                meta = CLASS_META.get(cn, DEFAULT_META)
                r,g,b_ = meta["color"][2],meta["color"][1],meta["color"][0]
                cls_html += (f'<div class="legend-row">'
                             f'<div class="lc" style="background:rgb({r},{g},{b_})"></div>'
                             f'{meta["emoji"]} {cn}</div>')
            st.markdown(cls_html, unsafe_allow_html=True)
    else:
        st.info("ℹ️ Model yüklemeden COCO / Haar modu çalışır.")

    col_r1,col_r2 = st.columns(2)
    with col_r1:
        if st.button("🔄 Yeniden Yükle"):
            st.session_state.detector = None; st.rerun()
    with col_r2:
        if st.button("🗑️ Sıfırla"):
            st.session_state.detector = None
            st.session_state.custom_model_path = None; st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**⚙️ YOLO Parametreleri**")
    yconf = st.slider("Güven Eşiği",     0.20, 0.85, 0.40, 0.05)
    iou   = st.slider("IOU Eşiği",       0.20, 0.80, 0.45, 0.05)
    track = st.checkbox("Nesne Takibi (ID)", value=True)

    st.markdown("**⚙️ MediaPipe Parametreleri**")
    st.caption("(COCO/Haar modunda EAR/pose devreye girer)")
    ear_t = st.slider("EAR Eşiği",       0.15, 0.35, 0.22, 0.01)
    yaw_t = st.slider("Yaw Açısı °",     15,   45,   25,   1)

    # Parametre senkronize et
    if det:
        det.YOLO_CONF   = yconf
        det.IOU_THRESH  = iou
        det.USE_TRACKING= track
        det.EAR_THRESH  = ear_t
        det.YAW_THRESH  = yaw_t

    st.markdown("<hr>", unsafe_allow_html=True)
    flist = list(output_dir.glob("*"))
    st.markdown(f"**📁 Çıktılar:** `{len(flist)}` dosya")
    if st.button("🗑️ Çıktıları Temizle"):
        for f in flist:
            if f.suffix not in [".pt"]: f.unlink(missing_ok=True)
        st.rerun()


# ─────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────
det_now = st.session_state.detector
mode_badge = (f'<span class="badge b-custom">✨ ÖZEL MODEL</span>'
              if (det_now and det_now._yolo_mode=="custom")
              else f'<span class="badge b-yolo">YOLO AUTO</span>')

st.markdown(f"""
<div class="hdr">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;">
    <div>
      <div class="hdr-title">🎓 ClassroomAI v3.1</div>
      <div class="hdr-sub">YOLOv8 Özel Model · sleeping · lookingtelephone · lookingaround · raising_hand · lookingboard · lookingcomputer · reading · stand</div>
      <div style="margin-top:9px;">
        <span class="badge b-live">● CANLI</span>
        {mode_badge}
        <span class="badge b-mp">MediaPipe</span>
      </div>
    </div>
    <div style="color:#2A3550;font-size:.75rem;font-family:'DM Mono',monospace;text-align:right;">
      {datetime.now().strftime("%d.%m.%Y<br>%H:%M")}
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  Dinamik metrik kartları — modeldeki sınıflara göre
# ─────────────────────────────────────────────────────────────
def render_metrics(res, col_count=5):
    """res'teki by_class'a göre dinamik kart oluştur."""
    cls_order = ["sleeping","lookingtelephone","lookingaround",
                 "raising_hand","lookingboard","lookingcomputer","reading","stand"]
    # Aktif sınıfları + by_class'ı birleştir
    all_cls = list(dict.fromkeys(cls_order + list(res.by_class.keys())))
    cols = st.columns(min(col_count, len(all_cls)+1))

    # Toplam kartı
    cols[0].metric("👥 Toplam", res.total)

    for i,cn in enumerate(all_cls[:col_count-1]):
        meta = CLASS_META.get(cn, DEFAULT_META)
        cnt  = res.by_class.get(cn,0)
        alert_cls = ("sleeping","lookingtelephone","lookingaround")
        cols[i+1].metric(f"{meta['emoji']} {meta['label']}", cnt,
                         delta=f"+{cnt}" if cnt and cn in alert_cls else None,
                         delta_color="inverse" if cn in ("sleeping","lookingtelephone") else "normal")


# ─────────────────────────────────────────────────────────────
#  SEKMELER
# ─────────────────────────────────────────────────────────────
tab_live, tab_vid, tab_img, tab_res, tab_about = st.tabs([
    "📹 Canlı Kamera",
    "🎬 Demo Video",
    "🖼️ Demo Görüntü",
    "📊 Sonuçlar & Arşiv",
    "ℹ️ Sistem",
])


# ══════════════════════════════════════════════════════════════
#  TAB 1 — CANLI KAMERA
# ══════════════════════════════════════════════════════════════
with tab_live:
    c1,c2 = st.columns([1,2])
    with c1:
        cam_idx = st.selectbox("Kamera",     [0,1,2,3],
                               format_func=lambda x:f"Kamera {x}")
        res_sel = st.selectbox("Çözünürlük", ["640×480","1280×720","1920×1080"])
        rw,rh   = map(int, res_sel.replace("×","x").split("x"))
        ca,cb   = st.columns(2)
        with ca:
            if st.button("▶ Başlat", use_container_width=True,
                         disabled=st.session_state.cam_running):
                st.session_state.cam_running   = True
                st.session_state.session_start = time.time()
                st.session_state.cam_history   = []
                st.rerun()
        with cb:
            if st.button("⏹ Durdur", use_container_width=True,
                         disabled=not st.session_state.cam_running):
                st.session_state.cam_running = False
                st.rerun()

    with c2:
        if st.session_state.session_start:
            el = time.time()-st.session_state.session_start
            m,s = divmod(int(el),60)
            det_c = st.session_state.detector
            st.markdown(f"""
            <div class="panel"><div class="pt">OTURUM BİLGİSİ</div>
              <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;">
                <div><span style="color:var(--muted);font-size:.7rem;">Süre</span><br>
                  <span style="color:var(--blue);font-family:'DM Mono';font-size:1.05rem;">{m:02d}:{s:02d}</span></div>
                <div><span style="color:var(--muted);font-size:.7rem;">Durum</span><br>
                  <span>{'🟢 Aktif' if st.session_state.cam_running else '🔴 Durdu'}</span></div>
                <div><span style="color:var(--muted);font-size:.7rem;">Motor</span><br>
                  <span style="color:var(--cyan);font-size:.8rem;">{det_c._yolo_mode.upper() if det_c else '—'}</span></div>
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.info("ℹ️ Canlı analizi başlatmak için **▶ Başlat** butonuna basın.")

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
            st.error(f"❌ Kamera {cam_idx} açılamadı!")
            st.session_state.cam_running=False
        else:
            fc=0
            while st.session_state.cam_running:
                ret,frame = cap.read()
                if not ret: break
                ann,res = detector.analyze_frame(frame)
                frame_ph.image(rgb(ann),channels="RGB",
                               use_container_width=True,caption="🔴 CANLI")
                with metric_ph.container():
                    render_metrics(res)
                with alert_ph.container():
                    render_alerts(res.alerts)
                if fc%20==0:
                    row = {"t":round(time.time()-st.session_state.session_start,1),
                           "total":res.total, "fps":res.fps}
                    row.update(res.by_class)
                    st.session_state.cam_history.append(row)
                fc+=1; time.sleep(0.025)
        cap.release()
    else:
        st.markdown("""<div class="empty-box">
          <div style="font-size:2.5rem;opacity:.2;">📹</div>
          <div style="color:var(--dim);">Canlı kamera bekleniyor</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TAB 2 — DEMO VİDEO
# ══════════════════════════════════════════════════════════════
with tab_vid:
    st.markdown('<div class="pt">🎬 VİDEO ANALİZİ</div>', unsafe_allow_html=True)

    # ── Daha önce işlenmiş sonuç varsa göster ─────────────────
    if "last_video_result" in st.session_state and st.session_state.last_video_result:
        vr = st.session_state.last_video_result
        st.markdown("""
        <div style="background:#0a1a0a;border:1px solid #1a4a1a;border-radius:10px;
                    padding:14px 18px;margin-bottom:16px;">
          <span style="color:#00E5A0;font-weight:600;">✅ Son analiz sonucu — yeni video yükleyene kadar burada kalır</span>
        </div>""", unsafe_allow_html=True)

        # ── Analiz edilmiş videoyu göster ──────────────────────
        out_p = vr.get("out_path","")
        if out_p and Path(out_p).exists():
            st.markdown("### 🎬 Analiz Edilmiş Video")
            # mp4v codec'i tarayıcıda oynamayabilir → H264'e dönüştür
            h264_path = out_p.replace(".mp4","_h264.mp4")
            if not Path(h264_path).exists():
                ret_code = os.system(
                    f'ffmpeg -y -i "{out_p}" -vcodec libx264 -crf 23 '
                    f'-preset fast -acodec copy "{h264_path}" -loglevel quiet'
                )
                if ret_code != 0:
                    h264_path = out_p   # ffmpeg yoksa orijinali kullan

            play_path = h264_path if Path(h264_path).exists() else out_p
            try:
                with open(play_path,"rb") as vf:
                    st.video(vf.read())
            except Exception:
                st.warning("Video oynatıcı yüklenemedi — lütfen indirip izleyin.")

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                with open(out_p,"rb") as vf:
                    st.download_button(
                        "⬇️ Analiz Videosunu İndir (MP4)",
                        vf, file_name=Path(out_p).name,
                        mime="video/mp4", use_container_width=True
                    )
            if Path(h264_path).exists() and h264_path != out_p:
                with col_dl2:
                    with open(h264_path,"rb") as vf:
                        st.download_button(
                            "⬇️ H264 Sürümünü İndir",
                            vf, file_name=Path(h264_path).name,
                            mime="video/mp4", use_container_width=True
                        )

        st.markdown("---")

        # ── İstatistik Kartları ────────────────────────────────
        hist = vr.get("hist",[])
        if hist:
            import pandas as pd
            st.markdown("### 📊 Analiz İstatistikleri")

            df = pd.DataFrame(hist)
            cls_cols = [c for c in df.columns if c not in ("frame","time","total")]

            # Özet kartlar
            summ_cols = st.columns(len(cls_cols)+1) if cls_cols else st.columns(2)
            summ_cols[0].metric("🎬 İşlenen Kare",   vr.get("total_frames",0))
            for i,cc in enumerate(cls_cols):
                meta = CLASS_META.get(cc, DEFAULT_META)
                mx   = int(df[cc].max()) if cc in df else 0
                avg  = float(df[cc].mean()) if cc in df else 0
                summ_cols[i+1].metric(
                    f"{meta['emoji']} {meta['label']}",
                    f"max {mx}",
                    delta=f"ort {avg:.1f}",
                    delta_color="normal"
                )

            # Zaman serisi grafiği
            if cls_cols:
                st.markdown("**📈 Zaman Serisi**")
                st.line_chart(df.set_index("time")[cls_cols])

            # Yüzde pasta özet
            st.markdown("**⏱️ Süre Bazlı Özet**")
            total_rows = len(df)
            summary_rows = []
            for cc in cls_cols:
                if cc in df:
                    active_pct = (df[cc]>0).sum() / total_rows * 100
                    meta = CLASS_META.get(cc, DEFAULT_META)
                    summary_rows.append({
                        "Sınıf": f"{meta['emoji']} {meta['label']}",
                        "Aktif Süre %": f"{active_pct:.1f}%",
                        "Max Kişi": int(df[cc].max()),
                        "Ort Kişi": f"{df[cc].mean():.1f}",
                    })
            if summary_rows:
                st.dataframe(
                    pd.DataFrame(summary_rows),
                    use_container_width=True,
                    hide_index=True
                )

        # JSON rapor indirme
        json_p = vr.get("json_path","")
        if json_p and Path(json_p).exists():
            with open(json_p,"rb") as jf:
                st.download_button(
                    "⬇️ JSON Raporu İndir",
                    jf, file_name=Path(json_p).name,
                    mime="application/json"
                )

        st.markdown("---")
        if st.button("🗑️ Sonucu Temizle & Yeni Video Yükle"):
            st.session_state.last_video_result = None
            st.rerun()

    # ── Yükleme & işleme arayüzü ──────────────────────────────
    else:
        cu, cc_ = st.columns([3,2])
        with cu:
            vfile = st.file_uploader("Video Yükle",
                                     type=["mp4","avi","mov","mkv","webm"])
        with cc_:
            skip  = st.slider("Frame Atlama", 1, 8, 2, 1,
                               help="Her N. kare işlenir — düşük=yavaş ama hassas")
            prev_v = st.checkbox("İşlenirken Önizleme", value=True)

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
            c1.metric("🎞️ FPS",   f"{fps_v:.1f}")
            c2.metric("📐 Boyut", f"{wv}×{hv}")
            c3.metric("🎬 Kare",  tot_v)
            c4.metric("⏱️ Süre",  f"{tot_v/fps_v:.0f}s")

            if st.button("🚀 ANALİZİ BAŞLAT — OTOMATIK KAYDET",
                         use_container_width=True):
                detector = get_det()
                ts_str   = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = str(output_dir / f"video_{ts_str}.mp4")

                # Her zaman kaydet
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, fps_v, (wv,hv))

                cap   = cv2.VideoCapture(tmp_path)
                prog  = st.progress(0, "Başlıyor…")
                fph   = st.empty()
                hist  = []; fi = 0; last_res = None
                t0    = time.time()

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
                            f"İşleniyor %{pct*100:.1f}  •  {fi}/{tot_v} kare"
                            f"  •  FPS:{res.fps if res else 0:.0f}"
                            f"  •  Kalan:{eta:.0f}s"
                        )
                        if prev_v and fi % (step*2) == 0:
                            fph.image(rgb(ann), channels="RGB",
                                      use_container_width=True,
                                      caption=f"İşleniyor… %{pct*100:.1f}")

                    if res and fi % 10 == 0:
                        row = {"frame":fi, "time":round(fi/fps_v,2),
                               "total":res.total}
                        row.update(res.by_class)
                        hist.append(row)

                    fi += 1

                cap.release()
                writer.release()

                prog.progress(1.0, "✅ Tamamlandı! Sonuçlar hazırlanıyor…")
                fph.empty()

                # JSON kaydet
                json_path = str(output_dir / f"video_stats_{ts_str}.json")
                with open(json_path, "w", encoding="utf-8") as jf:
                    json.dump({
                        "output_video": out_path,
                        "processed_at": ts_str,
                        "total_frames": fi,
                        "video_info":   {"fps":fps_v,"width":wv,"height":hv},
                        "timeline":     hist
                    }, jf, indent=2, ensure_ascii=False)

                # Sonucu session'a kaydet → yukarıdaki blok çalışacak
                st.session_state.last_video_result = {
                    "out_path":     out_path,
                    "json_path":    json_path,
                    "hist":         hist,
                    "total_frames": fi,
                    "ts":           ts_str,
                }

                try: os.unlink(tmp_path)
                except: pass

                st.rerun()   # sayfayı yenile → sonuç bloku görünsün

        else:
            st.markdown("""<div class="empty-box">
              <div style="font-size:2.2rem;opacity:.2;">🎬</div>
              <div style="color:var(--dim);">Video dosyası yükleyin</div>
              <div style="color:var(--dim);font-size:.75rem;">MP4 · AVI · MOV · MKV</div>
            </div>""", unsafe_allow_html=True)



# ══════════════════════════════════════════════════════════════
#  TAB 3 — GÖRÜNTÜ
# ══════════════════════════════════════════════════════════════
with tab_img:
    st.markdown('<div class="pt">🖼️ GÖRÜNTÜ ANALİZİ</div>', unsafe_allow_html=True)
    imgs=st.file_uploader("Görüntü Yükle (birden fazla seçilebilir)",
                           type=["jpg","jpeg","png","webp","bmp"],
                           accept_multiple_files=True)
    if imgs:
        detector=get_det()
        for imgf in imgs:
            st.markdown(f"**📷 {imgf.name}**")
            data=np.frombuffer(imgf.read(),dtype=np.uint8)
            frame=cv2.imdecode(data,cv2.IMREAD_COLOR)
            if frame is None: st.error(f"Okunamadı: {imgf.name}"); continue
            with st.spinner("Analiz ediliyor…"):
                ann,res=detector.analyze_frame(frame)
            co,ca_=st.columns(2)
            co.image(rgb(frame),caption="Orijinal",use_container_width=True)
            ca_.image(rgb(ann), caption="Analiz",  use_container_width=True)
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
          <div style="color:var(--dim);">Görüntü yükleyin</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  TAB 4 — SONUÇLAR
# ══════════════════════════════════════════════════════════════
with tab_res:
    st.markdown('<div class="pt">📊 SONUÇLAR & ARŞİV</div>', unsafe_allow_html=True)
    if st.button("🔄 Yenile"): st.rerun()

    if st.session_state.cam_history:
        st.markdown("### 📈 Canlı Oturum")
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
        st.info("📭 Henüz kaydedilmiş dosya yok.")
    else:
        if vids:
            st.markdown(f"**🎬 Videolar ({len(vids)})**")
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
            st.markdown(f"**🖼️ Görüntüler ({len(imgs_)})**")
            cols=st.columns(min(4,len(imgs_)))
            for i,imf in enumerate(imgs_[:8]):
                with cols[i%4]:
                    im=cv2.imread(str(imf))
                    if im is not None:
                        st.image(rgb(im),caption=imf.name[:18],use_container_width=True)
                        with open(str(imf),"rb") as f:
                            st.download_button("⬇️",f,file_name=imf.name,key=f"di_{imf.stem}")
        if jsons:
            st.markdown(f"**📊 JSON Raporlar ({len(jsons)})**")
            for jf in jsons[:3]:
                with st.expander(f"📄 {jf.name}"):
                    with open(str(jf)) as f: d=json.load(f)
                    st.json(d)
                    with open(str(jf)) as f:
                        st.download_button("⬇️ JSON",f,file_name=jf.name,
                                           mime="application/json",key=f"dj_{jf.stem}")


# ══════════════════════════════════════════════════════════════
#  TAB 5 — HAKKINDA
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
               f'{"⚠️ Uyarı" if meta["group"] in ("alert","warn") else "✓ Normal"}</td></tr>')

    st.markdown(f"""
    <div class="panel">
      <div class="pt">DESTEKLENEN SINIFLAR</div>
      <table style="width:100%;border-collapse:collapse;">
        <tr style="color:var(--muted);font-size:.68rem;text-transform:uppercase;
                   border-bottom:1px solid var(--border);">
          <th style="padding:4px 12px;text-align:left;">Sınıf</th>
          <th style="padding:4px 12px;text-align:left;">Etiket</th>
          <th style="padding:4px 12px;text-align:left;">Grup</th>
        </tr>
        {rows}
      </table>
    </div>

    <div class="panel">
      <div class="pt">NASIL KULLANILIR</div>
      <div style="color:#8899BB;font-size:.83rem;line-height:2;">
        <b>1.</b> Sol panelden <code>best.pt</code> modelinizi yükleyin<br>
        <b>2.</b> Model sınıflarınız otomatik tanınır ve renk atanır<br>
        <b>3.</b> sleeping, lookingtelephone, lookingaround, raising_hand doğrudan algılanır<br>
        <b>4.</b> lookingboard, lookingcomputer, reading, stand da kutu + etiketle gösterilir<br>
        <b>5.</b> Model yüklenmezse COCO YOLO11n otomatik devreye girer<br>
        <b>6.</b> COCO'da MediaPipe ile EAR + head-pose hesaplanır
      </div>
    </div>

    <div class="panel">
      <div class="pt">TEKNOLOJİ</div>
      <div style="display:flex;flex-wrap:wrap;gap:7px;">
    """ + "".join(
        f'<span style="background:var(--bg2);color:var(--blue);padding:4px 11px;'
        f'border-radius:18px;font-size:.74rem;border:1px solid var(--border2);">{t}</span>'
        for t in ["Python 3.10+","Streamlit","Ultralytics YOLOv8",
                  "MediaPipe","OpenCV","NumPy","Pandas"]
    ) + "</div></div>", unsafe_allow_html=True)


st.markdown('<div class="footer">ClassroomAI v3.1 · YOLOv8 Özel Model + MediaPipe Hibrit</div>',
            unsafe_allow_html=True)
