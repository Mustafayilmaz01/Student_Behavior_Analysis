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
         "last_video_result":None,
         # Rapor & öğrenci takibi için
         "student_history": {},      # {track_id: [(t, cls_name), ...]}
         "focus_pinned_id": None,    # Odaklanılan öğrenci ID'si
         "report_snapshots": [],     # [(t, by_class)] sınıf bazlı anlık kayıtlar
         }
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
tab_live, tab_vid, tab_img, tab_report, tab_res, tab_about = st.tabs([
    "📹 Canlı Kamera",
    "🎬 Demo Video",
    "🖼️ Demo Görüntü",
    "📊 Rapor & Öğrenci",
    "🗂️ Arşiv",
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
                # ── Odaklanılan öğrenci vurgusu ──────────────────────
                pinned = st.session_state.focus_pinned_id
                if pinned is not None:
                    for p in res.persons:
                        pid_p = p.track_id if p.track_id >= 0 else p.pid
                        if int(pid_p) == int(pinned):
                            x1p,y1p,x2p,y2p = p.bbox
                            # Kalın kırmızı çerçeve + "ODAK" etiketi
                            cv2.rectangle(ann,(x1p-4,y1p-4),(x2p+4,y2p+4),(0,0,255),3)
                            cv2.putText(ann,f"ODAK #{pinned}",
                                        (x1p,y1p-18),cv2.FONT_HERSHEY_DUPLEX,
                                        0.65,(0,0,255),2,cv2.LINE_AA)
                            break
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
                    # Öğrenci geçmişi kaydet
                    t_now = row["t"]
                    for p in res.persons:
                        pid = p.track_id if p.track_id >= 0 else p.pid
                        hist_key = int(pid)
                        if hist_key not in st.session_state.student_history:
                            st.session_state.student_history[hist_key] = []
                        st.session_state.student_history[hist_key].append(
                            (t_now, p.cls_name)
                        )
                    # Rapor snapshot
                    st.session_state.report_snapshots.append(
                        (t_now, dict(res.by_class))
                    )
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

            # Dosya yolunu direkt ver — büyük videoyu RAM'e yükleme
            play_path = h264_path if Path(h264_path).exists() else out_p
            try:
                st.video(play_path)
            except Exception:
                st.warning("Video oynatıcı yüklenemedi — lütfen indirip izleyin.")
            with open(out_p,"rb") as vf:
                st.download_button(
                    "⬇️ Analiz Videosunu İndir (MP4)",
                    vf, file_name=Path(out_p).name,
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
                ALERT_CLASSES_SET = {"sleeping","lookingtelephone","lookingaround"}
                detector = get_det()
                ts_str   = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = str(output_dir / f"video_{ts_str}.mp4")

                # avc1=H264 tarayıcıda oynar; açılmazsa mp4v'ye düş
                fourcc = cv2.VideoWriter_fourcc(*"avc1")
                writer = cv2.VideoWriter(out_path, fourcc, fps_v, (wv,hv))
                if not writer.isOpened():
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(out_path, fourcc, fps_v, (wv,hv))

                cap   = cv2.VideoCapture(tmp_path)
                prog  = st.progress(0, "Başlıyor…")
                fph   = st.empty()
                hist  = []; fi = 0; last_res = None
                t0    = time.time()
                # Video için öğrenci geçmişini sıfırla
                vid_student_history: dict = {}   # {track_id: [(t_sn, cls_name), ...]}
                # Her track_id'nin son bilinen bbox merkezi: {track_id: (cx, cy)}
                vid_last_bbox: dict = {}
                # Alert snapshot: {track_id: {cls_name: [{"t":…,"img_path":…}, …]}}
                vid_alert_snaps: dict = {}
                # Son snapshot zamanı: {(track_id, cls_name): t} — spam önleme
                _last_snap_t: dict = {}
                SNAP_MIN_INTERVAL = 5.0   # aynı öğrenci+sınıf için min 5s arayla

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
                        t_sn = round(fi / fps_v, 2)
                        row = {"frame": fi, "time": t_sn, "total": res.total}
                        row.update(res.by_class)
                        hist.append(row)
                        # Öğrenci geçmişi + alert snapshot
                        for p in res.persons:
                            pid_v = p.track_id if p.track_id >= 0 else p.pid
                            key_v = int(pid_v)
                            if key_v not in vid_student_history:
                                vid_student_history[key_v] = []
                            vid_student_history[key_v].append((t_sn, p.cls_name))
                            # Bbox merkezini sürekli güncelle (en son bilinen konum)
                            bx1,by1,bx2,by2 = p.bbox
                            vid_last_bbox[key_v] = ((bx1+bx2)/2.0, (by1+by2)/2.0)

                            # Alert snapshot — spam önlemeli
                            if p.cls_name in ALERT_CLASSES_SET:
                                snap_key = (key_v, p.cls_name)
                                last_t   = _last_snap_t.get(snap_key, -999)
                                if t_sn - last_t >= SNAP_MIN_INTERVAL:
                                    _last_snap_t[snap_key] = t_sn

                                    # ── Temiz snapshot: orijinal frame'den başla ──
                                    snap_frame = frame.copy()

                                    # Diğer tüm kişilerin bbox'larını bulanıklaştır
                                    for other in res.persons:
                                        if other.track_id == p.track_id: continue
                                        ox1,oy1,ox2,oy2 = other.bbox
                                        ox1,oy1 = max(0,ox1),max(0,oy1)
                                        ox2,oy2 = (min(snap_frame.shape[1],ox2),
                                                   min(snap_frame.shape[0],oy2))
                                        if ox2>ox1 and oy2>oy1:
                                            roi = snap_frame[oy1:oy2,ox1:ox2]
                                            blurred = cv2.GaussianBlur(
                                                roi,(51,51),0)
                                            snap_frame[oy1:oy2,ox1:ox2] = blurred

                                    # Sadece hedef öğrenciye etiket çiz
                                    sx1,sy1,sx2,sy2 = p.bbox
                                    meta_p = CLASS_META.get(p.cls_name, DEFAULT_META)
                                    col_p  = meta_p["color"]
                                    cv_lbl = meta_p["cv_label"]
                                    cv2.rectangle(snap_frame,
                                                  (sx1,sy1),(sx2,sy2), col_p, 2)
                                    tag_p = f"S{key_v} {cv_lbl}"
                                    (tw,th),_ = cv2.getTextSize(
                                        tag_p, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                                    cv2.rectangle(snap_frame,
                                                  (sx1, sy1-th-8),
                                                  (sx1+tw+8, sy1), col_p, -1)
                                    cv2.putText(snap_frame, tag_p,
                                                (sx1+4, sy1-4),
                                                cv2.FONT_HERSHEY_SIMPLEX,
                                                0.55,(255,255,255),1,cv2.LINE_AA)
                                    # Zaman damgası
                                    cv2.putText(snap_frame, f"{t_sn:.1f}s",
                                                (10, snap_frame.shape[0]-10),
                                                cv2.FONT_HERSHEY_SIMPLEX,
                                                0.5,(200,200,200),1,cv2.LINE_AA)

                                    # Kaydet — tam frame (crop değil)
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

                prog.progress(1.0, "✅ Tamamlandı! Sonuçlar hazırlanıyor…")
                fph.empty()

                # JSON kaydet (öğrenci verisi de dahil)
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

                # Sonucu session'a kaydet → yukarıdaki blok çalışacak
                st.session_state.last_video_result = {
                    "out_path":        out_path,
                    "json_path":       json_path,
                    "hist":            hist,
                    "total_frames":    fi,
                    "ts":              ts_str,
                    "student_history": vid_student_history,
                    "last_bbox":       vid_last_bbox,   # {track_id: (cx,cy)}
                    "alert_snaps":     vid_alert_snaps,
                    "fps":             fps_v,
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
#  TAB 4 — RAPOR & ÖĞRENCİ TAKİBİ  (v4 — Elma dilim + Snapshot)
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

    # ── Elma Dilim (Apple-style donut) ──────────────────────────
    def make_donut(cnt_map, title="", center_label=None):
        """iOS/macOS tarzı halka grafik — ince dilim, büyük delik, merkezde metin."""
        labels, sizes, colors = [], [], []
        for cn, n in cnt_map.most_common():
            meta = CLASS_META.get(cn, DEFAULT_META)
            labels.append(f"{meta['emoji']} {meta['label']}")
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
        # Hover renk efekti (görsel: dış gölge)
        for w in wedges:
            w.set_linewidth(2.5)
        # Merkez daire beyaz metin
        clbl = center_label or f"{total}\ngözlem"
        ax.text(0, 0.08, str(total), ha="center", va="center",
                color="white", fontsize=22, fontweight="bold",
                fontfamily="monospace")
        ax.text(0, -0.25, "gözlem", ha="center", va="center",
                color="#5A6A88", fontsize=8)
        # Legend sağ alt
        legend_labels = [f"{l}  {n}" for l, n in zip(labels, sizes)]
        ax.legend(wedges, legend_labels, loc="lower center",
                  bbox_to_anchor=(0.5, -0.22), ncol=2,
                  fontsize=7.5, framealpha=0, labelcolor="white",
                  handlelength=1.2, handleheight=0.8)
        if title:
            ax.set_title(title, color="white", fontsize=10, pad=12, fontweight="600")
        plt.tight_layout(pad=1.5)
        return fig

    # ── Elma Dilim — Sınıf Geneli (büyük) ───────────────────────
    def make_donut_class(cls_cols, df_main):
        """Sınıf bazlı toplam gözlem donut."""
        cnt_map: Counter = Counter()
        for cn in cls_cols:
            if cn in df_main.columns:
                cnt_map[cn] = int(df_main[cn].sum())
        cnt_map = Counter({k: v for k, v in cnt_map.items() if v > 0})
        return make_donut(cnt_map, title="Sınıf Geneli Dağılım")

    # ── Radar / Çok Eksenli Görünüm ─────────────────────────────
    def make_radar(cls_cols, df_main):
        """Spider/radar grafik — ortalama kişi sayısı."""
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
        ax.set_title("Radar — Ort. Kişi", color="white", fontsize=9, pad=14)
        plt.tight_layout()
        return fig

    # ── Yatay Bar ───────────────────────────────────────────────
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
        ax.set_xlabel("Ortalama kişi sayısı", color="#5A6A88", fontsize=8)
        ax.set_facecolor("#0C1018")
        plt.tight_layout()
        return fig

    # ── Davranış Zaman Şeridi ────────────────────────────────────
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
        ax.set_title(f"Öğrenci #{sid} — Davranış Zaman Şeridi",
                     color="white", fontsize=9, pad=4)
        plt.tight_layout()
        return fig

    # ── Odak Skoru Sıralama Çubuğu ───────────────────────────────
    def make_focus_bar(df_sum):
        """Öğrenci bazlı renkli odak skoru çubuğu."""
        ids   = list(df_sum["Öğrenci"])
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
        ax.set_xlabel("Öğrenci ID", color="#5A6A88", fontsize=8)
        ax.set_ylabel("Odak %", color="#5A6A88", fontsize=8)
        ax.set_title("Odak Skoru Sıralaması", color="white", fontsize=9)
        plt.tight_layout()
        return fig

    # ── Veri kaynağı ─────────────────────────────────────────────
    snap         = st.session_state.report_snapshots
    s_hist_raw   = st.session_state.student_history
    vr           = st.session_state.last_video_result or {}
    video_hist   = vr.get("hist", [])
    vid_hist_raw = vr.get("student_history", {})
    alert_snaps  = vr.get("alert_snaps", {})

    has_live  = bool(snap)
    has_video = bool(video_hist)

    if not has_live and not has_video:
        st.info("📭 Henüz veri yok — Canlı kamera veya video analizi çalıştırın.")
    else:
        src_opts = []
        if has_live:  src_opts.append("🔴 Canlı Oturum")
        if has_video: src_opts.append("🎬 Son Video Analizi")
        data_src = st.radio("Veri Kaynağı", src_opts, horizontal=True)
        is_live  = "Canlı" in data_src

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
        # Az gözlemli hayalet ID'leri en yakın bbox'a göre birleştir
        _total_obs = max((len(v) for v in raw_hist.values()), default=1)
        _min_obs   = max(5, int(_total_obs * 0.03))  # en az %3 görünme
        valid_hist = {k: v for k, v in raw_hist.items() if len(v) >= _min_obs}
        ghost_hist = {k: v for k, v in raw_hist.items() if len(v) < _min_obs}

        if ghost_hist and valid_hist:
            # Bbox merkez koordinatları — video analizinden gelir
            bbox_map = vr.get("last_bbox", {})   # {track_id: (cx, cy)}

            def _bbox_dist(a_id, b_id):
                """İki track_id arasındaki bbox merkez mesafesi."""
                a = bbox_map.get(a_id)
                b = bbox_map.get(b_id)
                if a is None or b is None:
                    return float("inf")
                return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

            valid_keys = list(valid_hist.keys())
            for gk, gv in ghost_hist.items():
                # En yakın geçerli ID = bbox merkezine en kısa mesafeli
                if valid_keys:
                    best = min(valid_keys, key=lambda vk: _bbox_dist(gk, vk))
                    valid_hist[best] = valid_hist[best] + gv
                    valid_hist[best].sort(key=lambda x: x[0])

        st.caption(f"🔍 {len(raw_hist)} track ID'den **{len(valid_hist)}** geçerli öğrenci "
                   f"({len(ghost_hist)} hayalet en yakın kişiye birleştirildi)" if ghost_hist
                   else f"🔍 {len(raw_hist)} track ID'den **{len(valid_hist)}** geçerli öğrenci")

        # ════════════════════════════════════════
        #  BÖLÜM 1 — SINIF GENELİ
        # ════════════════════════════════════════
        st.markdown("---")
        st.markdown("## 📈 Sınıf Geneli")

        if cls_cols:
            tcol = "time" if "time" in df_main.columns else "t"

            # Satır 1: Donut + Radar + Bar (3 grafik yan yana)
            col_donut, col_radar, col_bar = st.columns([1.2, 1.2, 1.6])

            with col_donut:
                st.markdown("**🍩 Dağılım (Donut)**")
                fig_d = make_donut_class(cls_cols, df_main)
                if fig_d:
                    st.pyplot(fig_d, use_container_width=True)
                    plt.close(fig_d)

            with col_radar:
                st.markdown("**🕸️ Radar**")
                fig_r = make_radar(cls_cols, df_main)
                if fig_r:
                    st.pyplot(fig_r, use_container_width=True)
                    plt.close(fig_r)

            with col_bar:
                st.markdown("**📊 Ortalama Kişi**")
                fig_bar = make_class_bar(cls_cols, df_main)
                if fig_bar:
                    st.pyplot(fig_bar, use_container_width=True)
                    plt.close(fig_bar)

            # Satır 2: Zaman serisi (tam genişlik)
            st.markdown("**📉 Zaman Serisi (kişi sayısı)**")
            st.line_chart(df_main.set_index(tcol)[cls_cols], use_container_width=True)

            with st.expander("📋 Detay Tablo"):
                act_rows = []
                for cn in cls_cols:
                    if cn not in df_main.columns: continue
                    meta = CLASS_META.get(cn, DEFAULT_META)
                    pct  = round((df_main[cn]>0).sum()/max(len(df_main),1)*100, 1)
                    act_rows.append({
                        "Davranış": meta["emoji"]+" "+meta["label"],
                        "Ort Kişi": round(df_main[cn].mean(),2),
                        "Maks":     int(df_main[cn].max()),
                        "Aktif %":  pct,
                        "Tür":      "📍 Odak" if cn in FOCUS_CLASSES
                                    else ("⚠️ Uyarı" if cn in ALERT_CLASSES else "○ Nötr"),
                    })
                st.dataframe(pd.DataFrame(act_rows).sort_values("Ort Kişi",ascending=False),
                             use_container_width=True, hide_index=True)

        # ════════════════════════════════════════
        #  BÖLÜM 2 — ÖĞRENCİ ANALİZİ
        # ════════════════════════════════════════
        st.markdown("---")
        st.markdown("## 👤 Öğrenci Analizi")

        if not valid_hist:
            st.warning("⚠️ Geçerli öğrenci verisi yok (tracking açık olmalı).")
        else:
            all_ids = sorted(valid_hist.keys())

            summary = []
            for sid in all_ids:
                recs = valid_hist[sid]
                fs   = focus_score(recs)
                dom  = dominant_class(recs)
                dm   = CLASS_META.get(dom, DEFAULT_META)
                summary.append({
                    "Öğrenci":  f"#{sid}",
                    "Odak":     f"{'🟢' if fs>=65 else '🟡' if fs>=35 else '🔴'} {fs}%",
                    "_fs":      fs,
                    "Baskın":   dm["emoji"]+" "+dm["label"],
                    "⚠️ Uyarı": sum(1 for _,c in recs if c in ALERT_CLASSES),
                    "✅ Odak":  sum(1 for _,c in recs if c in FOCUS_CLASSES),
                    "Gözlem":   len(recs),
                    "Süre (s)": round(recs[-1][0]-recs[0][0],1) if len(recs)>1 else 0,
                })
            df_sum = pd.DataFrame(summary).sort_values("_fs", ascending=False)

            # Odak skoru renkli bar grafik
            st.markdown("**🎯 Odak Skoru Sıralaması**")
            fig_fb = make_focus_bar(df_sum)
            if fig_fb:
                st.pyplot(fig_fb, use_container_width=True)
                plt.close(fig_fb)

            st.dataframe(df_sum.drop(columns=["_fs"]),
                         use_container_width=True, hide_index=True)

            # ── Tekil öğrenci detay ──────────────────────────────
            st.markdown("---")
            st.markdown("### 🔍 Öğrenci Detayı")

            def fmt_id(sid):
                recs = valid_hist[sid]
                fs   = focus_score(recs)
                dom  = dominant_class(recs)
                dm   = CLASS_META.get(dom, DEFAULT_META)
                icon = "🟢" if fs>=65 else ("🟡" if fs>=35 else "🔴")
                has_snap = bool(a_snaps.get(sid))
                snap_icon = " 📸" if has_snap else ""
                return f"#{sid}  {icon} {fs}%  —  {dm['emoji']} {dm['label']}  ({len(recs)} gözlem){snap_icon}"

            sel_id = st.selectbox("Öğrenci seç:", options=all_ids,
                                  format_func=fmt_id, key="report_sel_id")

            if is_live:
                pa, pb = st.columns([1,2])
                with pa:
                    if st.button("📌 Kamerada Odakla", use_container_width=True):
                        st.session_state.focus_pinned_id = sel_id
                        st.success(f"✅ #{sel_id} odaklandı")
                with pb:
                    if st.session_state.focus_pinned_id is not None:
                        st.info(f"📌 Odaklanan: #{st.session_state.focus_pinned_id}")
                        if st.button("❌ Odağı Kaldır"):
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
            fs_lbl    = "Yüksek Odak 🟢" if fs>=65 else ("Orta Odak 🟡" if fs>=35 else "Düşük Odak 🔴")

            st.markdown(f"#### Öğrenci #{sel_id} — {fs_lbl}")
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("🎯 Odak",   f"{fs}%")
            m2.metric("💡 Baskın", dmeta["emoji"]+" "+dmeta["label"])
            m3.metric("⚠️ Uyarı", str(alert_cnt))
            m4.metric("⏱️ Süre",  f"{span}s")
            st.progress(int(fs), text=f"Odak oranı: {fs}%")

            st.markdown("---")

            # Donut + Tablo yan yana
            col_pie, col_tbl = st.columns([1, 2])
            cnt_map = Counter(c for _,c in recs)

            with col_pie:
                st.markdown("**🍩 Davranış Donut**")
                fig_pie = make_donut(cnt_map, f"#{sel_id}")
                if fig_pie:
                    st.pyplot(fig_pie, use_container_width=True)
                    plt.close(fig_pie)

            with col_tbl:
                st.markdown("**📊 Davranış Dağılımı**")
                dav_rows = []
                for cn, n in cnt_map.most_common():
                    meta = CLASS_META.get(cn, DEFAULT_META)
                    dav_rows.append({
                        "Davranış": meta["emoji"]+" "+meta["label"],
                        "Gözlem": n,
                        "%": round(n/total_obs*100,1),
                        "Tür": "📍 Odak" if cn in FOCUS_CLASSES
                               else ("⚠️ Uyarı" if cn in ALERT_CLASSES else "○ Nötr"),
                    })
                st.dataframe(pd.DataFrame(dav_rows),
                             use_container_width=True, hide_index=True)

            # Zaman şeridi
            st.markdown("**⏱️ Davranış Zaman Şeridi**")
            fig_tl = make_timeline(recs, sel_id)
            if fig_tl:
                st.pyplot(fig_tl, use_container_width=True)
                plt.close(fig_tl)

            with st.expander("📋 Tüm Zaman Kayıtları"):
                df_stu = pd.DataFrame(recs, columns=["Zaman (s)","_cls"])
                df_stu["Davranış"] = df_stu["_cls"].apply(
                    lambda c: CLASS_META.get(c,DEFAULT_META)["emoji"]
                              +" "+CLASS_META.get(c,DEFAULT_META)["label"])
                df_stu["Durum"] = df_stu["_cls"].apply(
                    lambda c: "⚠️ Uyarı" if c in ALERT_CLASSES
                              else ("✅ Odak" if c in FOCUS_CLASSES else "○ Nötr"))
                st.dataframe(df_stu[["Zaman (s)","Davranış","Durum"]],
                             use_container_width=True, hide_index=True, height=280)

            # ════════════════════════════════════════
            #  SNAPSHOT GALERİSİ — Sadece seçili öğrenci etiketli
            # ════════════════════════════════════════
            snaps_for_sel = a_snaps.get(sel_id, {})
            if snaps_for_sel:
                st.markdown("---")
                st.markdown(f"### 📸 Öğrenci #{sel_id} — Alert Kareleri")

                # Renk kodlu başlık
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
                    f'<span style="color:#5A6A88;font-size:.78rem;">Toplam {total_snaps} an • '
                    f'Diğer öğrenciler bulanıklaştırıldı • </span>'
                    f'{snap_meta_html}</div>',
                    unsafe_allow_html=True
                )

                # Sınıf bazlı sekmeler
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
                            st.info("Görsel bulunamadı.")
                            continue

                        meta_c = CLASS_META.get(cls_name, DEFAULT_META)
                        clr_c  = CLS_COLORS.get(cls_name, "#8899BB")
                        st.markdown(
                            f'<div style="background:{clr_c}15;border-left:3px solid {clr_c};'
                            f'border-radius:0 6px 6px 0;padding:6px 12px;margin-bottom:10px;'
                            f'font-size:.8rem;color:{clr_c};">'
                            f'{meta_c["emoji"]} {meta_c["label"]} — '
                            f'{len(valid_snaps)} kare yakalandı</div>',
                            unsafe_allow_html=True
                        )

                        # 3'lü grid — görselli, zaman damgalı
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
                                        use_container_width=True
                                    )
                                    # Base64 data URL — anlık indirme, sunucu bloğu yok
                                    import base64
                                    with open(snap_item["img_path"], "rb") as _sf:
                                        _b64 = base64.b64encode(_sf.read()).decode()
                                    _fname = Path(snap_item["img_path"]).name
                                    img_cols[ci].markdown(
                                        f'<a href="data:image/jpeg;base64,{_b64}" '                                        f'download="{_fname}" '                                        f'style="display:block;text-align:center;'                                        f'background:#1A2540;color:#2F8EFF;'                                        f'border:1px solid #243050;border-radius:6px;'                                        f'padding:6px;font-size:.78rem;text-decoration:none;'                                        f'margin-top:4px;">⬇️ {cap_str}</a>',
                                        unsafe_allow_html=True
                                    )

            elif not is_live:
                st.markdown("---")
                st.info(
                    f"📷 Öğrenci #{sel_id} için alert anı kaydı yok — "
                    "ya bu öğrencide uyarı tespit edilmedi, "
                    "ya da videoyu yeniden analiz edin."
                )

        # Sıfırla
        st.markdown("---")
        if st.button("🗑️ Rapor Verilerini Sıfırla"):
            st.session_state.student_history  = {}
            st.session_state.report_snapshots = []
            st.session_state.focus_pinned_id  = None
            st.rerun()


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
#  TAB 5 — ARŞİV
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
#  TAB 6 — HAKKINDA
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
