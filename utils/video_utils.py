"""
video_utils.py  —  ClassroomAI
H.264 encode helper. Sistem ffmpeg gerektirmez, PyAV kullanır.
"""
from __future__ import annotations
import cv2
import os
from pathlib import Path


# ─────────────────────────────────────────────────────────────
#  Ana encode fonksiyonu
# ─────────────────────────────────────────────────────────────
def encode_h264(src_path: str) -> str:
    """
    mp4v videoyu tarayici-uyumlu H.264 MP4'e cevirir.
    - Bozuk/yarim _h264 dosyasini siler, tekrar encode eder.
    - Basarisiz olursa orijinal yolu doner.
    """
    src = Path(src_path)
    if not src.exists():
        return src_path

    dst = Path(str(src).replace(".mp4", "_h264.mp4"))

    # Yarim/bozuk dosyayi temizle (4 KB alti)
    if dst.exists() and dst.stat().st_size < 4096:
        try:
            dst.unlink()
        except Exception:
            pass

    if dst.exists():
        return str(dst)

    try:
        _encode_pyav(str(src), str(dst))
        if dst.exists() and dst.stat().st_size > 4096:
            return str(dst)
        if dst.exists():
            dst.unlink()
    except Exception as e:
        print(f"[video_utils] PyAV encode failed: {e}")
        if dst.exists():
            try:
                dst.unlink()
            except Exception:
                pass

    # Fallback: sistem ffmpeg (PATH'te varsa)
    ret = os.system(
        f'ffmpeg -y -i "{src_path}" '
        f'-vcodec libx264 -crf 23 -preset fast '
        f'-pix_fmt yuv420p -movflags +faststart -an '
        f'"{dst}" -loglevel error'
    )
    if ret == 0 and dst.exists() and dst.stat().st_size > 4096:
        return str(dst)

    return src_path


# ─────────────────────────────────────────────────────────────
#  PyAV frame-by-frame encode  (DTS sorunu cozulmus)
# ─────────────────────────────────────────────────────────────
def _encode_pyav(src: str, dst: str) -> None:
    """
    OpenCV ile frame okur, PyAV ile H.264 yazar.
    PTS/DTS tamamen manuel sayac -- 'non-monotonic dts' hatasi olmaz.
    """
    import av

    # FPS ve boyut bilgisini al
    cap_probe = cv2.VideoCapture(src)
    fps   = cap_probe.get(cv2.CAP_PROP_FPS) or 25.0
    w     = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_probe.release()

    if w == 0 or h == 0:
        raise RuntimeError(f"Could not read dimensions from: {src}")

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"cv2 cannot open: {src}")

    out_c = av.open(dst, "w", format="mp4")
    enc   = out_c.add_stream("libx264", rate=int(round(fps)))
    enc.width   = w
    enc.height  = h
    enc.pix_fmt = "yuv420p"
    enc.options = {"crf": "23", "preset": "fast", "movflags": "+faststart"}

    pts = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame = frame.reformat(format="yuv420p")
        frame.pts = pts
        frame.dts = pts
        pts += 1
        for pkt in enc.encode(frame):
            out_c.mux(pkt)

    # encoder flush
    for pkt in enc.encode(None):
        out_c.mux(pkt)

    cap.release()
    out_c.close()


# ─────────────────────────────────────────────────────────────
#  Yardimci fonksiyonlar
# ─────────────────────────────────────────────────────────────
def make_video_writer(out_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """mp4v VideoWriter -- her platformda calisir."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(out_path, fourcc, fps, (width, height))


def video_bytes_for_streamlit(path: str) -> bytes | None:
    """H.264'e cevirerek bytes doner; st.video(bytes) icin kullan."""
    play = encode_h264(path)
    try:
        with open(play, "rb") as f:
            return f.read()
    except Exception:
        return None
