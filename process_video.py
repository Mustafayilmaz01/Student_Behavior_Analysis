"""
ClassroomAI — Offline Video İşleyici
=====================================
Kullanım:
    python process_video.py video.mp4
    python process_video.py video.mp4 --model best.pt
    python process_video.py video.mp4 --model best.pt --skip 2 --conf 0.35
    python process_video.py *.mp4 --model best.pt          # toplu işleme
    python process_video.py video.mp4 --no-preview         # önizleme kapalı

Çıktılar (video ile aynı klasörde):
    video_annotated.mp4   — anotasyonlu video
    video_stats.json      — kare bazlı istatistikler
    video_report.txt      — okunabilir özet rapor
"""

from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
from datetime import datetime, timedelta

import cv2
import numpy as np

# ── utils klasörünü path'e ekle ───────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

try:
    from utils.yolo_detector import HybridDetector, CLASS_META, DEFAULT_META
except ImportError:
    try:
        from yolo_detector import HybridDetector, CLASS_META, DEFAULT_META
    except ImportError:
        print("[HATA] yolo_detector.py bulunamadı.")
        print("       Bu scripti ClassroomAI proje klasörüne koyun.")
        sys.exit(1)


# ═══════════════════════════════════════════════════════════════
#  Yardımcı: ilerleme çubuğu (terminal)
# ═══════════════════════════════════════════════════════════════

def _bar(done: int, total: int, width: int = 40) -> str:
    pct  = done / max(total, 1)
    fill = int(pct * width)
    bar  = "█" * fill + "░" * (width - fill)
    return f"[{bar}] {pct*100:5.1f}%"


def _fmt_time(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))


# ═══════════════════════════════════════════════════════════════
#  Tek video işleme
# ═══════════════════════════════════════════════════════════════

def process_video(
    input_path: str,
    detector: HybridDetector,
    skip: int        = 2,
    preview: bool    = True,
    preview_scale: float = 0.5,
    out_dir: str | None  = None,
    h264: bool       = True,
) -> dict:
    """
    Videoyu işler, annotated video + JSON + TXT rapor yazar.
    Döner: sonuç sözlüğü (yollar + istatistikler)
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Video bulunamadı: {src}")

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = src.stem

    if out_dir:
        dst = Path(out_dir)
    else:
        # Varsayilan: proje kokündeki outputs/<video_adi>_<zaman_etiketi>/
        dst = ROOT / "outputs" / f"{stem}_{ts}"

    dst.mkdir(parents=True, exist_ok=True)

    out_video = dst / f"{stem}_annotated.mp4"
    out_json  = dst / f"{stem}_stats.json"
    out_txt   = dst / f"{stem}_report.txt"

    # ── Video bilgisi ─────────────────────────────────────────
    cap  = cv2.VideoCapture(str(src))
    fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tot  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    dur_str = _fmt_time(tot / fps)
    print(f"\n{'─'*60}")
    print(f"  Dosya   : {src.name}")
    print(f"  Boyut   : {W}×{H}  |  FPS: {fps:.1f}  |  Süre: {dur_str}")
    print(f"  Kareler : {tot}  |  Skip: {skip}  |  Çıktı: {dst.name}/")
    print(f"{'─'*60}")

    # ── Writer ────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, fps, (W, H))

    # ── Önizleme penceresi ────────────────────────────────────
    win_name = f"ClassroomAI — {src.name}"
    if preview:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name,
                         int(W * preview_scale),
                         int(H * preview_scale))

    # ── Döngü ─────────────────────────────────────────────────
    cap      = cv2.VideoCapture(str(src))
    hist     = []          # kare bazlı istatistik
    fi       = 0           # işlenen kare sayacı
    last_res = None
    t0       = time.time()

    # Detector smooth state'ini sıfırla (yeni video = yeni oturum)
    detector._bbox_smooth.clear()
    detector._count_hist.clear()
    detector._dur_start.clear()
    detector._sf.clear()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Frame atlama: sadece skip'in katlarında analiz et
        if fi % skip == 0:
            ann, res = detector.analyze_frame(frame)
            last_res = res
        else:
            ann  = frame.copy()
            res  = last_res

        writer.write(ann)

        # Terminal ilerleme çubuğu
        if fi % max(1, tot // 100) == 0:
            elapsed = time.time() - t0
            fps_proc = fi / max(elapsed, 0.01)
            eta      = (tot - fi) / max(fps_proc, 0.01)
            bar      = _bar(fi, tot)
            total_p  = res.total if res else 0
            print(f"\r  {bar}  {fi}/{tot}  "
                  f"proc:{fps_proc:.0f}fps  ETA:{_fmt_time(eta)}  "
                  f"kişi:{total_p}   ",
                  end="", flush=True)

        # İstatistik kaydı (her 5 işlenmiş kare)
        if res and fi % (skip * 5) == 0:
            row = {
                "frame": fi,
                "time":  round(fi / fps, 2),
                "total": res.total,
            }
            row.update(res.by_class)
            hist.append(row)

        # Önizleme
        if preview:
            small = cv2.resize(ann, (int(W * preview_scale),
                                     int(H * preview_scale)))
            cv2.imshow(win_name, small)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:   # Q veya ESC → dur
                print("\n  [Kullanıcı durdurdu]")
                break

        fi += 1

    cap.release()
    writer.release()
    if preview:
        cv2.destroyWindow(win_name)

    elapsed_total = time.time() - t0
    print(f"\r  {_bar(tot, tot)}  Tamamlandı!  "
          f"Süre: {_fmt_time(elapsed_total)}             ")

    # ── H264 dönüşümü (tarayıcıda oynatmak için) ─────────────
    h264_path = None
    if h264:
        h264_p = dst / f"{stem}_annotated_h264.mp4"
        ret_code = os.system(
            f'ffmpeg -y -i "{out_video}" -vcodec libx264 -crf 22 '
            f'-preset fast "{h264_p}" -loglevel quiet 2>/dev/null'
        )
        if ret_code == 0 and h264_p.exists():
            h264_path = str(h264_p)
            print(f"  H264    : {h264_p.name}")
        else:
            print("  H264    : ffmpeg bulunamadı, mp4v olarak kaydedildi")

    # ── İstatistik hesapla ────────────────────────────────────
    stats = _compute_stats(hist, fi, fps, elapsed_total)

    # ── JSON kaydet ───────────────────────────────────────────
    json_data = {
        "file":          str(src),
        "processed_at":  ts,
        "video_info":    {"fps": fps, "width": W, "height": H,
                          "duration_s": round(tot/fps, 1),
                          "total_frames": tot},
        "processing":    {"skip": skip, "processed_frames": fi,
                          "elapsed_s": round(elapsed_total, 1)},
        "summary":       stats,
        "timeline":      hist,
    }
    with open(out_json, "w", encoding="utf-8") as jf:
        json.dump(json_data, jf, indent=2, ensure_ascii=False)

    # ── TXT rapor kaydet ──────────────────────────────────────
    _write_report(out_txt, src, json_data, stats)

    # ── Özet ekrana bas ───────────────────────────────────────
    _print_summary(src, stats, out_video, out_json, out_txt, h264_path)

    return {
        "video":    str(out_video),
        "h264":     h264_path,
        "json":     str(out_json),
        "report":   str(out_txt),
        "stats":    stats,
        "frames":   fi,
    }


# ═══════════════════════════════════════════════════════════════
#  İstatistik hesaplama
# ═══════════════════════════════════════════════════════════════

def _compute_stats(hist: list, total_frames: int, fps: float,
                   elapsed: float) -> dict:
    if not hist:
        return {}

    all_cls = set()
    for row in hist:
        all_cls.update(k for k in row if k not in ("frame","time","total"))

    stats: dict = {
        "total_frames":    total_frames,
        "duration_s":      round(total_frames / max(fps, 1), 1),
        "elapsed_s":       round(elapsed, 1),
        "classes":         {},
    }

    for cn in sorted(all_cls):
        vals     = [r.get(cn, 0) for r in hist]
        nonzero  = [v for v in vals if v > 0]
        active_s = len(nonzero) / max(len(hist), 1) * stats["duration_s"]
        stats["classes"][cn] = {
            "max":       max(vals),
            "avg":       round(sum(vals) / max(len(vals), 1), 2),
            "active_s":  round(active_s, 1),
            "active_pct": round(len(nonzero) / max(len(vals), 1) * 100, 1),
        }

    return stats


# ═══════════════════════════════════════════════════════════════
#  TXT rapor
# ═══════════════════════════════════════════════════════════════

def _write_report(path: Path, src: Path, data: dict, stats: dict):
    vi   = data["video_info"]
    proc = data["processing"]
    lines = [
        "=" * 60,
        "  ClassroomAI — Video Analiz Raporu",
        "=" * 60,
        f"  Dosya       : {src.name}",
        f"  Tarih       : {data['processed_at']}",
        f"  Boyut       : {vi['width']}×{vi['height']}  FPS:{vi['fps']:.1f}",
        f"  Süre        : {_fmt_time(vi['duration_s'])}  ({vi['total_frames']} kare)",
        f"  İşleme Süresi: {_fmt_time(proc['elapsed_s'])}",
        "",
        "─" * 60,
        "  SINIF BAZLI ÖZET",
        "─" * 60,
    ]

    for cn, s in stats.get("classes", {}).items():
        meta  = CLASS_META.get(cn, DEFAULT_META)
        label = meta["label"]
        emoji = meta["emoji"]
        lines.append(
            f"  {emoji} {label:<22} "
            f"max:{s['max']:>3}  ort:{s['avg']:>5.1f}  "
            f"aktif:{s['active_pct']:>5.1f}%  ({s['active_s']:.0f}s)"
        )

    lines += ["", "=" * 60]
    path.write_text("\n".join(lines), encoding="utf-8")


# ═══════════════════════════════════════════════════════════════
#  Terminal özet
# ═══════════════════════════════════════════════════════════════

def _print_summary(src, stats, out_video, out_json, out_txt, h264_path):
    print(f"\n{'═'*60}")
    print(f"  ✅  {src.name}  işlendi")
    print(f"{'─'*60}")
    for cn, s in stats.get("classes", {}).items():
        meta = CLASS_META.get(cn, DEFAULT_META)
        bar  = "█" * min(int(s["active_pct"] / 5), 20)
        print(f"  {meta['emoji']} {meta['label']:<22} "
              f"{bar:<20} {s['active_pct']:>5.1f}%  "
              f"max:{s['max']}  ort:{s['avg']:.1f}")
    print(f"{'─'*60}")
    print(f"  📹  {Path(out_video).name}")
    if h264_path:
        print(f"  📹  {Path(h264_path).name}  (H264)")
    print(f"  📊  {Path(out_json).name}")
    print(f"  📄  {Path(out_txt).name}")
    print(f"{'═'*60}\n")


# ═══════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ClassroomAI — Offline Video İşleyici",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnekler:
  python process_video.py ders.mp4
  python process_video.py ders.mp4 --model best.pt --skip 1
  python process_video.py ders.mp4 --out ./cikti --no-h264
  python process_video.py *.mp4 --model best.pt --no-preview
        """,
    )
    p.add_argument("videos",        nargs="+", help="İşlenecek video dosyası/ları")
    p.add_argument("--model",       default=None,
                   help="YOLOv8 .pt model yolu (yoksa COCO/Haar kullanılır)")
    p.add_argument("--skip",        type=int,   default=2,
                   help="Her N. kare analiz edilir (varsayılan: 2)")
    p.add_argument("--conf",        type=float, default=0.35,
                   help="YOLO güven eşiği (varsayılan: 0.35)")
    p.add_argument("--iou",         type=float, default=0.45,
                   help="YOLO IOU eşiği (varsayılan: 0.45)")
    p.add_argument("--out",         default=None,
                   help="Çıktı klasörü (varsayılan: video ile aynı klasör)")
    p.add_argument("--no-preview",  action="store_true",
                   help="OpenCV önizleme penceresini açma")
    p.add_argument("--no-tracking", action="store_true",
                   help="YOLO takibini kapat (sadece detect)")
    p.add_argument("--no-h264",     action="store_true",
                   help="ffmpeg H264 dönüşümünü atla")
    p.add_argument("--scale",       type=float, default=0.5,
                   help="Önizleme penceresi ölçeği (varsayılan: 0.5)")
    return p


def main():
    parser = build_parser()
    args   = parser.parse_args()

    # ── glob genişletme (*.mp4 gibi) ──────────────────────────
    import glob
    video_paths = []
    for pattern in args.videos:
        expanded = glob.glob(pattern)
        if expanded:
            video_paths.extend(expanded)
        else:
            video_paths.append(pattern)   # var mı yok mu sonra kontrol

    video_paths = [p for p in video_paths
                   if Path(p).suffix.lower()
                   in {".mp4",".avi",".mov",".mkv",".webm"}]

    if not video_paths:
        print("[HATA] Geçerli video dosyası bulunamadı.")
        sys.exit(1)

    # ── Detector yükle ────────────────────────────────────────
    print(f"\n  Model yükleniyor…  ({args.model or 'otomatik'})")
    detector = HybridDetector(
        custom_model_path=args.model,
        use_tracking=not args.no_tracking,
    )
    detector.YOLO_CONF  = args.conf
    detector.IOU_THRESH = args.iou

    # ── Videoları işle ────────────────────────────────────────
    results = []
    for i, vp in enumerate(video_paths, 1):
        print(f"\n  [{i}/{len(video_paths)}] {Path(vp).name}")
        try:
            r = process_video(
                input_path    = vp,
                detector      = detector,
                skip          = args.skip,
                preview       = not args.no_preview,
                preview_scale = args.scale,
                out_dir       = args.out,
                h264          = not args.no_h264,
            )
            results.append(r)
        except FileNotFoundError as e:
            print(f"  [ATLA] {e}")
        except Exception as e:
            print(f"  [HATA] {e}")
            import traceback; traceback.print_exc()

    # ── Genel özet ────────────────────────────────────────────
    if len(results) > 1:
        print(f"\n{'═'*60}")
        print(f"  Toplu işleme tamamlandı: {len(results)}/{len(video_paths)} video")
        for r in results:
            print(f"  ✓ {Path(r['video']).name}")
        print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
