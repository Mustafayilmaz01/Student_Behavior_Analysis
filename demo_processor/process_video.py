"""
ClassroomAI - Demo Video İşleyici
Bir video dosyasını işleyerek analiz sonuçlarını kaydeder.
Kullanım: python demo_processor/process_video.py --input video.mp4
"""

import cv2
import numpy as np
import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

# Üst dizini path'e ekle
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.detector import ClassroomDetector


def create_summary_frame(stats_history: list, total_frames: int, fps: float) -> np.ndarray:
    """İşlem sonu özet frame oluştur"""
    w, h = 960, 540
    summary = np.zeros((h, w, 3), dtype=np.uint8)
    summary[:] = (15, 15, 25)

    # Başlık
    cv2.putText(summary, "CLASSROOM AI - ANALIZ OZETI", (40, 55),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.line(summary, (40, 70), (920, 70), (40, 40, 60), 2)

    if not stats_history:
        return summary

    # İstatistikler
    sleeping_list = [s["sleeping"] for s in stats_history]
    hand_list = [s["hand_raised"] for s in stats_history]
    away_list = [s["looking_away"] for s in stats_history]
    total_list = [s["total"] for s in stats_history]

    max_sleep = max(sleeping_list) if sleeping_list else 0
    max_hand = max(hand_list) if hand_list else 0
    max_away = max(away_list) if away_list else 0
    avg_total = np.mean(total_list) if total_list else 0

    sleep_pct = (sum(1 for x in sleeping_list if x > 0) / len(sleeping_list) * 100) if sleeping_list else 0
    away_pct = (sum(1 for x in away_list if x > 0) / len(away_list) * 100) if away_list else 0

    duration = total_frames / fps if fps > 0 else 0
    mins, secs = divmod(int(duration), 60)

    # Özet kartlar
    cards = [
        ("Video Suresi", f"{mins:02d}:{secs:02d}", (100, 100, 100)),
        ("Ort. Ogrenci", f"{avg_total:.1f}", (100, 200, 100)),
        ("Max Uyuyan", str(max_sleep), (60, 60, 200)),
        ("Max El Kaldiran", str(max_hand), (60, 200, 200)),
        ("Max Farkli Yon", str(max_away), (60, 120, 200)),
        ("Uyuma Orani", f"%{sleep_pct:.1f}", (80, 80, 220)),
        ("Dikkat Kaybi", f"%{away_pct:.1f}", (80, 140, 200)),
    ]

    cols = 4
    card_w, card_h = 200, 90
    start_x, start_y = 40, 100
    for idx, (title, value, color) in enumerate(cards):
        row = idx // cols
        col = idx % cols
        cx = start_x + col * (card_w + 20)
        cy = start_y + row * (card_h + 20)
        cv2.rectangle(summary, (cx, cy), (cx + card_w, cy + card_h), (30, 30, 45), -1)
        cv2.rectangle(summary, (cx, cy), (cx + card_w, cy + card_h), color, 1)
        cv2.putText(summary, title, (cx + 10, cy + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(summary, value, (cx + 10, cy + 68),
                    cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2, cv2.LINE_AA)

    # Zaman serisi grafik (basit)
    chart_y = 310
    chart_h = 160
    chart_x = 40
    chart_w = 880
    cv2.rectangle(summary, (chart_x, chart_y), (chart_x + chart_w, chart_y + chart_h),
                  (25, 25, 40), -1)
    cv2.putText(summary, "Zaman Serisi Grafigi", (chart_x + 10, chart_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    n = len(sleeping_list)
    if n > 1:
        max_val = max(max(sleeping_list + [1]), max(hand_list + [1]), max(away_list + [1]))
        for series, color, label in [
            (sleeping_list, (60, 60, 220), "Uyuyan"),
            (hand_list, (0, 200, 220), "El Kaldir"),
            (away_list, (60, 140, 200), "Farkli Yon"),
        ]:
            pts = []
            for i, val in enumerate(series):
                px = chart_x + int(i / (n - 1) * (chart_w - 20)) + 10
                py = chart_y + chart_h - 20 - int(val / max(max_val, 1) * (chart_h - 40))
                pts.append((px, py))
            for i in range(len(pts) - 1):
                cv2.line(summary, pts[i], pts[i + 1], color, 2)
            # Legend
            lx = chart_x + 10 + [0, 120, 240][["Uyuyan", "El Kaldir", "Farkli Yon"].index(label)]
            cv2.line(summary, (lx, chart_y + chart_h - 5), (lx + 30, chart_y + chart_h - 5), color, 2)
            cv2.putText(summary, label, (lx + 35, chart_y + chart_h - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(summary, f"Olusturma: {ts}", (40, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)

    return summary


def process_video(input_path: str, output_dir: str = "outputs/demo_results",
                  show_progress: bool = True) -> dict:
    """
    Video dosyasını işle.
    Returns: İstatistik sözlüğü
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Video açılamadı: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Çıktı dosyaları
    base_name = Path(input_path).stem
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_video_path = os.path.join(output_dir, f"{base_name}_analyzed_{ts_str}.mp4")
    out_json_path = os.path.join(output_dir, f"{base_name}_stats_{ts_str}.json")

    # Video yazıcı
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (orig_w, orig_h))

    detector = ClassroomDetector()

    stats_history = []
    frame_idx = 0
    start_time = time.time()

    print(f"\n🎬 Video işleniyor: {input_path}")
    print(f"   Çözünürlük: {orig_w}x{orig_h} | FPS: {fps:.1f} | Kare: {total_frames}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Her 3 frame'de bir işle (hız için)
        if frame_idx % 3 == 0:
            annotated, analysis = detector.analyze_frame(frame)
        else:
            annotated = frame

        writer.write(annotated)

        # İstatistik kaydet (her 10 frame)
        if frame_idx % 10 == 0:
            stats_history.append({
                "frame": frame_idx,
                "time": round(frame_idx / fps, 2),
                "total": analysis.total_students if frame_idx % 3 == 0 else 0,
                "sleeping": analysis.sleeping_count if frame_idx % 3 == 0 else 0,
                "hand_raised": analysis.hand_raised_count if frame_idx % 3 == 0 else 0,
                "looking_away": analysis.looking_away_count if frame_idx % 3 == 0 else 0,
            })

        if show_progress and frame_idx % 30 == 0:
            pct = (frame_idx / max(total_frames, 1)) * 100
            elapsed = time.time() - start_time
            eta = (elapsed / max(frame_idx, 1)) * (total_frames - frame_idx)
            print(f"   [{pct:5.1f}%] Kare {frame_idx}/{total_frames} | ETA: {eta:.0f}s", end="\r")

        frame_idx += 1

    cap.release()
    writer.release()

    # Özet frame ekle
    summary_frame = create_summary_frame(stats_history, frame_idx, fps)
    summary_path = os.path.join(output_dir, f"{base_name}_summary_{ts_str}.jpg")
    cv2.imwrite(summary_path, summary_frame)

    # JSON kaydet
    result = {
        "input_file": input_path,
        "output_video": out_video_path,
        "summary_image": summary_path,
        "processed_at": ts_str,
        "video_info": {
            "fps": fps,
            "total_frames": frame_idx,
            "duration_sec": round(frame_idx / fps, 2),
            "resolution": f"{orig_w}x{orig_h}"
        },
        "statistics": {
            "avg_students": round(np.mean([s["total"] for s in stats_history]) if stats_history else 0, 2),
            "max_sleeping": max((s["sleeping"] for s in stats_history), default=0),
            "max_hand_raised": max((s["hand_raised"] for s in stats_history), default=0),
            "max_looking_away": max((s["looking_away"] for s in stats_history), default=0),
            "sleep_frame_ratio": round(
                sum(1 for s in stats_history if s["sleeping"] > 0) / max(len(stats_history), 1), 3
            ),
        },
        "timeline": stats_history
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    elapsed_total = time.time() - start_time
    print(f"\n✅ İşlem tamamlandı! ({elapsed_total:.1f}s)")
    print(f"   📹 Video : {out_video_path}")
    print(f"   📊 JSON  : {out_json_path}")
    print(f"   🖼️  Özet  : {summary_path}")

    return result


def process_image(input_path: str, output_dir: str = "outputs/demo_results") -> dict:
    """Tek görüntüyü işle"""
    os.makedirs(output_dir, exist_ok=True)

    frame = cv2.imread(input_path)
    if frame is None:
        raise ValueError(f"Görüntü açılamadı: {input_path}")

    detector = ClassroomDetector()
    annotated, analysis = detector.analyze_frame(frame)

    base_name = Path(input_path).stem
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_img_path = os.path.join(output_dir, f"{base_name}_analyzed_{ts_str}.jpg")
    cv2.imwrite(out_img_path, annotated)

    result = {
        "input_file": input_path,
        "output_image": out_img_path,
        "processed_at": ts_str,
        "detections": {
            "total_students": analysis.total_students,
            "sleeping": analysis.sleeping_count,
            "hand_raised": analysis.hand_raised_count,
            "looking_away": analysis.looking_away_count,
        },
        "alerts": analysis.alert_messages,
        "students": [
            {
                "id": s.student_id,
                "status": s.status_label,
                "ear": s.ear_score,
                "head_pitch": s.head_pitch,
                "head_yaw": s.head_yaw,
            }
            for s in analysis.students
        ]
    }

    print(f"\n✅ Görüntü işlendi!")
    print(f"   Öğrenci: {analysis.total_students} | Uyuyan: {analysis.sleeping_count} | "
          f"El: {analysis.hand_raised_count} | Farklı yön: {analysis.looking_away_count}")

    return result


# ─── CLI arayüzü ───
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ClassroomAI - Demo Video/Görüntü İşleyici"
    )
    parser.add_argument("--input", required=True, help="Giriş dosyası (video veya görüntü)")
    parser.add_argument("--output-dir", default="outputs/demo_results",
                        help="Çıktı klasörü")
    parser.add_argument("--type", choices=["auto", "video", "image"],
                        default="auto", help="Dosya türü")
    args = parser.parse_args()

    ext = Path(args.input).suffix.lower()
    is_video = ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]

    if args.type == "video" or (args.type == "auto" and is_video):
        result = process_video(args.input, args.output_dir)
    else:
        result = process_image(args.input, args.output_dir)

    print("\nSonuç:")
    print(json.dumps(result.get("statistics", result.get("detections", {})),
                     ensure_ascii=False, indent=2))
