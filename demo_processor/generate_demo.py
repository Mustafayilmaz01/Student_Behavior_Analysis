"""
ClassroomAI — Sentetik Demo Video Oluşturucu
Gerçek kamera olmadan test amaçlı demo video üretir.
"""

import cv2
import numpy as np
import os
import sys
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def draw_person(frame, cx, cy, state="normal", label=""):
    """Basit çubuk adam çiz — durum bazlı renk"""
    colors = {
        "normal": (60, 200, 80),
        "sleeping": (60, 60, 220),
        "hand_raised": (0, 200, 240),
        "looking_away": (60, 130, 220),
    }
    color = colors.get(state, (200, 200, 200))

    # Kafa (daire)
    cv2.circle(frame, (cx, cy - 50), 22, color, 2)

    # Gövde
    cv2.line(frame, (cx, cy - 28), (cx, cy + 30), color, 2)

    if state == "sleeping":
        # Öne eğik baş
        cv2.circle(frame, (cx + 10, cy - 38), 22, color, 2)
        # ZZZ
        for i, z in enumerate("ZZZ"):
            cv2.putText(frame, z, (cx + 30 + i * 10, cy - 60 - i * 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 255), 1)
    elif state == "hand_raised":
        # Sağ kol yukarı
        cv2.line(frame, (cx, cy - 10), (cx + 35, cy - 55), color, 2)
        cv2.line(frame, (cx, cy - 10), (cx - 20, cy + 20), color, 2)
    elif state == "looking_away":
        # Kafa yana döndü
        cv2.line(frame, (cx, cy - 28), (cx + 15, cy - 15), (200, 150, 50), 2)
    else:
        # Normal kollar
        cv2.line(frame, (cx, cy - 10), (cx + 25, cy + 15), color, 2)
        cv2.line(frame, (cx, cy - 10), (cx - 25, cy + 15), color, 2)

    # Bacaklar
    cv2.line(frame, (cx, cy + 30), (cx - 15, cy + 70), color, 2)
    cv2.line(frame, (cx, cy + 30), (cx + 15, cy + 70), color, 2)

    # Etiket
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(frame, (cx - tw//2 - 4, cy - 82), (cx + tw//2 + 4, cy - 72 + th), (20, 20, 30), -1)
        cv2.putText(frame, label, (cx - tw//2, cy - 73 + th),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def generate_demo_video(output_path: str, duration_sec: int = 30, fps: int = 25):
    """Sentetik sınıf demo videosu oluştur"""
    w, h = 960, 540
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    total_frames = duration_sec * fps

    # Öğrenci pozisyonları (5 öğrenci)
    positions = [
        (160, 300), (320, 300), (480, 300),
        (240, 420), (400, 420)
    ]

    states_schedule = {
        # frame aralıkları: (başlangıç, bitiş, öğrenci_idx, durum)
        0:   [(0, "normal"), (1, "normal"), (2, "normal"), (3, "normal"), (4, "normal")],
        150: [(0, "sleeping"), (1, "normal"), (2, "normal"), (3, "normal"), (4, "normal")],
        300: [(0, "sleeping"), (1, "hand_raised"), (2, "normal"), (3, "normal"), (4, "normal")],
        450: [(0, "normal"), (1, "hand_raised"), (2, "looking_away"), (3, "normal"), (4, "normal")],
        600: [(0, "normal"), (1, "normal"), (2, "looking_away"), (3, "sleeping"), (4, "hand_raised")],
        450*2: [(0, "normal"), (1, "normal"), (2, "normal"), (3, "normal"), (4, "normal")],
    }

    def get_states(frame_idx):
        current_key = 0
        for k in sorted(states_schedule.keys()):
            if frame_idx >= k:
                current_key = k
        return states_schedule[current_key]

    state_labels = {
        "normal": "Normal",
        "sleeping": "UYUYOR 😴",
        "hand_raised": "EL KALDIRDI 🙋",
        "looking_away": "FARKLI YÖN 👀",
    }

    for fi in range(total_frames):
        # Arka plan
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (18, 22, 32)

        # Sınıf zemin çizgisi
        cv2.line(frame, (0, 460), (w, 460), (35, 42, 60), 1)
        cv2.line(frame, (0, 200), (w, 200), (25, 32, 50), 1)

        # Tahta simülasyonu
        cv2.rectangle(frame, (300, 30), (680, 160), (40, 50, 70), -1)
        cv2.rectangle(frame, (300, 30), (680, 160), (60, 80, 100), 2)
        cv2.putText(frame, "CLASSROOM AI - DEMO", (320, 100),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (180, 200, 230), 1)

        # Öğretmen masası
        cv2.rectangle(frame, (820, 350), (950, 460), (40, 50, 70), -1)
        cv2.rectangle(frame, (820, 350), (950, 460), (60, 80, 100), 2)
        cv2.putText(frame, "OGRETMEN", (828, 415),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 140, 160), 1)

        # Animasyon: hafif titreşim
        t = fi / fps
        wave = math.sin(t * 2) * 2

        states = get_states(fi)

        for idx, (state_idx, state) in enumerate(states):
            cx, cy_base = positions[idx]
            cy = int(cy_base + wave * (idx % 2))
            label = state_labels.get(state, "")
            draw_person(frame, cx, cy, state, label)

        # HUD paneli
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (260, 140), (15, 18, 28), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        sleeping_n = sum(1 for _, s in states if s == "sleeping")
        hand_n = sum(1 for _, s in states if s == "hand_raised")
        away_n = sum(1 for _, s in states if s == "looking_away")

        cv2.putText(frame, "CLASSROOM AI", (18, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 180, 220), 1)
        cv2.line(frame, (18, 37), (248, 37), (40, 50, 70), 1)
        cv2.putText(frame, f"Toplam   : 5", (18, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (200, 200, 200), 1)
        cv2.putText(frame, f"Uyuyan   : {sleeping_n}", (18, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (80, 80, 220), 1)
        cv2.putText(frame, f"El Kaldir: {hand_n}", (18, 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 200, 220), 1)
        cv2.putText(frame, f"Frkl Yon : {away_n}", (18, 112),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (80, 140, 200), 1)
        ts = f"{int(t//60):02d}:{int(t%60):02d}"
        cv2.putText(frame, ts, (18, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 70, 90), 1)

        # DEMO etiketi
        cv2.putText(frame, "[ SENTETIK DEMO ]", (w - 200, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (50, 60, 80), 1)

        writer.write(frame)

        if fi % 50 == 0:
            print(f"  Demo video: {fi}/{total_frames} ({fi/total_frames*100:.0f}%)", end="\r")

    writer.release()
    print(f"\n✅ Demo video oluşturuldu: {output_path}")
    return output_path


if __name__ == "__main__":
    out_dir = Path(__file__).parent.parent / "outputs" / "demo_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / "sample_classroom_demo.mp4")
    generate_demo_video(out_path, duration_sec=30)
    print(f"Dosya: {out_path}")
