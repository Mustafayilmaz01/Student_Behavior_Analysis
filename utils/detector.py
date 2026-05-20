"""
ClassroomAI — Core Detection Engine  (Windows-Safe Edition)
=============================================================
Uyuyan, el kaldıran ve farklı yöne bakan öğrencileri tespit eder.

MediaPipe uyumluluk katmanı (öncelik sırasıyla):
  1. mp.solutions.*            — standart API (çoğu sürüm)
  2. mediapipe.python.solutions — bazı 0.10.x Windows build'leri
  3. OpenCV Haar Cascade Lite   — MediaPipe hiç yoksa
"""

from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass, field
import time

# ══════════════════════════════════════════════════════════════
#  MediaPipe Uyumluluk Katmanı
# ══════════════════════════════════════════════════════════════

import mediapipe as mp

_MODE = "none"  # "solutions" | "python_solutions" | "none"

# Yol 1 — Standart API
try:
    _test = mp.solutions.face_mesh
    _MODE = "solutions"
except AttributeError:
    pass

# Yol 2 — python.solutions (bazı 0.10.x Windows build'leri)
if _MODE == "none":
    try:
        from mediapipe.python import solutions as _py_sol   # type: ignore

        class _Bridge:
            face_mesh      = _py_sol.face_mesh
            pose           = _py_sol.pose
            face_detection = _py_sol.face_detection
            drawing_utils  = _py_sol.drawing_utils

        mp.solutions = _Bridge()  # type: ignore
        _MODE = "solutions"
        print("[ClassroomAI] mp.solutions → mediapipe.python.solutions üzerinden yüklendi.")
    except Exception:
        pass

# Yol 3 — doğrudan alt modüller
if _MODE == "none":
    try:
        from mediapipe.python.solutions import face_mesh      as _fm   # type: ignore
        from mediapipe.python.solutions import pose           as _po   # type: ignore
        from mediapipe.python.solutions import face_detection as _fd   # type: ignore
        from mediapipe.python.solutions import drawing_utils  as _du   # type: ignore

        class _Bridge2:
            face_mesh      = _fm
            pose           = _po
            face_detection = _fd
            drawing_utils  = _du

        mp.solutions = _Bridge2()  # type: ignore
        _MODE = "solutions"
        print("[ClassroomAI] mp.solutions → alt modüllerden köprülendi.")
    except Exception as _err:
        print(f"[ClassroomAI] MediaPipe solutions tamamen yüklenemedi ({_err}).")
        print("[ClassroomAI] OpenCV Lite moduna geçiliyor.")

_HAS_MP = (_MODE == "solutions")


# ══════════════════════════════════════════════════════════════
#  Veri Yapıları
# ══════════════════════════════════════════════════════════════

@dataclass
class StudentState:
    student_id: int
    bbox: tuple  # (x1, y1, x2, y2)

    is_sleeping:  bool = False
    hand_raised:  bool = False
    looking_away: bool = False

    ear_score:   float = 0.0
    head_pitch:  float = 0.0
    head_yaw:    float = 0.0
    hand_height: float = 0.0

    sleep_duration:      float = 0.0
    hand_raise_duration: float = 0.0
    away_duration:       float = 0.0

    status_color: tuple = (0, 255, 0)   # BGR
    status_label: str   = "Normal"


@dataclass
class FrameAnalysis:
    timestamp:         float
    total_students:    int
    sleeping_count:    int
    hand_raised_count: int
    looking_away_count: int
    students:          list
    alert_messages:    list = field(default_factory=list)


# ══════════════════════════════════════════════════════════════
#  OpenCV Lite Yedek Dedektörü
#  (MediaPipe tamamen kullanılamıyorsa devreye girer)
# ══════════════════════════════════════════════════════════════

class _LiteDetector:
    """Sadece OpenCV Haar Cascade kullanan basit dedektör."""

    def __init__(self):
        self._face_cas = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._eye_cas = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        self._sf: dict = {}   # sleep frame sayacı
        self._ss: dict = {}   # sleep start
        self._as: dict = {}   # away start

    # ── yardımcılar ──────────────────────────────────────────

    def _hud(self, frame, students, W, H):
        total = len(students)
        sl = sum(1 for s in students if s.is_sleeping)
        aw = sum(1 for s in students if s.looking_away)
        ov = frame.copy()
        cv2.rectangle(ov, (10,10), (255,115), (15,15,20), -1)
        cv2.addWeighted(ov, 0.78, frame, 0.22, 0, frame)
        cv2.putText(frame, "CLASSROOM AI [Lite]", (18,32),
                    cv2.FONT_HERSHEY_DUPLEX, 0.54, (0,200,255), 1, cv2.LINE_AA)
        cv2.line(frame, (18,38), (248,38), (50,60,75), 1)
        rows = [
            (f"Toplam    : {total}", (200,200,200)),
            (f"Uyuyan    : {sl}",    (70,70,230)),
            (f"Farkli Yon: {aw}",    (210,110,0)),
        ]
        for j,(txt,col) in enumerate(rows):
            cv2.putText(frame, txt, (18, 56+j*20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.47, col, 1, cv2.LINE_AA)
        cv2.putText(frame, time.strftime("%H:%M:%S"), (W-88,H-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140,140,140), 1, cv2.LINE_AA)

    # ── ana analiz ───────────────────────────────────────────

    def analyze_frame(self, frame: np.ndarray):
        H, W = frame.shape[:2]
        ann  = frame.copy()
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        faces = self._face_cas.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(40,40), flags=cv2.CASCADE_SCALE_IMAGE
        )

        students, alerts = [], []

        for i,(x,y,w,h) in enumerate(faces):
            x1,y1,x2,y2 = x, y, x+w, y+h
            roi = gray[y1:y2, x1:x2]
            eyes = self._eye_cas.detectMultiScale(
                roi, 1.1, 3, minSize=(12,12)
            )

            # Uyuma: göz bulunamazsa sayaç artır
            prev = self._sf.get(i, 0)
            self._sf[i] = prev+1 if len(eyes)==0 else max(0, prev-2)
            sleeping = self._sf[i] >= 8

            # Farklı yön: yüz merkezi çerçeve merkezinden saptıysa
            cx = (x1+x2)/2.0
            looking_away = abs(cx - W/2.0) / (W/2.0) > 0.35

            # Süreler
            if sleeping:
                if i not in self._ss: self._ss[i] = time.time()
                sdur = time.time() - self._ss[i]
                self._as.pop(i, None)
            else:
                self._ss.pop(i, None); sdur = 0.0

            if looking_away and not sleeping:
                if i not in self._as: self._as[i] = time.time()
                adur = time.time() - self._as[i]
            else:
                if not sleeping: self._as.pop(i, None)
                adur = 0.0

            # Durum
            if sleeping:
                color,label = (0,0,220), "UYUYOR"
                alerts.append(f"⚠️ Öğrenci {i+1} uyuyor! ({sdur:.0f}s)")
            elif looking_away:
                color,label = (200,100,0), "FARKLI YÖNE"
                alerts.append(f"👀 Öğrenci {i+1} farklı yöne bakıyor!")
            else:
                color,label = (0,200,50), "Normal"

            # Çizim
            cv2.rectangle(ann,(x1,y1),(x2,y2),color,2)
            tag = f"#{i+1} {label}"
            (tw,th),_ = cv2.getTextSize(tag,cv2.FONT_HERSHEY_DUPLEX,0.54,1)
            cv2.rectangle(ann,(x1,y1-th-10),(x1+tw+8,y1),color,-1)
            cv2.putText(ann,tag,(x1+4,y1-5),
                        cv2.FONT_HERSHEY_DUPLEX,0.54,(255,255,255),1,cv2.LINE_AA)
            for (ex,ey,ew,eh) in eyes:
                cv2.circle(ann,(x1+ex+ew//2,y1+ey+eh//2),4,(0,255,200),1)

            students.append(StudentState(
                student_id=i+1, bbox=(x1,y1,x2,y2),
                is_sleeping=sleeping, looking_away=looking_away,
                sleep_duration=round(sdur,1), away_duration=round(adur,1),
                status_color=color, status_label=label
            ))

        self._hud(ann, students, W, H)

        return ann, FrameAnalysis(
            timestamp=time.time(),
            total_students=len(students),
            sleeping_count=sum(1 for s in students if s.is_sleeping),
            hand_raised_count=0,
            looking_away_count=sum(1 for s in students if s.looking_away),
            students=students,
            alert_messages=alerts,
        )


# ══════════════════════════════════════════════════════════════
#  Ana Dedektör — MediaPipe tam sürüm
# ══════════════════════════════════════════════════════════════

class ClassroomDetector:
    """
    Sınıf davranış dedektörü.
    MediaPipe varsa tam AI modunu, yoksa OpenCV Lite modunu kullanır.
    Tüm eşikler sidebar'dan güncellenir: detector.EAR_THRESHOLD = ...
    """

    # ── varsayılan eşikler ────────────────────────────────────
    EAR_THRESHOLD        = 0.22
    EAR_CONSEC_FRAMES    = 10
    HEAD_PITCH_THRESHOLD = 20
    HEAD_YAW_THRESHOLD   = 25
    HAND_HEIGHT_RATIO    = 0.35

    # Face-mesh göz indeksleri
    _LEFT_EYE  = [362,385,387,263,373,380]
    _RIGHT_EYE = [33, 160,158,133,153,144]

    def __init__(self):
        self._sf: dict = {}   # sleep frame
        self._ss: dict = {}   # sleep start
        self._hs: dict = {}   # hand start
        self._as: dict = {}   # away start

        if not _HAS_MP:
            print("[ClassroomAI] Başlatılıyor: OpenCV Lite modu")
            self._lite = _LiteDetector()
            self._mode = "lite"
            return

        self._mode = "mediapipe"
        self._lite = None

        _sol  = mp.solutions
        self._mp_pose = _sol.pose
        self._draw    = _sol.drawing_utils

        try:
            self._fm   = _sol.face_mesh.FaceMesh(
                max_num_faces=20, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
            self._pose = _sol.pose.Pose(
                min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
            print(f"[ClassroomAI] Başlatıldı: MediaPipe tam mod  "
                  f"(mp v{mp.__version__})")
        except Exception as e:
            print(f"[ClassroomAI] Model hatası: {e}  →  Lite moda geçildi.")
            self._lite = _LiteDetector()
            self._mode = "lite"

    # ── EAR ──────────────────────────────────────────────────

    def _ear(self, lm, idx, W, H) -> float:
        p = [np.array([lm[i].x*W, lm[i].y*H]) for i in idx]
        A = np.linalg.norm(p[1]-p[5])
        B = np.linalg.norm(p[2]-p[4])
        C = np.linalg.norm(p[0]-p[3])
        return (A+B)/(2.0*C) if C > 1e-6 else 0.30

    # ── Kafa Açısı ────────────────────────────────────────────

    def _head_pose(self, lm, W, H):
        model = np.array([
            (  0.,    0.,    0.),
            (  0., -330.,  -65.),
            (-225., 170., -135.),
            ( 225., 170., -135.),
            (-150.,-150., -125.),
            ( 150.,-150., -125.),
        ], dtype=np.float64)
        img = np.array(
            [[lm[i].x*W, lm[i].y*H] for i in [1,152,33,263,61,291]],
            dtype=np.float64
        )
        cam  = np.array([[W,0,W/2],[0,W,H/2],[0,0,1]], dtype=np.float64)
        dist = np.zeros((4,1), dtype=np.float64)
        try:
            _, rv, _ = cv2.solvePnP(model, img, cam, dist,
                                    flags=cv2.SOLVEPNP_ITERATIVE)
            rm, _   = cv2.Rodrigues(rv)
            a, *_   = cv2.RQDecomp3x3(rm)
            return float(a[0]), float(a[1])
        except Exception:
            return 0.0, 0.0

    # ── Uyuma ────────────────────────────────────────────────

    def _check_sleep(self, flm, W, H, pid):
        lm  = flm.landmark
        ear = (self._ear(lm, self._LEFT_EYE,  W, H) +
               self._ear(lm, self._RIGHT_EYE, W, H)) / 2.0
        pitch, _ = self._head_pose(lm, W, H)

        hit = ear < self.EAR_THRESHOLD or abs(pitch) > self.HEAD_PITCH_THRESHOLD
        cnt = self._sf.get(pid, 0)
        self._sf[pid] = cnt+1 if hit else max(0, cnt-2)
        sleeping = self._sf[pid] >= self.EAR_CONSEC_FRAMES

        if sleeping:
            if pid not in self._ss: self._ss[pid] = time.time()
            dur = time.time() - self._ss[pid]
        else:
            self._ss.pop(pid, None); dur = 0.0

        return sleeping, round(ear,3), round(pitch,1), round(dur,1)

    # ── El Kaldırma ───────────────────────────────────────────

    def _check_hand(self, plm, pid):
        PL = self._mp_pose.PoseLandmark
        lm = plm.landmark
        ls = lm[PL.LEFT_SHOULDER];  rs = lm[PL.RIGHT_SHOULDER]
        lw = lm[PL.LEFT_WRIST];     rw = lm[PL.RIGHT_WRIST]
        le = lm[PL.LEFT_ELBOW];     re = lm[PL.RIGHT_ELBOW]

        sy  = min(ls.y, rs.y)
        thr = sy - self.HAND_HEIGHT_RATIO

        lu = lw.y < thr and lw.visibility > 0.5 and le.y < sy
        ru = rw.y < thr and rw.visibility > 0.5 and re.y < sy
        raised = lu or ru

        if raised:
            if pid not in self._hs: self._hs[pid] = time.time()
            dur = time.time() - self._hs[pid]
        else:
            self._hs.pop(pid, None); dur = 0.0

        return raised, round(dur,1)

    # ── Farklı Yöne ───────────────────────────────────────────

    def _check_away(self, flm, W, H, pid):
        lm = flm.landmark
        _, yaw = self._head_pose(lm, W, H)
        away = abs(yaw) > self.HEAD_YAW_THRESHOLD

        if away:
            if pid not in self._as: self._as[pid] = time.time()
            dur = time.time() - self._as[pid]
        else:
            self._as.pop(pid, None); dur = 0.0

        return away, round(yaw,1), round(dur,1)

    # ── HUD ───────────────────────────────────────────────────

    def _draw_hud(self, frame, students, W, H):
        total = len(students)
        sl = sum(1 for s in students if s.is_sleeping)
        hr = sum(1 for s in students if s.hand_raised)
        aw = sum(1 for s in students if s.looking_away)

        ov = frame.copy()
        cv2.rectangle(ov,(10,10),(255,145),(15,18,26),-1)
        cv2.addWeighted(ov,0.78,frame,0.22,0,frame)

        cv2.putText(frame,"CLASSROOM AI",(18,33),
                    cv2.FONT_HERSHEY_DUPLEX,0.60,(0,200,255),1,cv2.LINE_AA)
        cv2.line(frame,(18,40),(248,40),(55,65,80),1)

        rows = [
            (f"Toplam     : {total}", (200,200,200)),
            (f"Uyuyan     : {sl}",    (70,  70,230)),
            (f"El Kaldirdi: {hr}",    (0,  210,230)),
            (f"Farkli Yon : {aw}",    (210,110,  0)),
        ]
        for j,(txt,col) in enumerate(rows):
            cv2.putText(frame,txt,(18,60+j*22),
                        cv2.FONT_HERSHEY_SIMPLEX,0.48,col,1,cv2.LINE_AA)

        cv2.putText(frame,time.strftime("%H:%M:%S"),(W-90,H-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.44,(130,130,130),1,cv2.LINE_AA)

    # ── Ana Analiz ────────────────────────────────────────────

    def analyze_frame(self, frame: np.ndarray):
        """Frame'i analiz et → (anotasyonlu_frame, FrameAnalysis)"""

        if self._mode == "lite":
            return self._lite.analyze_frame(frame)

        H, W  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ann   = frame.copy()

        fm_res   = self._fm.process(rgb)
        pose_res = self._pose.process(rgb)

        students, alerts = [], []

        if fm_res.multi_face_landmarks:
            for pid, flm in enumerate(fm_res.multi_face_landmarks):
                lm = flm.landmark

                # Bounding box
                xs  = [l.x*W for l in lm]; ys = [l.y*H for l in lm]
                pad = 30
                x1  = max(0, int(min(xs))-pad);  y1 = max(0, int(min(ys))-pad)
                x2  = min(W, int(max(xs))+pad);  y2 = min(H, int(max(ys))+pad)

                # Tespitler
                sleeping, ear, pitch, sdur = self._check_sleep(flm, W, H, pid)
                away, yaw, adur            = self._check_away(flm, W, H, pid)

                hand_raised = False; hdur = 0.0
                if pose_res.pose_landmarks and pid == 0:
                    hand_raised, hdur = self._check_hand(
                        pose_res.pose_landmarks, pid
                    )

                # Öncelik: uyuma > el > farklı yön > normal
                if sleeping:
                    color,label = (0, 0,220),  "UYUYOR"
                    alerts.append(f"⚠️ Öğrenci {pid+1} uyuyor! ({sdur:.0f}s)")
                elif hand_raised:
                    color,label = (0,210,255), "EL KALDIRDI"
                    alerts.append(f"🙋 Öğrenci {pid+1} el kaldırdı! ({hdur:.0f}s)")
                elif away:
                    color,label = (200,100,0), "FARKLI YÖNE"
                    alerts.append(f"👀 Öğrenci {pid+1} farklı yöne bakıyor! ({adur:.0f}s)")
                else:
                    color,label = (0,200,50),  "Normal"

                # ─── Bbox + etiket ───
                cv2.rectangle(ann,(x1,y1),(x2,y2),color,2)
                tag = f"#{pid+1} {label}"
                (tw,th),_ = cv2.getTextSize(tag,cv2.FONT_HERSHEY_DUPLEX,0.54,1)
                cv2.rectangle(ann,(x1,y1-th-10),(x1+tw+8,y1),color,-1)
                cv2.putText(ann,tag,(x1+4,y1-5),
                            cv2.FONT_HERSHEY_DUPLEX,0.54,(255,255,255),1,cv2.LINE_AA)

                # ─── Alt bilgi satırı ───
                if sleeping:
                    info = f"EAR:{ear:.2f}  Pitch:{pitch:.0f}d"
                elif away:
                    info = f"Yaw:{yaw:.0f}d"
                else:
                    info = ""
                if info:
                    cv2.putText(ann,info,(x1,y2+17),
                                cv2.FONT_HERSHEY_SIMPLEX,0.41,color,1,cv2.LINE_AA)

                students.append(StudentState(
                    student_id=pid+1, bbox=(x1,y1,x2,y2),
                    is_sleeping=sleeping, hand_raised=hand_raised, looking_away=away,
                    ear_score=ear, head_pitch=pitch, head_yaw=yaw,
                    sleep_duration=sdur, hand_raise_duration=hdur, away_duration=adur,
                    status_color=color, status_label=label,
                ))

        # Pose iskelet çizimi
        if pose_res.pose_landmarks:
            self._draw.draw_landmarks(
                ann, pose_res.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
                self._draw.DrawingSpec(color=(80,200,255),thickness=1,circle_radius=2),
                self._draw.DrawingSpec(color=(200,200,200),thickness=1),
            )

        self._draw_hud(ann, students, W, H)

        return ann, FrameAnalysis(
            timestamp=time.time(),
            total_students=len(students),
            sleeping_count=sum(1 for s in students if s.is_sleeping),
            hand_raised_count=sum(1 for s in students if s.hand_raised),
            looking_away_count=sum(1 for s in students if s.looking_away),
            students=students,
            alert_messages=alerts,
        )
