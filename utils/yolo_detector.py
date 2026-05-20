"""
ClassroomAI v3.2 — YOLOv8 Custom Model
Fixes:
  - OpenCV emoji issue resolved (cv_label = pure ASCII)
  - Compact label: ID + class + conf% only
  - Corner lines removed → clean boxes
  - Confidence threshold lowered to 0.35 → everyone visible
"""
from __future__ import annotations
import cv2, numpy as np, time, os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, List

# ── MediaPipe compatibility ─────────────────────────────────
import mediapipe as mp
_HAS_MP = False
try:
    _ = mp.solutions.face_mesh; _HAS_MP = True
except AttributeError:
    try:
        from mediapipe.python import solutions as _s
        class _B:
            face_mesh=_s.face_mesh; pose=_s.pose
            drawing_utils=_s.drawing_utils
        mp.solutions=_B(); _HAS_MP=True
    except Exception: pass

# ── Ultralytics ─────────────────────────────────────────────
_HAS_YOLO = False
try:
    from ultralytics import YOLO as _YOLO; _HAS_YOLO=True
except ImportError: pass


# ══════════════════════════════════════════════════════════════
#  Class Metadata
#  cv_label  = Written by OpenCV (pure ASCII, NO emoji)
#  emoji     = For Streamlit HTML interface
#  label     = Full English name (Streamlit)
# ══════════════════════════════════════════════════════════════

CLASS_META: Dict[str, dict] = {
    # ── Alert group (red tones) ─────────────────────────────────
    "sleeping":          {"group":"alert",    "emoji":"😴",
                          "cv_label":"SLEEPING",         "label":"Sleeping",
                          "color":(30,  30, 220)},       # BGR: red
    "lookingtelephone":  {"group":"alert",    "emoji":"📱",
                          "cv_label":"PHONE",            "label":"Looking at Phone",
                          "color":(50,  50, 210)},       # BGR: reddish-orange

    # ── Warning/attention group (orange-yellow tones) ───────────
    "lookingaround":     {"group":"warn",     "emoji":"👀",
                          "cv_label":"LOOKING AROUND",   "label":"Looking Around",
                          "color":(0,  120, 230)},       # BGR: orange

    # ── Positive / active group (green-cyan tones) ──────────────
    "lookingboard":      {"group":"positive", "emoji":"📋",
                          "cv_label":"BOARD",            "label":"Looking at Board",
                          "color":(0,  200,  80)},       # BGR: green
    "lookingcomputer":   {"group":"positive", "emoji":"💻",
                          "cv_label":"COMPUTER",         "label":"Looking at Computer",
                          "color":(200, 230,   0)},      # BGR: yellow-green
    "reading":           {"group":"positive", "emoji":"📖",
                          "cv_label":"READING",          "label":"Reading",
                          "color":(180, 230,   0)},      # BGR: yellow-green tone
    "raising_hand":      {"group":"positive", "emoji":"🙋",
                          "cv_label":"RAISING HAND",     "label":"Raising Hand",
                          "color":(255, 210,   0)},      # BGR: cyan

    # ── Neutral group (grey tones) ──────────────────────────────
    "stand":             {"group":"neutral",  "emoji":"🧍",
                          "cv_label":"STANDING",         "label":"Standing",
                          "color":(160, 160, 160)},      # BGR: grey
}

DEFAULT_META = {"group":"neutral","emoji":"?","cv_label":"DETECTED",
                "label":"Detected","color":(180,180,180)}
ALERT_GROUPS = {"alert","warn"}


# ══════════════════════════════════════════════════════════════
#  Data Structures
# ══════════════════════════════════════════════════════════════

@dataclass
class PersonState:
    pid:      int
    bbox:     tuple
    track_id: int   = -1
    cls_name: str   = "person"
    cls_id:   int   = 0
    conf:     float = 1.0
    group:    str   = "neutral"
    emoji:    str   = "?"
    label:    str   = "Normal"
    color:    tuple = (0,200,50)
    ear:      float = 0.0
    pitch:    float = 0.0
    yaw:      float = 0.0
    dur:      float = 0.0
    is_alert: bool  = False


@dataclass
class FrameResult:
    timestamp: float
    fps:       float
    total:     int
    by_class:  Dict[str,int]
    alerts:    List[str]
    persons:   List[PersonState]

    @property
    def sleeping(self):          return self.by_class.get("sleeping",0)
    @property
    def raising_hand(self):      return self.by_class.get("raising_hand",0)
    @property
    def lookingtelephone(self):  return self.by_class.get("lookingtelephone",0)
    @property
    def lookingaround(self):     return self.by_class.get("lookingaround",0)
    @property
    def lookingboard(self):      return self.by_class.get("lookingboard",0)
    @property
    def lookingcomputer(self):   return self.by_class.get("lookingcomputer",0)
    @property
    def reading(self):           return self.by_class.get("reading",0)
    @property
    def stand(self):             return self.by_class.get("stand",0)


# ══════════════════════════════════════════════════════════════
#  Main Detector
# ══════════════════════════════════════════════════════════════

class HybridDetector:
    YOLO_CONF    = 0.35    # low → everyone visible
    IOU_THRESH   = 0.45
    USE_TRACKING = True
    EAR_THRESH   = 0.22
    EAR_FRAMES   = 10
    PITCH_THRESH = 20.0
    YAW_THRESH   = 25.0
    HAND_RATIO   = 0.35

    _LEFT_EYE  = [362,385,387,263,373,380]
    _RIGHT_EYE = [33, 160,158,133,153,144]

    def __init__(self, custom_model_path:Optional[str]=None,
                 use_tracking:bool=True):
        self.USE_TRACKING = use_tracking
        self._yolo = None
        self._yolo_mode = "none"
        self._model_names: dict = {}

        if _HAS_YOLO:
            # 1. Custom model
            if custom_model_path and Path(custom_model_path).exists():
                try:
                    self._yolo = _YOLO(custom_model_path)
                    self._model_names = self._yolo.names
                    self._yolo_mode = "custom"
                    print(f"[AI] Ozel model yuklendi: {Path(custom_model_path).name}")
                    print(f"     Siniflar: {list(self._model_names.values())}")
                except Exception as e:
                    print(f"[AI] Model hatasi: {e}")
            # 2. COCO fallback
            if self._yolo is None:
                try:
                    self._yolo = _YOLO("yolo11n.pt")
                    self._model_names = self._yolo.names
                    self._yolo_mode = "coco"
                    print("[AI] YOLO11n COCO yuklendi.")
                except Exception as e:
                    print(f"[AI] COCO model hatasi: {e}")

        self._haar = cv2.CascadeClassifier(
            cv2.data.haarcascades+"haarcascade_frontalface_default.xml")

        self._mp_fm=None; self._mp_pose=None
        self._mp_draw=None; self._mp_pose_mod=None
        if _HAS_MP:
            try:
                self._mp_fm = mp.solutions.face_mesh.FaceMesh(
                    max_num_faces=25,refine_landmarks=True,
                    min_detection_confidence=0.4,min_tracking_confidence=0.4)
                self._mp_pose = mp.solutions.pose.Pose(
                    min_detection_confidence=0.4,min_tracking_confidence=0.4)
                self._mp_draw = mp.solutions.drawing_utils
                self._mp_pose_mod = mp.solutions.pose
                print("[AI] MediaPipe hazir.")
            except Exception as e:
                print(f"[AI] MediaPipe: {e}")

        self._dur_start: dict = {}
        self._sf: dict = {}
        self._ss: dict = {}
        self._prev_t = time.time()
        self._fps = 0.0

        # ── Jitter prevention ──────────────────────────────────
        self._bbox_smooth: dict = {}
        self.BBOX_ALPHA = 0.18

        # HUD bar smoothing
        self.SMOOTH_N = 10
        self._count_hist: list = []
        self._active_ids: set = set()

        # ── Etiket stabilizasyonu (oylama) ──────────────────────
        # For each stable ID, label history of last N frames is kept.
        # Displayed label = most frequent in history.
        # LABEL_VOTE_N   : how many frames to look back (larger = more stable, slower response)
        # LABEL_MIN_CONF : min ratio for majority (0.4 = 40% sufficient)
        self.LABEL_VOTE_N    = 8     # 8 frame ≈ ~0.3 sn (25fps'de)
        self.LABEL_MIN_CONF  = 0.40  # 40% majority sufficient
        self._label_hist: Dict[int, list] = {}  # {stable_id: [cls_name, ...]}

        # ── Stable ID layer — IoU-based, YOLO tid only hint ────────
        # YOLO's track_id resets on class change or brief disappearance
        # → relying on it causes ID explosion.
        # Primary matching: IoU + center distance (Hungarian).
        # YOLO tid: tiebreak only among equal-score candidates.
        self._yolo_to_stable: dict = {}    # {yolo_track_id: stable_id}  (tiebreak)
        self._stable_last: dict    = {}    # {stable_id: {"bbox","t","ytid","hits"}}
        self._stable_counter: int  = 0
        # Matching parameters
        self.MATCH_IOU_THRESH   = 0.25   # IoU above this = definite match
        self.MATCH_DIST_THRESH  = 0.35   # dist_score below this = accepted
        self.MATCH_SIZE_MIN     = 0.25   # size ratio below this = rejected
        self.STABLE_MAX_GONE    = 8.0    # 8s without detection = new ID (was 60s)

        print(f"[AI] Hazir. YOLO={self._yolo_mode}  MP={'evet' if _HAS_MP else 'hayir'}")

    # ── Public ───────────────────────────────────────────────

    def load_model(self, path:str) -> bool:
        if not _HAS_YOLO: return False
        try:
            m = _YOLO(path)
            self._yolo = m
            self._model_names = m.names
            self._yolo_mode = "custom"
            print(f"[AI] Model degistirildi: {path}")
            return True
        except Exception as e:
            print(f"[AI] Yukleme hatasi: {e}"); return False

    @property
    def model_info(self) -> str:
        if self._yolo_mode=="custom":
            return (f"YOLOv8  {len(self._model_names)} Class: "
                    f"{list(self._model_names.values())}")
        elif self._yolo_mode=="coco":
            return "YOLO11n COCO (80 sinif)"
        return "OpenCV Haar Cascade (Lite)"

    @property
    def class_names(self) -> list:
        return list(self._model_names.values()) if self._model_names else []

    # ── MediaPipe ────────────────────────────────────────────

    def _ear(self, lm, idx, W, H):
        p = [np.array([lm[i].x*W,lm[i].y*H]) for i in idx]
        A,B=np.linalg.norm(p[1]-p[5]),np.linalg.norm(p[2]-p[4])
        C=np.linalg.norm(p[0]-p[3])
        return (A+B)/(2.0*C) if C>1e-6 else 0.3

    def _head_pose(self, lm, W, H):
        m3d=np.array([(0.,0.,0.),(0.,-330.,-65.),(-225.,170.,-135.),
                      (225.,170.,-135.),(-150.,-150.,-125.),(150.,-150.,-125.)],
                     dtype=np.float64)
        ip=np.array([[lm[i].x*W,lm[i].y*H]
                     for i in [1,152,33,263,61,291]],dtype=np.float64)
        cam=np.array([[W,0,W/2],[0,W,H/2],[0,0,1]],dtype=np.float64)
        try:
            _,rv,_=cv2.solvePnP(m3d,ip,cam,np.zeros((4,1)),
                                flags=cv2.SOLVEPNP_ITERATIVE)
            rm,_=cv2.Rodrigues(rv); a,*_=cv2.RQDecomp3x3(rm)
            return float(a[0]),float(a[1])
        except: return 0.0,0.0

    def _update_dur(self, tid, cls_name) -> float:
        if tid not in self._dur_start or self._dur_start[tid][0]!=cls_name:
            self._dur_start[tid]=(cls_name,time.time())
        return round(time.time()-self._dur_start[tid][1],1)

    def _smooth_bbox(self, key, x1, y1, x2, y2):
        """Smooth bbox with EMA. Stale cleanup is done by assign_stable_ids."""
        nw = [float(x1), float(y1), float(x2), float(y2)]
        if key not in self._bbox_smooth:
            self._bbox_smooth[key] = nw[:]
        else:
            a = self.BBOX_ALPHA
            s = self._bbox_smooth[key]
            self._bbox_smooth[key] = [a*n + (1-a)*o for n, o in zip(nw, s)]
        s = self._bbox_smooth[key]
        return int(s[0]), int(s[1]), int(s[2]), int(s[3])

    def _smooth_counts(self, by_class):
        """Kayan pencere medyani — hem spike hem kaybolma yumusatilir."""
        import statistics
        self._count_hist.append(dict(by_class))
        if len(self._count_hist) > self.SMOOTH_N:
            self._count_hist.pop(0)
        # Collect all classes
        all_cls = set()
        for fc in self._count_hist:
            all_cls.update(fc.keys())
        merged = {}
        for cn in all_cls:
            vals = [fc.get(cn, 0) for fc in self._count_hist]
            # Median: smooths both sudden increases and drops
            merged[cn] = int(round(statistics.median(vals)))
        return merged

    def _vote_label(self, stable_id: int, raw_cls: str) -> str:
        """
        Etiket stabilizasyonu: son LABEL_VOTE_N frame'i kaydeder,
        returns the most frequently seen label.

        - raw_cls  : YOLO'nun bu frame'deki ham tahmini
        - Return value: stable label from voting
        """
        hist = self._label_hist.setdefault(stable_id, [])
        hist.append(raw_cls)
        # Keep window bounded
        if len(hist) > self.LABEL_VOTE_N:
            hist.pop(0)

        # Find most frequent label
        from collections import Counter
        counts = Counter(hist)
        winner, win_count = counts.most_common(1)[0]

        # If no sufficient majority, still return current history leader
        # (use best guess even if LABEL_MIN_CONF not fully met)
        win_ratio = win_count / len(hist)
        if win_ratio >= self.LABEL_MIN_CONF:
            return winner
        # No majority: at least check last 3 frames' majority
        recent = hist[-3:]
        rc = Counter(recent)
        return rc.most_common(1)[0][0]

    # ── Stable ID — Frame-Level Batch Assignment ────────────────

    # ── Stable ID — YOLO track_id priority ──────────────────

    @staticmethod
    def _center(b):
        return ((b[0]+b[2])/2.0, (b[1]+b[3])/2.0)

    @staticmethod
    def _area(b):
        return max(1.0, float(b[2]-b[0]) * float(b[3]-b[1]))

    def _dist_score(self, b_new, b_old, fw) -> float:
        """Combined IoU + distance score. Low = good match. [0,1]"""
        cx_n, cy_n = self._center(b_new)
        cx_o, cy_o = self._center(b_old)
        ratio = self._area(b_new) / self._area(b_old)
        if ratio < self.MATCH_SIZE_MIN or ratio > 1.0 / self.MATCH_SIZE_MIN:
            return 9999.0
        ix1 = max(b_new[0], b_old[0]); iy1 = max(b_new[1], b_old[1])
        ix2 = min(b_new[2], b_old[2]); iy2 = min(b_new[3], b_old[3])
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        union = self._area(b_new) + self._area(b_old) - inter
        iou  = inter / max(union, 1.0)
        dist = ((cx_n-cx_o)**2 + (cy_n-cy_o)**2)**0.5 / max(fw, 1)
        return 0.5*dist + 0.5*(1.0-iou)

    def assign_stable_ids(self, detections: list, now: float, fw: int,
                          yolo_tids: list = None) -> list:
        """
        IoU + center-distance based Hungarian matching.

        YOLO's own track_id resets on class change or brief
        resets on disappearance — so relying on it as PRIMARY
        causes ID explosion.

        Strateji:
          1. Build cost matrix with all current stable_ids (IoU+dist).
          2. Find best global matching with Hungarian algorithm.
          3. YOLO tid used only as tiebreak among equal-score candidates.
          4. Assign new ID to unmatched detections.
          5. Clean up long-absent entries (STABLE_MAX_GONE seconds).
        """
        if yolo_tids is None:
            yolo_tids = [-1] * len(detections)

        # ── Clean up stale records ───────────────────────────
        gone = [sid for sid, d in list(self._stable_last.items())
                if now - d["t"] > self.STABLE_MAX_GONE]
        for sid in gone:
            del self._stable_last[sid]
            self._bbox_smooth.pop(sid, None)
            self._label_hist.pop(sid, None)
            stale = [yt for yt, s in self._yolo_to_stable.items() if s == sid]
            for yt in stale: del self._yolo_to_stable[yt]

        n_det = len(detections)
        if n_det == 0:
            return []

        assigned  = [None] * n_det
        avail_sids = list(self._stable_last.keys())

        # ── Phase 1: Cost matrix + Hungarian ────────────────
        if avail_sids:
            import numpy as _np
            n_sid = len(avail_sids)
            cost  = _np.full((n_det, n_sid), 9999.0)

            for di, bbox in enumerate(detections):
                for si, sid in enumerate(avail_sids):
                    score = self._dist_score(bbox, self._stable_last[sid]["bbox"], fw)
                    # YOLO tid tiebreak: if we previously mapped the same YOLO id
                    # to this stable_id, slightly lower the score (prefer but don't force)
                    ytid = yolo_tids[di]
                    if ytid >= 0 and self._yolo_to_stable.get(ytid) == sid:
                        score = max(0.0, score - 0.05)
                    cost[di, si] = score

            try:
                from scipy.optimize import linear_sum_assignment
                row_ind, col_ind = linear_sum_assignment(cost)
            except ImportError:
                # scipy yoksa greedy
                pairs = sorted(
                    (cost[di, si], di, si)
                    for di in range(n_det)
                    for si in range(n_sid)
                )
                row_ind, col_ind = [], []
                used_d, used_s = set(), set()
                for sc, di, si in pairs:
                    if di in used_d or si in used_s: continue
                    row_ind.append(di); col_ind.append(si)
                    used_d.add(di);     used_s.add(si)

            for di, si in zip(row_ind, col_ind):
                if cost[di, si] < self.MATCH_DIST_THRESH:
                    sid = avail_sids[si]
                    assigned[di] = sid
                    # Update YOLO tid → stable_id map
                    ytid = yolo_tids[di]
                    if ytid >= 0:
                        self._yolo_to_stable[ytid] = sid

        # ── Phase 2: Unmatched → new ID ──────────────────────
        for di in range(n_det):
            if assigned[di] is None:
                # Maybe we've seen this YOLO tid before but
                # bbox moved a lot (after brief disappearance):
                # still bind to the same stable_id
                ytid = yolo_tids[di]
                if ytid >= 0 and ytid in self._yolo_to_stable:
                    sid = self._yolo_to_stable[ytid]
                    # Use if no collision
                    if sid not in assigned:
                        assigned[di] = sid
                        continue

                # Genuinely new person
                self._stable_counter += 1
                sid = self._stable_counter
                assigned[di] = sid
                if ytid >= 0:
                    self._yolo_to_stable[ytid] = sid

        # ── Phase 3: update stable_last ─────────────────────
        for di, sid in enumerate(assigned):
            self._stable_last[sid] = {
                "bbox": detections[di],
                "t":    now,
                "ytid": yolo_tids[di],
            }

        assert len(set(assigned)) == n_det, f"ID collision! {assigned}"
        return assigned

    # ── Box Drawing — compact, NO emoji ──────────────────────

    @staticmethod
    def _draw_box(frame, x1,y1,x2,y2, color, tag, sub=""):
        """
        Clean, compact box:
        - Box inset 5% → student fully visible
        - Thin 1px border
        - Compact label strip (small font)
        - NO emoji (OpenCV does not support unicode)
        """
        # Slightly inset the box — person fully visible
        shrink = max(2, int(min(x2-x1, y2-y1) * 0.05))
        bx1, by1, bx2, by2 = x1+shrink, y1+shrink, x2-shrink, y2-shrink

        cv2.rectangle(frame,(bx1,by1),(bx2,by2),color,1)

        # Label strip — small font
        font  = cv2.FONT_HERSHEY_SIMPLEX
        fs    = 0.38
        thick = 1
        (tw,th),_ = cv2.getTextSize(tag,font,fs,thick)
        pad = 3
        ty  = by1 - th - pad*2
        if ty < 0:
            ty = by1+1
            cv2.rectangle(frame,(bx1,ty),(bx1+tw+pad*2,ty+th+pad*2),color,-1)
            cv2.putText(frame,tag,(bx1+pad,ty+th+pad),font,fs,(255,255,255),thick,cv2.LINE_AA)
        else:
            cv2.rectangle(frame,(bx1,ty-pad),(bx1+tw+pad*2,by1),color,-1)
            cv2.putText(frame,tag,(bx1+pad,by1-pad),font,fs,(255,255,255),thick,cv2.LINE_AA)

        # Footer (EAR / Yaw) — very small
        if sub:
            cv2.putText(frame,sub,(bx1+2,by2+13),
                        cv2.FONT_HERSHEY_SIMPLEX,0.32,color,1,cv2.LINE_AA)

    # ── HUD — top-left info panel ────────────────────────────

    def _draw_hud(self, frame, res:FrameResult, W, H):
        known = ["sleeping","lookingtelephone","lookingaround",
                 "raising_hand","lookingboard","lookingcomputer","reading","stand"]
        rows=[]
        for cn in known:
            cnt=res.by_class.get(cn,0)
            m=CLASS_META.get(cn,DEFAULT_META)
            rows.append((f"{m['cv_label']:<16}: {cnt}", m["color"]))
        for cn,cnt in res.by_class.items():
            if cn not in known and cnt>0:
                rows.append((f"{cn:<16}: {cnt}",(180,180,180)))

        box_h = 28 + len(rows)*18 + 6
        # Plain fill — no addWeighted (prevents jitter)
        cv2.rectangle(frame,(6,6),(280,6+box_h),(12,15,22),-1)
        cv2.rectangle(frame,(6,6),(280,6+box_h),(35,50,70),1)

        cv2.putText(frame,f"Total:{res.total}  FPS:{res.fps:.0f}",
                    (14,20),cv2.FONT_HERSHEY_SIMPLEX,0.38,(100,120,150),1,cv2.LINE_AA)
        cv2.line(frame,(14,25),(272,25),(35,50,70),1)

        y=40
        for txt,col in rows:
            cv2.putText(frame,txt,(14,y),
                        cv2.FONT_HERSHEY_SIMPLEX,0.40,col,1,cv2.LINE_AA)
            y+=18

        cv2.putText(frame,
                    f"{time.strftime('%H:%M:%S')} [{self._yolo_mode.upper()}]",
                    (W-190,H-8),cv2.FONT_HERSHEY_SIMPLEX,0.37,(60,75,95),1,cv2.LINE_AA)

    @staticmethod
    def _cross_class_nms(raw: list, iou_thresh: float = 0.45) -> list:
        """
        Cross-class NMS: removes overlapping boxes with different cls_id
        keep only the highest-confidence one.

        YOLO's built-in NMS works within the same class; across different classes
        (e.g. 'sleeping' + 'lookingaround' double-detecting the same person) it won't.
        This function corrects that.

        raw: [(x1,y1,x2,y2, conf, cls_id, tid), ...]
        """
        if len(raw) <= 1:
            return raw

        # Sort descending by confidence
        order = sorted(range(len(raw)), key=lambda i: raw[i][4], reverse=True)
        keep  = []

        def iou(a, b):
            ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
            ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            if inter == 0:
                return 0.0
            area_a = max(1, (a[2]-a[0])*(a[3]-a[1]))
            area_b = max(1, (b[2]-b[0])*(b[3]-b[1]))
            return inter / (area_a + area_b - inter)

        suppressed = set()
        for i in order:
            if i in suppressed:
                continue
            keep.append(raw[i])
            for j in order:
                if j in suppressed or j == i:
                    continue
                if iou(raw[i], raw[j]) > iou_thresh:
                    suppressed.add(j)

        return keep

    # ══════════════════════════════════════════════════════════
    #  MAIN ANALYSIS
    # ══════════════════════════════════════════════════════════

    def analyze_frame(self, frame:np.ndarray) -> tuple:
        H,W = frame.shape[:2]
        ann = frame.copy()
        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

        now=time.time()
        self._fps=1.0/max(now-self._prev_t,1e-6)
        self._prev_t=now

        # ── YOLO tespit / takip ──────────────────────────────
        raw=[]   # [(x1,y1,x2,y2, conf, cls_id, track_id)]

        if self._yolo is not None:
            try:
                if self.USE_TRACKING:
                    results=self._yolo.track(
                        frame,persist=True,verbose=False,
                        conf=self.YOLO_CONF,iou=self.IOU_THRESH)
                else:
                    results=self._yolo.predict(
                        frame,verbose=False,
                        conf=self.YOLO_CONF,iou=self.IOU_THRESH)

                for r in results:
                    if r.boxes is None: continue
                    for box in r.boxes:
                        cls_id=int(box.cls[0])
                        conf  =float(box.conf[0])
                        x1,y1,x2,y2=map(int,box.xyxy[0])
                        x1,y1=max(0,x1),max(0,y1)
                        x2,y2=min(W,x2),min(H,y2)
                        # Track ID — safe parse
                        tid=-1
                        if box.id is not None:
                            try: tid=int(box.id[0])
                            except: tid=-1
                        raw.append((x1,y1,x2,y2,conf,cls_id,tid))
            except Exception as e:
                err_str = str(e)
                if "CUDA" in err_str or "device-side" in err_str:
                    print(f"[YOLO] CUDA error — switching to CPU")
                    try:
                        self._yolo.to("cpu")
                        # Tekrar dene (CPU'da)
                        if self.USE_TRACKING:
                            results=self._yolo.track(
                                frame,persist=True,verbose=False,
                                conf=self.YOLO_CONF,iou=self.IOU_THRESH,device="cpu")
                        else:
                            results=self._yolo.predict(
                                frame,verbose=False,
                                conf=self.YOLO_CONF,iou=self.IOU_THRESH,device="cpu")
                        for r in results:
                            if r.boxes is None: continue
                            for box in r.boxes:
                                cls_id=int(box.cls[0])
                                conf  =float(box.conf[0])
                                x1,y1,x2,y2=map(int,box.xyxy[0])
                                x1,y1=max(0,x1),max(0,y1)
                                x2,y2=min(W,x2),min(H,y2)
                                tid=-1
                                if box.id is not None:
                                    try: tid=int(box.id[0])
                                    except: tid=-1
                                raw.append((x1,y1,x2,y2,conf,cls_id,tid))
                    except Exception as e2:
                        print(f"[YOLO] CPU fallback also failed: {e2}")
                else:
                    print(f"[YOLO] {e}")

        # Haar fallback (YOLO yoksa)
        if not raw and self._yolo is None:
            gray=cv2.equalizeHist(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
            faces=self._haar.detectMultiScale(
                gray,1.05,4,minSize=(35,35),flags=cv2.CASCADE_SCALE_IMAGE)
            for i,(x,y,w,h) in enumerate(faces):
                px,py=w//3,h//2
                raw.append((max(0,x-px),max(0,y-py),
                             min(W,x+w+px),min(H,y+h+int(h*2.2)),
                             0.9,0,i))

        # ── Cross-class NMS ──────────────────────────────────
        # Overlapping boxes across different classes (same person detected twice)
        # cleaned here — only the highest-confidence remains.
        if len(raw) > 1:
            raw = self._cross_class_nms(raw, iou_thresh=0.40)

        # ── MediaPipe face mesh ──────────────────────────────
        face_lm_list=[]
        pose_res=None
        if self._mp_fm:
            try:
                fm_r=self._mp_fm.process(rgb)
                pose_res=self._mp_pose.process(rgb)
                if fm_r.multi_face_landmarks:
                    for flm in fm_r.multi_face_landmarks:
                        lm=flm.landmark
                        fx=np.mean([l.x*W for l in lm])
                        fy=np.mean([l.y*H for l in lm])
                        face_lm_list.append((fx,fy,flm))
            except Exception: pass

        # ── Process each detection ───────────────────────────
        persons=[]; by_class:Dict[str,int]={}; alerts=[]

        self._active_ids = set(range(len(raw)))

        # ── 1. Assign stable IDs from raw bboxes (one-to-one) ─
        # YOLO'nun kendi track_id'sini birincil anahtar olarak ilet
        raw_bboxes   = [(x1,y1,x2,y2) for (x1,y1,x2,y2,*_) in raw]
        raw_yolo_tid = [tid for (*_, tid) in raw]
        stable_keys  = self.assign_stable_ids(raw_bboxes, now, W, yolo_tids=raw_yolo_tid)

        # ── 2. EMA smooth by stable ID ───────────────────────
        smoothed_bboxes = []
        for pi, (x1,y1,x2,y2,*_) in enumerate(raw):
            key = stable_keys[pi]
            sx1,sy1,sx2,sy2 = self._smooth_bbox(key, x1,y1,x2,y2)
            smoothed_bboxes.append((sx1,sy1,sx2,sy2))

        # ── 3. Extract features per detection ────────────────
        for pi,(x1,y1,x2,y2,conf,cls_id,tid) in enumerate(raw):
            sx1,sy1,sx2,sy2 = smoothed_bboxes[pi]
            x1,y1,x2,y2    = sx1,sy1,sx2,sy2
            key             = stable_keys[pi]

            cls_name=self._model_names.get(cls_id,"person")

            # ── Label voting: record raw cls_name in history,
            #    use stable (majority) label ─────────────────
            cls_name = self._vote_label(key, cls_name)

            meta=CLASS_META.get(cls_name,DEFAULT_META)

            dur=self._update_dur(key,cls_name)
            color=meta["color"]
            cv_lbl=meta["cv_label"]   # ASCII — safe for OpenCV
            label =meta["label"]
            emoji =meta["emoji"]
            group =meta["group"]

            # MediaPipe enrichment
            ear=0.0; pitch=0.0; yaw=0.0; sub_info=""
            cx_b=(x1+x2)/2; cy_b=(y1+y2)/2
            if face_lm_list:
                bi=min(range(len(face_lm_list)),
                       key=lambda i:(abs(face_lm_list[i][0]-cx_b)
                                    +abs(face_lm_list[i][1]-cy_b)))
                fx,fy,bflm=face_lm_list[bi]
                if abs(fx-cx_b)<W*0.25 and abs(fy-cy_b)<H*0.25:
                    lm=bflm.landmark
                    ear=(self._ear(lm,self._LEFT_EYE,W,H)+
                         self._ear(lm,self._RIGHT_EYE,W,H))/2.0
                    pitch,yaw=self._head_pose(lm,W,H)
                    # COCO person class: sleep/pose estimation via MP
                    if cls_name=="person":
                        hit=ear<self.EAR_THRESH or abs(pitch)>self.PITCH_THRESH
                        cnt_s=self._sf.get(key,0)
                        self._sf[key]=cnt_s+1 if hit else max(0,cnt_s-2)
                        if self._sf[key]>=self.EAR_FRAMES:
                            cls_name="sleeping"; meta=CLASS_META["sleeping"]
                            color,cv_lbl,label,emoji,group=(
                                meta["color"],meta["cv_label"],
                                meta["label"],meta["emoji"],meta["group"])
                            # Feed MP prediction to history too
                            cls_name = self._vote_label(key, cls_name)
                            meta=CLASS_META.get(cls_name,DEFAULT_META)
                            color,cv_lbl,label,emoji,group=(
                                meta["color"],meta["cv_label"],
                                meta["label"],meta["emoji"],meta["group"])
                        elif abs(yaw)>self.YAW_THRESH:
                            cls_name="lookingaround"
                            meta=CLASS_META["lookingaround"]
                            cls_name = self._vote_label(key, cls_name)
                            meta=CLASS_META.get(cls_name,DEFAULT_META)
                            color,cv_lbl,label,emoji,group=(
                                meta["color"],meta["cv_label"],
                                meta["label"],meta["emoji"],meta["group"])
                    if cls_name=="sleeping":
                        sub_info=f"EAR:{ear:.2f}"
                    elif cls_name=="lookingaround":
                        sub_info=f"Yaw:{yaw:.0f}d"

            # Alert
            if group in ALERT_GROUPS:
                dur_txt=f"({dur:.0f}s)" if dur>2 else ""
                alerts.append(f"{emoji} {cv_lbl} {dur_txt}  — person #{key}")

            by_class[cls_name]=by_class.get(cls_name,0)+1

            # ── Compact label — show stable ID ───────────────
            conf_str = f"{conf:.0%}"
            tag = f"S{key} {cv_lbl} {conf_str}"

            self._draw_box(ann,x1,y1,x2,y2,color,tag,sub_info)

            persons.append(PersonState(
                pid=pi+1,bbox=(x1,y1,x2,y2),track_id=key,
                cls_name=cls_name,cls_id=cls_id,conf=conf,
                group=group,emoji=emoji,label=label,color=color,
                ear=round(ear,3),pitch=round(pitch,1),yaw=round(yaw,1),
                dur=dur,is_alert=(group in ALERT_GROUPS),
            ))

        # Pose iskelet
        if pose_res and pose_res.pose_landmarks and self._mp_draw:
            self._mp_draw.draw_landmarks(
                ann,pose_res.pose_landmarks,
                self._mp_pose_mod.POSE_CONNECTIONS,
                self._mp_draw.DrawingSpec(color=(80,200,255),thickness=1,circle_radius=2),
                self._mp_draw.DrawingSpec(color=(140,140,140),thickness=1))

        # HUD bar smoothing — sinif sayilari son N frame uzerinden stabilize
        by_class_smooth = self._smooth_counts(by_class)

        result=FrameResult(
            timestamp=now,fps=round(self._fps,1),
            total=len(persons),by_class=by_class_smooth,
            alerts=alerts[:12],persons=persons)
        self._draw_hud(ann,result,W,H)
        return ann,result
