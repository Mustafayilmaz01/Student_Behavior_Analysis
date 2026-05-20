"""
ClassroomAI — RT-DETR Detector
===============================
Runs Ultralytics RT-DETR model with the same interface as HybridDetector.
  - analyze_frame(frame) → (annotated_frame, FrameResult)
  - model_info, CONF_THRESH, set_conf_thresh() — comparison_tab compatible
  - IoU-based tracker — S{id} labels like YOLO
"""

from __future__ import annotations
import cv2, numpy as np, time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List

# ── CLASS_META (identical to yolo_detector.py) ─────────────────────────────
CLASS_META: Dict[str, dict] = {
    "sleeping":         {"group":"alert",    "emoji":"😴", "cv_label":"SLEEPING",
                         "label":"Sleeping",              "color":(30,  30, 220)},
    "lookingtelephone": {"group":"alert",    "emoji":"📱", "cv_label":"PHONE",
                         "label":"Looking at Phone",    "color":(50,  50, 210)},
    "lookingaround":    {"group":"warn",     "emoji":"👀", "cv_label":"LOOKING AROUND",
                         "label":"Looking Around", "color":(0,  120, 230)},
    "lookingboard":     {"group":"positive", "emoji":"📋", "cv_label":"BOARD",
                         "label":"Looking at Board",     "color":(0,  200,  80)},
    "lookingcomputer":  {"group":"positive", "emoji":"💻", "cv_label":"COMPUTER",
                         "label":"Looking at Computer", "color":(200, 230,   0)},
    "reading":          {"group":"positive", "emoji":"📖", "cv_label":"READING",
                         "label":"Reading",              "color":(180, 230,   0)},
    "raising_hand":     {"group":"positive", "emoji":"🙋", "cv_label":"RAISING HAND",
                         "label":"Raising Hand",         "color":(255, 210,   0)},
    "stand":            {"group":"neutral",  "emoji":"🧍", "cv_label":"STANDING",
                         "label":"Standing",              "color":(160, 160, 160)},
}
DEFAULT_META = {"group":"neutral","emoji":"?","cv_label":"DETECTED",
                "label":"Detected","color":(180,180,180)}
ALERT_GROUPS = {"alert","warn"}


# ── Data structures (identical to yolo_detector.py) ────────────────────────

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
    color:    tuple = (0, 200, 50)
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
    by_class:  Dict[str, int]
    alerts:    List[str]
    persons:   List[PersonState]

    @property
    def sleeping(self):         return self.by_class.get("sleeping", 0)
    @property
    def raising_hand(self):     return self.by_class.get("raising_hand", 0)
    @property
    def lookingtelephone(self): return self.by_class.get("lookingtelephone", 0)
    @property
    def lookingaround(self):    return self.by_class.get("lookingaround", 0)
    @property
    def lookingboard(self):     return self.by_class.get("lookingboard", 0)
    @property
    def lookingcomputer(self):  return self.by_class.get("lookingcomputer", 0)
    @property
    def reading(self):          return self.by_class.get("reading", 0)
    @property
    def stand(self):            return self.by_class.get("stand", 0)


# ── IoU Tracker ───────────────────────────────────────────────────────────────

class _IoUTracker:
    def __init__(self, iou_thresh: float = 0.35, max_lost: int = 30):
        self.iou_thresh = iou_thresh
        self.max_lost   = max_lost
        self._next_id   = 1
        self._tracks: Dict[int, dict] = {}

    @staticmethod
    def _iou(a, b) -> float:
        ax1,ay1,ax2,ay2 = a
        bx1,by1,bx2,by2 = b
        ix1=max(ax1,bx1); iy1=max(ay1,by1)
        ix2=min(ax2,bx2); iy2=min(ay2,by2)
        inter=max(0,ix2-ix1)*max(0,iy2-iy1)
        if inter==0: return 0.0
        return inter/((ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter+1e-6)

    def update(self, bboxes: List[tuple]) -> List[int]:
        if not bboxes:
            for tid in list(self._tracks):
                self._tracks[tid]["lost"] += 1
                if self._tracks[tid]["lost"] > self.max_lost:
                    del self._tracks[tid]
            return []

        active = list(self._tracks.keys())
        assigned = [-1]*len(bboxes)
        used = set()

        if active:
            mat = np.zeros((len(bboxes), len(active)))
            for i,bb in enumerate(bboxes):
                for j,tid in enumerate(active):
                    mat[i,j]=self._iou(bb, self._tracks[tid]["bbox"])
            for idx in np.argsort(-mat.ravel()):
                i,j=divmod(int(idx), len(active))
                if mat[i,j]<self.iou_thresh: break
                if assigned[i]!=-1 or active[j] in used: continue
                tid=active[j]
                assigned[i]=tid; used.add(tid)
                self._tracks[tid]={"bbox":bboxes[i],"lost":0}

        for i,bb in enumerate(bboxes):
            if assigned[i]==-1:
                nid=self._next_id; self._next_id+=1
                self._tracks[nid]={"bbox":bb,"lost":0}
                assigned[i]=nid

        for tid in list(self._tracks):
            if tid not in set(assigned):
                self._tracks[tid]["lost"]+=1
                if self._tracks[tid]["lost"]>self.max_lost:
                    del self._tracks[tid]
        return assigned


# ══════════════════════════════════════════════════════════════════════════════
#  Main Detector
# ══════════════════════════════════════════════════════════════════════════════

class RTDETRDetector:
    """
    RT-DETR detector — fully compatible with comparison_tab.

    Usage:
        det = RTDETRDetector("runs/detect/3_rtdetr/weights/best.pt")
        ann, result = det.analyze_frame(frame)
    """
    CONF_THRESH = 0.35
    IOU_THRESH  = 0.45

    def __init__(
        self,
        model_path:  str,
        conf_thresh: float          = 0.35,
        device:      Optional[str]  = None,
    ):
        self.model_path  = str(model_path)
        self.CONF_THRESH = conf_thresh
        self._prev_t     = time.time()
        self._fps        = 0.0
        self._model      = None
        self._mode       = "none"
        self._model_info_str = "RT-DETR (not loaded)"
        self.class_names: List[str] = []

        # Select device
        if device:
            self._device = device
        else:
            try:
                import torch
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self._device = "cpu"

        self._tracker    = _IoUTracker()
        self._dur_start: Dict[int,float] = {}
        self._dur_cls:   Dict[int,str]   = {}

        self._load_model()

    # ── Model loading ───────────────────────────────────────────────────────

    def _load_model(self):
        if not Path(self.model_path).exists():
            print(f"[RTDETR] ❌ File not found: {self.model_path}")
            return
        try:
            from ultralytics import RTDETR
            self._model = RTDETR(self.model_path)
            self._model.to(self._device)
            self.class_names = list(self._model.names.values())
            self._mode = "rtdetr"
            self._model_info_str = (
                f"RT-DETR · {len(self.class_names)} classes · "
                f"{self._device.upper()} · {Path(self.model_path).name}"
            )
            print(f"[RTDETR] ✅ Loaded: {Path(self.model_path).name}")
            print(f"         Classes: {self.class_names}")
        except ImportError:
            print("[RTDETR] ❌ ultralytics not installed: pip install ultralytics")
        except Exception as e:
            import traceback
            print(f"[RTDETR] ❌ Load error: {e}")
            traceback.print_exc()

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def model_info(self) -> str:
        return self._model_info_str

    @property
    def _yolo_mode(self) -> str:
        return self._mode

    # ── Duration tracking ────────────────────────────────────────────────────

    def _update_dur(self, track_id: int, cls_name: str) -> float:
        now = time.time()
        if self._dur_cls.get(track_id) != cls_name:
            self._dur_start[track_id] = now
            self._dur_cls[track_id]   = cls_name
        return round(now - self._dur_start.get(track_id, now), 1)

    # ── Drawing ──────────────────────────────────────────────────────────────

    def _draw_box(self, frame, x1, y1, x2, y2, color, tag):
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        (tw,th),_ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.52, 1)
        cv2.rectangle(frame, (x1,y1-th-10), (x1+tw+8,y1), color, -1)
        cv2.putText(frame, tag, (x1+4,y1-5),
                    cv2.FONT_HERSHEY_DUPLEX, 0.52, (255,255,255), 1, cv2.LINE_AA)

    def _draw_hud(self, frame, result, W, H):
        ov = frame.copy()
        cv2.rectangle(ov, (10,10), (270,160), (15,18,26), -1)
        cv2.addWeighted(ov, 0.78, frame, 0.22, 0, frame)
        cv2.putText(frame, "CLASSROOM AI [RTDETR]", (18,33),
                    cv2.FONT_HERSHEY_DUPLEX, 0.52, (0,200,255), 1, cv2.LINE_AA)
        cv2.line(frame, (18,40), (265,40), (55,65,80), 1)
        rows = [
            (f"Total   : {result.total}", (200,200,200)),
            (f"FPS     : {result.fps:.1f}", (100,200,200)),
        ]
        for cn, cnt in list(result.by_class.items())[:5]:
            meta = CLASS_META.get(cn, DEFAULT_META)
            rows.append((f"{meta['cv_label'][:10]:10s}: {cnt}", meta["color"]))
        for j,(txt,col) in enumerate(rows):
            cv2.putText(frame, txt, (18,60+j*19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        cv2.putText(frame, time.strftime("%H:%M:%S"), (W-90,H-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130,130,130), 1, cv2.LINE_AA)

    # ── Main analysis ────────────────────────────────────────────────────────

    def analyze_frame(self, frame: np.ndarray):
        if self._mode == "none" or self._model is None:
            return frame.copy(), FrameResult(time.time(), 0.0, 0, {}, [], [])

        H, W = frame.shape[:2]
        ann  = frame.copy()
        now  = time.time()
        self._fps    = 1.0 / max(now - self._prev_t, 1e-6)
        self._prev_t = now

        # ── RT-DETR inference ─────────────────────────────────────────────────
        raw = []
        try:
            results = self._model.predict(
                frame,
                verbose=False,
                conf=self.CONF_THRESH,
                iou=self.IOU_THRESH,
                device=self._device,
            )
            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    x1,y1 = max(0,x1), max(0,y1)
                    x2,y2 = min(W,x2), min(H,y2)
                    if x2>x1 and y2>y1:
                        raw.append((x1,y1,x2,y2,conf,cls_id))
        except Exception as e:
            err = str(e)
            if "CUDA" in err or "device-side" in err:
                print("[RTDETR] CUDA error — switching to CPU")
                try:
                    self._device = "cpu"
                    self._model.to("cpu")
                    results = self._model.predict(
                        frame, verbose=False,
                        conf=self.CONF_THRESH, iou=self.IOU_THRESH, device="cpu")
                    for r in results:
                        if r.boxes is None: continue
                        for box in r.boxes:
                            cls_id=int(box.cls[0]); conf=float(box.conf[0])
                            x1,y1,x2,y2=map(int,box.xyxy[0])
                            x1,y1=max(0,x1),max(0,y1); x2,y2=min(W,x2),min(H,y2)
                            if x2>x1 and y2>y1:
                                raw.append((x1,y1,x2,y2,conf,cls_id))
                except Exception as e2:
                    print(f"[RTDETR] CPU fallback failed: {e2}")
            else:
                print(f"[RTDETR] Inference error: {err[:150]}")

        # ── IoU Tracker ───────────────────────────────────────────────────────
        bboxes    = [(x1,y1,x2,y2) for (x1,y1,x2,y2,*_) in raw]
        track_ids = self._tracker.update(bboxes)

        persons: List[PersonState] = []
        by_class: Dict[str,int]   = {}
        alerts:   List[str]        = []

        for pi, (x1,y1,x2,y2,conf,cls_id) in enumerate(raw):
            tid      = track_ids[pi] if pi < len(track_ids) else pi+1
            cls_name = (self.class_names[cls_id]
                        if cls_id < len(self.class_names) else f"class_{cls_id}")
            meta     = CLASS_META.get(cls_name, DEFAULT_META)
            color    = meta["color"]
            cv_lb    = meta["cv_label"]
            label    = meta["label"]
            emoji    = meta["emoji"]
            group    = meta["group"]

            by_class[cls_name] = by_class.get(cls_name, 0) + 1
            dur = self._update_dur(tid, cls_name)

            if group in ALERT_GROUPS:
                dur_txt = f"({dur:.0f}s)" if dur > 2 else ""
                alerts.append(f"{emoji} {cv_lb} {dur_txt}  — person S#{tid}")

            tag = f"S{tid} {cv_lb} {conf:.0%}"
            self._draw_box(ann, x1,y1,x2,y2, color, tag)

            persons.append(PersonState(
                pid=pi+1, bbox=(x1,y1,x2,y2), track_id=tid,
                cls_name=cls_name, cls_id=cls_id, conf=conf,
                group=group, emoji=emoji, label=label, color=color,
                dur=dur, is_alert=(group in ALERT_GROUPS),
            ))

        result = FrameResult(
            timestamp=now, fps=round(self._fps,1),
            total=len(persons), by_class=by_class,
            alerts=alerts[:12], persons=persons,
        )
        self._draw_hud(ann, result, W, H)
        return ann, result

    # ── Settings ────────────────────────────────────────────────────────────

    def set_conf_thresh(self, v: float):
        self.CONF_THRESH = v
