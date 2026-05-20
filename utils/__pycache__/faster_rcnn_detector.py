"""
ClassroomAI — Faster R-CNN Dedektörü v2
=========================================
Düzeltmeler:
  - num_classes checkpoint'ten otomatik okunur (size mismatch hatası çözüldü)
  - IoU tabanlı centroid tracker eklendi → YOLO gibi S{id} etiketleri
  - strict=False ile yükleme, eksik/fazla key'ler loglanır
"""

from __future__ import annotations
import cv2, numpy as np, time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, List

# ── CLASS_META ───────────────────────────────────────────────────────────────
CLASS_META: Dict[str, dict] = {
    "sleeping":         {"group":"alert",    "emoji":"😴", "cv_label":"UYUYOR",      "label":"UYUYOR",              "color":(30,  30, 220)},
    "lookingtelephone": {"group":"alert",    "emoji":"📱", "cv_label":"TELEFON",      "label":"TELEFONA BAKIYOR",    "color":(50,  50, 210)},
    "lookingaround":    {"group":"warn",     "emoji":"👀", "cv_label":"FARKLI YON",   "label":"FARKLI YÖNE BAKIYOR", "color":(0,  120, 230)},
    "lookingboard":     {"group":"positive", "emoji":"📋", "cv_label":"TAHTAYA",      "label":"TAHTAYA BAKIYOR",     "color":(0,  200,  80)},
    "lookingcomputer":  {"group":"positive", "emoji":"💻", "cv_label":"BILGISAYARA",  "label":"BİLGİSAYARA BAKIYOR","color":(200, 230,   0)},
    "reading":          {"group":"positive", "emoji":"📖", "cv_label":"OKUYOR",       "label":"OKUYOR",              "color":(180, 230,   0)},
    "raising_hand":     {"group":"positive", "emoji":"🙋", "cv_label":"EL KALDIRDI",  "label":"EL KALDIRDI",         "color":(255, 210,   0)},
    "stand":            {"group":"neutral",  "emoji":"🧍", "cv_label":"AYAKTA",       "label":"AYAKTA",              "color":(160, 160, 160)},
}
DEFAULT_META = {"group":"neutral","emoji":"?","cv_label":"TESPIT","label":"Tespit","color":(180,180,180)}
ALERT_GROUPS = {"alert","warn"}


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


# ════════════════════════════════════════════════════════════════════════════
#  IoU Tracker
# ════════════════════════════════════════════════════════════════════════════

class IoUTracker:
    def __init__(self, iou_thresh: float = 0.35, max_lost: int = 30):
        self.iou_thresh = iou_thresh
        self.max_lost   = max_lost
        self._next_id   = 1
        self._tracks: Dict[int, dict] = {}

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax1,ay1,ax2,ay2 = a
        bx1,by1,bx2,by2 = b
        ix1 = max(ax1,bx1); iy1 = max(ay1,by1)
        ix2 = min(ax2,bx2); iy2 = min(ay2,by2)
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        if inter == 0: return 0.0
        return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter + 1e-6)

    def update(self, bboxes: List[tuple]) -> List[int]:
        if not bboxes:
            for tid in list(self._tracks):
                self._tracks[tid]["lost"] += 1
                if self._tracks[tid]["lost"] > self.max_lost:
                    del self._tracks[tid]
            return []

        active_ids = list(self._tracks.keys())
        assigned   = [-1] * len(bboxes)
        used       = set()

        if active_ids:
            iou_mat = np.zeros((len(bboxes), len(active_ids)))
            for i, bb in enumerate(bboxes):
                for j, tid in enumerate(active_ids):
                    iou_mat[i,j] = self._iou(bb, self._tracks[tid]["bbox"])
            for idx in np.argsort(-iou_mat.ravel()):
                i, j = divmod(int(idx), len(active_ids))
                if iou_mat[i,j] < self.iou_thresh: break
                if assigned[i] != -1 or active_ids[j] in used: continue
                tid = active_ids[j]
                assigned[i] = tid
                used.add(tid)
                self._tracks[tid]["bbox"] = bboxes[i]
                self._tracks[tid]["lost"] = 0

        for i, bb in enumerate(bboxes):
            if assigned[i] == -1:
                nid = self._next_id; self._next_id += 1
                self._tracks[nid] = {"bbox": bb, "lost": 0}
                assigned[i] = nid

        matched = set(assigned)
        for tid in list(self._tracks):
            if tid not in matched:
                self._tracks[tid]["lost"] += 1
                if self._tracks[tid]["lost"] > self.max_lost:
                    del self._tracks[tid]
        return assigned


# ════════════════════════════════════════════════════════════════════════════
#  Checkpoint'ten num_classes Otomatik Oku
# ════════════════════════════════════════════════════════════════════════════

def _detect_num_classes_from_checkpoint(model_path: str) -> Optional[int]:
    """
    Checkpoint'teki gerçek num_classes_with_bg değerini tespit eder.

    Önce cls_score.weight[0] okunur (bg dahil toplam sınıf sayısı).
    Ardından bbox_pred.weight[0] / 4 ile çapraz kontrol yapılır.
    İkisi uyuşmuyorsa bbox_pred tabanlı değer tercih edilir çünkü
    box regression başlığı sınıf sayısını doğrudan kodlar.
    """
    try:
        import torch
        state = torch.load(model_path, map_location="cpu", weights_only=False)
        if hasattr(state, "state_dict"):
            state = state.state_dict()
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        if not isinstance(state, dict):
            return None

        cls_key  = "roi_heads.box_predictor.cls_score.weight"
        bbox_key = "roi_heads.box_predictor.bbox_pred.weight"

        n_cls  = int(state[cls_key].shape[0])  if cls_key  in state else None
        n_bbox = int(state[bbox_key].shape[0]) if bbox_key in state else None

        # bbox_pred shape[0] = num_classes_with_bg * 4
        n_bbox_classes = (n_bbox // 4) if n_bbox is not None else None

        if n_cls is not None and n_bbox_classes is not None:
            if n_cls != n_bbox_classes:
                print(f"[FRCNN] ⚠️  cls_score={n_cls} ile bbox_pred/4={n_bbox_classes} "
                      f"uyuşmuyor — bbox_pred tabanlı değer kullanılıyor.")
            # bbox_pred daha güvenilir: kesinlikle sınıf×4 formatında
            n = n_bbox_classes
        elif n_cls is not None:
            n = n_cls
        elif n_bbox_classes is not None:
            n = n_bbox_classes
        else:
            return None

        print(f"[FRCNN] Checkpoint'ten okunan num_classes_with_bg: {n}  "
              f"(sınıf sayısı={n-1})")
        return n
    except Exception as e:
        print(f"[FRCNN] Otomatik num_classes tespiti başarısız: {e}")
        return None


# ════════════════════════════════════════════════════════════════════════════
#  Backend
# ════════════════════════════════════════════════════════════════════════════

_HAS_TORCH = _HAS_DETECTRON2 = False
try:
    import torch; _HAS_TORCH = True
except ImportError: pass
try:
    import detectron2                                       # type: ignore
    from detectron2.config import get_cfg                   # type: ignore
    from detectron2.engine import DefaultPredictor          # type: ignore
    from detectron2.model_zoo import model_zoo              # type: ignore
    _HAS_DETECTRON2 = True
except ImportError: pass


# ════════════════════════════════════════════════════════════════════════════
#  Ana Dedektör
# ════════════════════════════════════════════════════════════════════════════

class FasterRCNNDetector:
    CONF_THRESH = 0.50
    NMS_THRESH  = 0.45

    def __init__(
        self,
        model_path:  str,
        class_names: Optional[List[str]] = None,
        conf_thresh: float               = 0.50,
        device:      Optional[str]       = None,
        num_classes: Optional[int]       = None,
    ):
        self.model_path  = str(model_path)
        self.CONF_THRESH = conf_thresh
        self._prev_t     = time.time()
        self._fps        = 0.0
        self._mode       = "none"
        self._model_info_str = "Faster R-CNN (yüklenmedi)"
        self._predictor  = None
        self._torch_model= None
        self._torch_device = None

        self.class_names = class_names if class_names else list(CLASS_META.keys())

        self._device = "cpu"   # Karşılaştırma modunda GPU context çakışmasını önlemek için CPU zorunlu
        print(f"[FRCNN] CPU modunda çalışıyor (CUDA context koruması)")

        # ── num_classes: checkpoint > parametre > tahmin ─────────────────────
        auto = _detect_num_classes_from_checkpoint(self.model_path)
        if auto is not None:
            self.num_classes_with_bg = auto          # bg dahil (checkpoint'ten)
            self.num_classes         = auto - 1      # bg hariç
        elif num_classes is not None:
            self.num_classes         = num_classes
            self.num_classes_with_bg = num_classes + 1
        else:
            self.num_classes         = len(self.class_names)
            self.num_classes_with_bg = self.num_classes + 1

        self._tracker   = IoUTracker()
        self._dur_start: Dict[int,float] = {}
        self._dur_cls:   Dict[int,str]   = {}

        self._load_model()

    # ── Model Yükleme ────────────────────────────────────────────────────────

    def _load_model(self):
        if not Path(self.model_path).exists():
            print(f"[FRCNN] Dosya bulunamadı: {self.model_path}"); return

        # Detectron2
        if _HAS_DETECTRON2:
            try:
                cfg = get_cfg()
                cfg.merge_from_file(model_zoo.get_config_file(
                    "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
                cfg.MODEL.ROI_HEADS.NUM_CLASSES       = self.num_classes
                cfg.MODEL.WEIGHTS                     = self.model_path
                cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.CONF_THRESH
                cfg.MODEL.NMS_THRESH_TEST             = self.NMS_THRESH
                cfg.MODEL.DEVICE                      = self._device
                self._predictor      = DefaultPredictor(cfg)
                self._mode           = "detectron2"
                self._model_info_str = (f"Faster R-CNN · Detectron2 · "
                                        f"{self.num_classes} sınıf · {self._device.upper()}")
                print(f"[FRCNN] ✅ Detectron2 yüklendi: {Path(self.model_path).name}")
                return
            except Exception as e:
                print(f"[FRCNN] Detectron2 başarısız: {e}")

        # torchvision
        if _HAS_TORCH:
            try:
                import torch
                import torchvision
                from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

                # ── Checkpoint'i oku ──────────────────────────────────────────
                state = torch.load(self.model_path, map_location=self._device,
                                   weights_only=False)
                if hasattr(state, "state_dict"):
                    state = state.state_dict()
                elif isinstance(state, dict) and "model" in state:
                    state = state["model"]

                # ── Checkpoint'teki gerçek predictor boyutlarını oku ──────────
                # cls_score ve bbox_pred boyutları farklı olabilir (tutarsız checkpoint).
                # Her birini doğrudan checkpoint'teki weight'ten okuyoruz.
                cls_key  = "roi_heads.box_predictor.cls_score.weight"
                bbox_key = "roi_heads.box_predictor.bbox_pred.weight"

                if isinstance(state, dict) and cls_key in state:
                    n_cls_with_bg = int(state[cls_key].shape[0])   # cls_score boyutu
                else:
                    n_cls_with_bg = self.num_classes_with_bg

                if isinstance(state, dict) and bbox_key in state:
                    n_bbox_with_bg = int(state[bbox_key].shape[0]) // 4  # bbox_pred/4
                else:
                    n_bbox_with_bg = n_cls_with_bg

                # İkisi uyuşmuyorsa: model önce cls_score ile kurulur,
                # bbox_pred için ek bir düzeltme katmanı eklenir.
                # En güvenli yaklaşım: cls_score'u temel al, bbox_pred'i manuel yükle.
                print(f"[FRCNN] cls_score num_classes_with_bg={n_cls_with_bg}, "
                      f"bbox_pred num_classes_with_bg={n_bbox_with_bg}")

                # ── Modeli kur: cls ve bbox head'leri ayrı boyutlarla ─────────
                # FastRCNNPredictor her ikisini aynı num_classes ile kurar.
                # Checkpoint'te farklıysa, Linear katmanları elle ayarlıyoruz.
                import torch.nn as nn
                model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
                in_f  = model.roi_heads.box_predictor.cls_score.in_features

                # Önce standart predictor kur (cls_score boyutuna göre)
                model.roi_heads.box_predictor = FastRCNNPredictor(in_f, n_cls_with_bg)

                # bbox_pred boyutu farklıysa — o Linear'ı ayrıca yeniden boyutla
                if n_bbox_with_bg != n_cls_with_bg:
                    model.roi_heads.box_predictor.bbox_pred = nn.Linear(
                        in_f, n_bbox_with_bg * 4)
                    print(f"[FRCNN] bbox_pred ayrıca {n_bbox_with_bg*4} çıkışlı "
                          f"Linear olarak ayarlandı.")

                if isinstance(state, dict):
                    # ── Boyut uyuşmayan key'leri state_dict'ten çıkar ─────────
                    # PyTorch bazı versiyonlarında strict=False bile size
                    # mismatch'te RuntimeError fırlatır.
                    model_state = model.state_dict()
                    filtered = {}
                    skipped  = []
                    for k, v in state.items():
                        if k in model_state:
                            if model_state[k].shape == v.shape:
                                filtered[k] = v
                            else:
                                skipped.append(
                                    f"{k}: ckpt={tuple(v.shape)} "
                                    f"model={tuple(model_state[k].shape)}")
                        # key modelde yoksa atla

                    if skipped:
                        print(f"[FRCNN] ⚠️  Hâlâ uyuşmayan {len(skipped)} key (atlandı):")
                        for s in skipped[:6]:
                            print(f"         {s}")
                    else:
                        print(f"[FRCNN] ✓ Tüm key boyutları eşleşti.")

                    miss, unex = model.load_state_dict(filtered, strict=False)
                    miss_real = [k for k in miss if "box_predictor" not in k]
                    if miss_real:
                        print(f"[FRCNN] Yüklenemeyen key ({len(miss_real)}): {miss_real[:3]}")

                    # Sınıf sayısını güncelle: cls_score kaç sınıf varsa o geçerli
                    self.num_classes_with_bg = n_cls_with_bg
                    self.num_classes         = n_cls_with_bg - 1
                    print(f"[FRCNN] Yükleme tamam — "
                          f"{len(filtered)}/{len(state)} key yüklendi, "
                          f"{len(skipped)} key atlandı.")
                else:
                    model = state

                model.to(self._device).eval()
                self._torch_model  = model
                self._torch_device = torch.device(self._device)
                self._mode         = "torchvision"
                self._model_info_str = (f"Faster R-CNN · torchvision · "
                                        f"{self.num_classes} sınıf · {self._device.upper()}")
                print(f"[FRCNN] ✅ torchvision yüklendi: {Path(self.model_path).name}")
                print(f"        num_classes_with_bg={self.num_classes_with_bg}  "
                      f"sınıflar={self.class_names}")
                return
            except Exception as e:
                import traceback
                print(f"[FRCNN] torchvision başarısız: {e}")
                traceback.print_exc()

        print("[FRCNN] ❌ Hiçbir backend kullanılamadı.")

    # ── Özellikler ───────────────────────────────────────────────────────────

    @property
    def model_info(self) -> str: return self._model_info_str
    @property
    def _yolo_mode(self) -> str: return self._mode

    # ── Süre ─────────────────────────────────────────────────────────────────

    def _update_dur(self, track_id: int, cls_name: str) -> float:
        now = time.time()
        if self._dur_cls.get(track_id) != cls_name:
            self._dur_start[track_id] = now
            self._dur_cls[track_id]   = cls_name
        return round(now - self._dur_start.get(track_id, now), 1)

    # ── Parse ─────────────────────────────────────────────────────────────────

    def _parse_d2(self, out, W, H):
        insts = out["instances"].to("cpu")
        boxes = insts.pred_boxes.tensor.numpy() if len(insts) else np.zeros((0,4))
        scores= insts.scores.numpy()            if len(insts) else np.zeros(0)
        labels= insts.pred_classes.numpy()      if len(insts) else np.zeros(0,int)
        return [(max(0,int(x1)),max(0,int(y1)),min(W,int(x2)),min(H,int(y2)),
                 float(s),int(c))
                for (x1,y1,x2,y2),s,c in zip(boxes,scores,labels) if s>=self.CONF_THRESH]

    def _parse_tv(self, out, W, H):
        o=out[0]
        boxes =o["boxes"].detach().cpu().numpy()
        scores=o["scores"].detach().cpu().numpy()
        labels=o["labels"].detach().cpu().numpy()
        res=[]
        for (x1,y1,x2,y2),s,c in zip(boxes,scores,labels):
            if s < self.CONF_THRESH: continue
            ci = int(c) - 1   # torchvision label 1-indexed (0=background)
            if ci < 0: continue
            if ci >= len(self.class_names):
                ci = len(self.class_names) - 1   # sınır aşımına karşı
            res.append((max(0,int(x1)),max(0,int(y1)),min(W,int(x2)),min(H,int(y2)),float(s),ci))
        return res

    # ── Çizim ─────────────────────────────────────────────────────────────────

    def _draw_box(self, frame, x1,y1,x2,y2, color, tag):
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
        (tw,th),_=cv2.getTextSize(tag,cv2.FONT_HERSHEY_DUPLEX,0.52,1)
        cv2.rectangle(frame,(x1,y1-th-10),(x1+tw+8,y1),color,-1)
        cv2.putText(frame,tag,(x1+4,y1-5),cv2.FONT_HERSHEY_DUPLEX,0.52,(255,255,255),1,cv2.LINE_AA)

    def _draw_hud(self, frame, result, W, H):
        ov=frame.copy()
        cv2.rectangle(ov,(10,10),(270,160),(15,18,26),-1)
        cv2.addWeighted(ov,0.78,frame,0.22,0,frame)
        cv2.putText(frame,"CLASSROOM AI [FRCNN]",(18,33),cv2.FONT_HERSHEY_DUPLEX,0.55,(0,200,255),1,cv2.LINE_AA)
        cv2.line(frame,(18,40),(265,40),(55,65,80),1)
        rows=[(f"Toplam  : {result.total}",(200,200,200)),(f"FPS     : {result.fps:.1f}",(100,200,200))]
        for cn,cnt in list(result.by_class.items())[:5]:
            meta=CLASS_META.get(cn,DEFAULT_META)
            rows.append((f"{meta['cv_label'][:10]:10s}: {cnt}",meta["color"]))
        for j,(txt,col) in enumerate(rows):
            cv2.putText(frame,txt,(18,60+j*19),cv2.FONT_HERSHEY_SIMPLEX,0.44,col,1,cv2.LINE_AA)
        cv2.putText(frame,time.strftime("%H:%M:%S"),(W-90,H-10),cv2.FONT_HERSHEY_SIMPLEX,0.44,(130,130,130),1,cv2.LINE_AA)

    # ── Ana Analiz ────────────────────────────────────────────────────────────

    def analyze_frame(self, frame: np.ndarray):
        if self._mode == "none":
            return frame.copy(), FrameResult(time.time(),0.0,0,{},[],[])

        H,W = frame.shape[:2]
        ann  = frame.copy()
        now  = time.time()
        self._fps    = 1.0/max(now-self._prev_t,1e-6)
        self._prev_t = now

        raw=[]
        if self._mode=="detectron2" and self._predictor:
            try: raw=self._parse_d2(self._predictor(frame),W,H)
            except Exception as e: print(f"[FRCNN] {e}")

        elif self._mode=="torchvision" and self._torch_model:
            try:
                import torch
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                t=torch.from_numpy(rgb).permute(2,0,1).float()/255.0
                t=t.unsqueeze(0).to(self._torch_device)
                with torch.no_grad():
                    raw=self._parse_tv(self._torch_model(t),W,H)
            except RuntimeError as e:
                err_str = str(e)
                if "CUDA" in err_str or "device-side" in err_str:
                    print(f"[FRCNN] CUDA hatası — CPU'ya geçiliyor: {err_str[:80]}")
                    try:
                        import torch
                        self._torch_device = torch.device("cpu")
                        self._torch_model = self._torch_model.cpu()
                        self._device = "cpu"
                        # Tek tekrar dene
                        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                        t=torch.from_numpy(rgb).permute(2,0,1).float()/255.0
                        t=t.unsqueeze(0)
                        with torch.no_grad():
                            raw=self._parse_tv(self._torch_model(t),W,H)
                    except Exception as e2:
                        print(f"[FRCNN] CPU fallback da başarısız: {e2}")
                else:
                    print(f"[FRCNN] {e}")

        # Tracker
        bboxes   = [(x1,y1,x2,y2) for (x1,y1,x2,y2,*_) in raw]
        track_ids= self._tracker.update(bboxes)

        persons=[]; by_class={}; alerts=[]

        for pi,(x1,y1,x2,y2,conf,cls_id) in enumerate(raw):
            tid = track_ids[pi] if pi<len(track_ids) else pi+1
            cls_name = (self.class_names[cls_id]
                        if cls_id<len(self.class_names) else f"class_{cls_id}")
            meta  = CLASS_META.get(cls_name,DEFAULT_META)
            color,cv_lb,label,emoji,group = (meta["color"],meta["cv_label"],
                                              meta["label"],meta["emoji"],meta["group"])
            by_class[cls_name]=by_class.get(cls_name,0)+1
            dur=self._update_dur(tid,cls_name)
            if group in ALERT_GROUPS:
                dur_txt=f"({dur:.0f}s)" if dur>2 else ""
                alerts.append(f"{emoji} {cv_lb} {dur_txt}  — kişi S#{tid}")
            self._draw_box(ann,x1,y1,x2,y2,color,f"S{tid} {cv_lb} {conf:.0%}")
            persons.append(PersonState(pid=pi+1,bbox=(x1,y1,x2,y2),track_id=tid,
                cls_name=cls_name,cls_id=cls_id,conf=conf,group=group,emoji=emoji,
                label=label,color=color,dur=dur,is_alert=(group in ALERT_GROUPS)))

        result=FrameResult(timestamp=now,fps=round(self._fps,1),total=len(persons),
                           by_class=by_class,alerts=alerts[:12],persons=persons)
        self._draw_hud(ann,result,W,H)
        return ann,result

    def set_conf_thresh(self,v:float):
        self.CONF_THRESH=v
        if self._mode=="detectron2" and self._predictor:
            try: self._predictor.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST=v
            except: pass
