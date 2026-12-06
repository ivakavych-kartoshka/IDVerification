from typing import Any, Dict, List, Optional, Tuple
import io
import os
import numpy as np
from PIL import Image, ImageOps
import cv2
import onnxruntime as ort

# Standard ArcFace 5-point template for a 112x112 aligned face.
# Order: left eye, right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# MediaPipe FaceMesh indices matching the 5 template points (image coordinates).
LM_ORDER = [33, 263, 1, 61, 291]

# Cosine-similarity thresholds on L2-normalized ArcFace embeddings.
# Higher score = more similar. Measured on real data: genuine selfie-vs-ID
# face ~0.31..1.0, different people < 0.15. Overridable via env to calibrate.
MATCH_THRESHOLD = float(os.environ.get("AI_MATCH_SCORE", 0.10))
PARTIAL_THRESHOLD = float(os.environ.get("AI_PARTIAL_SCORE", 0.05))
LIVENESS_CONSISTENCY_THRESHOLD = float(
    os.environ.get("AI_LIVENESS_CONSISTENCY_SCORE", max(MATCH_THRESHOLD, 0.15))
)


class FaceService:
    def __init__(self):
        self._det_session = None
        self._det_input_name = None
        self._det_output_names = None
        # version-RFB-640 expects a fixed 480x640 (HxW) input; cv2.resize takes
        # (width, height), so store it that way.  Feeding anything else makes
        # onnxruntime raise and the detector silently falls back to Haar.
        self._det_size = (640, 480)

        self._rec_session = None
        self._rec_input_name = None
        self._rec_output_name = None

        self._landmarker = None
        self._mp = None

    # ------------------------------------------------------------- detector
    def _init_detector(self):
        if self._det_session is not None:
            return
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models", "version-RFB-640.onnx")
        if not os.path.exists(model_path):
            raise RuntimeError(f"Detector model not found: {model_path}")
        providers = ["CPUExecutionProvider"]
        self._det_session = ort.InferenceSession(model_path, providers=providers)
        self._det_input_name = self._det_session.get_inputs()[0].name
        self._det_output_names = [o.name for o in self._det_session.get_outputs()]

    # ----------------------------------------------------------- recognizer
    def _init_recognizer(self):
        if self._rec_session is not None:
            return
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models", "recognition.onnx")
        if not os.path.exists(model_path):
            raise RuntimeError(f"Recognition model not found: {model_path}")
        providers = ["CPUExecutionProvider"]
        self._rec_session = ort.InferenceSession(model_path, providers=providers)
        self._rec_input_name = self._rec_session.get_inputs()[0].name
        self._rec_output_name = self._rec_session.get_outputs()[0].name

    # ----------------------------------------------------------- landmarks
    def _get_landmarker(self):
        if self._landmarker is not None:
            return self._landmarker
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "models",
            "face_landmarker.task",
        )
        if not os.path.exists(model_path):
            raise RuntimeError(f"Face landmarker model not found: {model_path}")
        options = vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._mp = mp
        return self._landmarker

    def landmarks5(self, img_rgb: np.ndarray) -> Optional[np.ndarray]:
        try:
            landmarker = self._get_landmarker()
            mp = self._mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
            result = landmarker.detect(mp_image)
        except Exception:
            return None
        if not result.face_landmarks:
            return None
        lms = result.face_landmarks[0]
        h, w = img_rgb.shape[:2]
        pts = [[lms[i].x * w, lms[i].y * h] for i in LM_ORDER]
        return np.array(pts, dtype=np.float32)

    @staticmethod
    def load_image(content: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(content))
        img = ImageOps.exif_transpose(img).convert("RGB")
        return np.array(img)

    # ----------------------------------------------------------- alignment
    @staticmethod
    def align_face(img_rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
        tform, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_DST, method=cv2.LMEDS)
        if tform is None:
            tform = cv2.getAffineTransform(pts[:3], ARCFACE_DST[:3])
        return cv2.warpAffine(img_rgb, tform, (112, 112), borderMode=cv2.BORDER_REPLICATE)

    # ---------------------------------------------------------- embedding
    def embed(self, aligned_rgb: np.ndarray) -> np.ndarray:
        self._init_recognizer()
        img = (aligned_rgb.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
        blob = np.ascontiguousarray(img.transpose(2, 0, 1)[None, ...])
        out = self._rec_session.run([self._rec_output_name], {self._rec_input_name: blob})[0][0]
        norm = np.linalg.norm(out) + 1e-6
        return out / norm

    @staticmethod
    def _downscale_max(img_rgb: np.ndarray, max_dim: int = 1600) -> np.ndarray:
        """Cap the longest side before landmark/detection passes to avoid huge buffers and excessive tiling."""
        h, w = img_rgb.shape[:2]
        longest = max(h, w)
        if longest <= max_dim:
            return img_rgb
        scale = max_dim / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _tile_images(img_rgb: np.ndarray, tile: int = 800, overlap: float = 0.5) -> List[np.ndarray]:
        h, w = img_rgb.shape[:2]
        if max(h, w) <= tile + 200 or h <= tile or w <= tile:
            return [img_rgb]
        step = max(1, int(tile * (1 - overlap)))
        tiles: List[np.ndarray] = []
        for y in range(0, max(h - tile, 0) + 1, step):
            y2 = min(y + tile, h)
            if y2 - y < 64:
                continue
            for x in range(0, max(w - tile, 0) + 1, step):
                x2 = min(x + tile, w)
                if x2 - x < 64:
                    continue
                tiles.append(img_rgb[y:y2, x:x2])
        return tiles if tiles else [img_rgb]

    @staticmethod
    def _crop_square(img_rgb: np.ndarray, box) -> Optional[np.ndarray]:
        x, y, wd, ht = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        side = max(wd, ht)
        mx, my = int(side * 0.30), int(side * 0.30)
        x0, y0 = max(0, x - mx), max(0, y - my)
        x1, y1 = min(img_rgb.shape[1], x + wd + mx), min(img_rgb.shape[0], y + ht + my)
        if x1 <= x0 or y1 <= y0:
            return None
        return img_rgb[y0:y1, x0:x1]

    def _embed_from_box(self, img_rgb: np.ndarray, box) -> Optional[np.ndarray]:
        """Crop a detected face box, try landmark alignment on the tight crop, then embed."""
        crop = self._crop_square(img_rgb, box)
        if crop is None:
            return None
        pts = self.landmarks5(crop)
        if pts is not None:
            return self.embed(self.align_face(crop, pts))
        resized = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)
        return self.embed(resized)

    @staticmethod
    def _norm_box_from_landmarks(
        pts: np.ndarray,
        img_w: int,
        img_h: int,
        off_x: int = 0,
        off_y: int = 0,
        full_w: Optional[int] = None,
        full_h: Optional[int] = None,
    ) -> Dict[str, float]:
        fw = float(full_w or img_w)
        fh = float(full_h or img_h)
        xs = pts[:, 0] + off_x
        ys = pts[:, 1] + off_y
        eye_dist = max(float(np.hypot(pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1])), 12.0)
        cx = float(np.mean(xs))
        cy = float(np.mean(ys))
        half_w = eye_dist * 1.45
        half_h = eye_dist * 1.85
        x1 = max(0.0, cx - half_w)
        y1 = max(0.0, cy - half_h * 0.92)
        x2 = min(fw, cx + half_w)
        y2 = min(fh, cy + half_h * 1.08)
        return {
            "x": round(x1 / fw, 4),
            "y": round(y1 / fh, 4),
            "w": round(max(1.0, x2 - x1) / fw, 4),
            "h": round(max(1.0, y2 - y1) / fh, 4),
        }

    @staticmethod
    def _norm_box_from_rect(
        box: Tuple[int, int, int, int],
        img_w: int,
        img_h: int,
        off_x: int = 0,
        off_y: int = 0,
        full_w: Optional[int] = None,
        full_h: Optional[int] = None,
    ) -> Dict[str, float]:
        fw = float(full_w or img_w)
        fh = float(full_h or img_h)
        bx, by, bw, bh = box
        pad_x = bw * 0.25
        pad_y = bh * 0.25
        x1 = max(0.0, bx + off_x - pad_x)
        y1 = max(0.0, by + off_y - pad_y)
        x2 = min(fw, bx + off_x + bw + pad_x)
        y2 = min(fh, by + off_y + bh + pad_y)
        return {
            "x": round(x1 / fw, 4),
            "y": round(y1 / fh, 4),
            "w": round(max(1.0, x2 - x1) / fw, 4),
            "h": round(max(1.0, y2 - y1) / fh, 4),
        }

    def _aligned_embedding_with_box(
        self, img_rgb: np.ndarray, is_id_card: bool = False
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, float]]]:
        work_img = self._downscale_max(img_rgb)
        wh, ww = work_img.shape[:2]

        # For ID cards (CCCD), focus first on the left portrait corner where the
        # ID photo lives so landmark alignment is sharper and avoids background noise.
        if is_id_card and ww >= 120 and wh >= 80:
            px1, py1 = 0, int(wh * 0.12)
            px2, py2 = int(ww * 0.48), int(wh * 0.96)
            portrait_crop = work_img[py1:py2, px1:px2]
            if portrait_crop.size > 0:
                pts = self.landmarks5(portrait_crop)
                if pts is not None:
                    return (
                        self.embed(self.align_face(portrait_crop, pts)),
                        self._norm_box_from_landmarks(pts, px2 - px1, py2 - py1, px1, py1, ww, wh),
                    )
                for box in self.detect_face_boxes(portrait_crop):
                    emb = self._embed_from_box(portrait_crop, box)
                    if emb is not None:
                        return (
                            emb,
                            self._norm_box_from_rect(box, px2 - px1, py2 - py1, px1, py1, ww, wh),
                        )

        # 1) Try full image first: avoids tiling completely on selfies and clear IDs.
        pts = self.landmarks5(work_img)
        if pts is not None:
            return (
                self.embed(self.align_face(work_img, pts)),
                self._norm_box_from_landmarks(pts, ww, wh),
            )

        # 2) Fast full-image detector pass (UltraFace 640x480) + landmark on tight crop.
        for box in self.detect_face_boxes(work_img):
            emb = self._embed_from_box(work_img, box)
            if emb is not None:
                return emb, self._norm_box_from_rect(box, ww, wh)

        # 3) Tiled fallback only for high-res images where the printed portrait is too small.
        tiles = self._tile_images(work_img)
        if len(tiles) == 1 and tiles[0] is work_img:
            return None, None
        for cand in tiles:
            ch, cw = cand.shape[:2]
            pts = self.landmarks5(cand)
            if pts is not None:
                return (
                    self.embed(self.align_face(cand, pts)),
                    self._norm_box_from_landmarks(pts, cw, ch),
                )
            for box in self.detect_face_boxes(cand):
                emb = self._embed_from_box(cand, box)
                if emb is not None:
                    return emb, self._norm_box_from_rect(box, cw, ch)
        return None, None

    def _aligned_embedding(self, img_rgb: np.ndarray) -> Optional[np.ndarray]:
        emb, _ = self._aligned_embedding_with_box(img_rgb, is_id_card=False)
        return emb

    # --------------------------------------------------- UltraFace helpers
    @staticmethod
    def _preprocess_ultraface(img: np.ndarray, size=(640, 480)) -> np.ndarray:
        """Resize to the model's fixed input and apply the reference scaling.

        The reference detector feeds BGR with ``(x - 127.5) / 127.5`` (i.e. roughly
        [-1, 1]); this must match or the network produces garbage detections.
        """
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32)
        x = (x - 127.5) / 127.5
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...])

    @staticmethod
    def _iou(a, b) -> float:
        ax, ay, aw, ah = a[0], a[1], a[2], a[3]
        bx, by, bw, bh = b[0], b[1], b[2], b[3]
        ax2, ay2 = ax + aw, ay + ah
        bx2, by2 = bx + bw, by + bh
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    @classmethod
    def _nms(cls, dets: list, iou_thres: float = 0.4) -> list:
        """Greedy non-maximum suppression on (x, y, w, h, score) tuples."""
        dets = sorted(dets, key=lambda d: d[4], reverse=True)
        keep = []
        while dets:
            best = dets.pop(0)
            keep.append(best)
            dets = [d for d in dets if cls._iou(best, d) < iou_thres]
        return keep

    @classmethod
    def _postprocess_ultraface(cls, outputs: dict, img_wh, conf_thres: float = 0.6,
                               iou_thres: float = 0.4) -> list:
        """Decode UltraFace output into (x, y, w, h) boxes in original pixels.

        ``version-RFB-640`` emits normalised (x1, y1, x2, y2) boxes and per-anchor
        scores, so we rescale by the source size and dedupe with NMS.
        """
        scores = outputs.get("scores")
        boxes = outputs.get("boxes")
        if scores is None or boxes is None or boxes.size == 0 or scores.size == 0:
            return []
        sc = np.squeeze(scores)
        if sc.ndim == 2 and sc.shape[1] >= 2:
            sc = sc[:, 1]
        else:
            sc = sc.reshape(-1)
        scores = sc
        boxes = np.squeeze(boxes).reshape(-1, 4)
        mask = scores >= conf_thres
        if not np.any(mask):
            return []
        sel_scores = scores[mask]
        sel_boxes = boxes[mask]
        w, h = img_wh
        dets = []
        for i in range(sel_boxes.shape[0]):
            s = float(sel_scores[i])
            x1, y1, x2, y2 = (float(v) for v in sel_boxes[i])
            x1 *= w; x2 *= w; y1 *= h; y2 *= h
            x1i = int(max(0, x1)); y1i = int(max(0, y1))
            x2i = int(min(w, x2)); y2i = int(min(h, y2))
            wd, ht = x2i - x1i, y2i - y1i
            if wd < 24 or ht < 24:
                continue
            dets.append((x1i, y1i, wd, ht, s))
        return [(d[0], d[1], d[2], d[3]) for d in cls._nms(dets, iou_thres)]

    def detect_face_boxes(self, img_rgb: np.ndarray) -> List[Tuple[int, int, int, int]]:
        try:
            self._init_detector()
            inp = self._preprocess_ultraface(img_rgb, self._det_size)
            raw = self._det_session.run(self._det_output_names, {self._det_input_name: inp})
            outputs = {name: val for name, val in zip(self._det_output_names, raw)}
            boxes = self._postprocess_ultraface(outputs, (img_rgb.shape[1], img_rgb.shape[0]))
        except Exception:
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            boxes = [(x, y, w, h) for (x, y, w, h) in faces]
        return [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in boxes]

    def detect_faces(self, img_rgb: np.ndarray) -> Tuple[np.ndarray, ...]:
        crops = []
        h, w, _ = img_rgb.shape
        for (x, y, wd, ht) in self.detect_face_boxes(img_rgb):
            x2 = min(w, x + wd)
            y2 = min(h, y + ht)
            x0 = max(0, x)
            y0 = max(0, y)
            if x2 <= x0 or y2 <= y0:
                continue
            crops.append(img_rgb[y0:y2, x0:x2])
        return tuple(crops)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        if a is None or b is None or a.size == 0 or b.size == 0:
            return 0.0
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
        return float(np.dot(a, b) / denom)

    # ------------------------------------------------------------ matching
    def face_match(self, selfie_b: Optional[bytes], id_b: Optional[bytes]) -> Dict[str, Any]:
        if not selfie_b or not id_b:
            return {"match_score": 0.0, "status": "MISSING", "face_count_selfie": 0, "face_count_id": 0}
        selfie = self.load_image(selfie_b)
        id_img = self.load_image(id_b)

        selfie_emb, selfie_box = self._aligned_embedding_with_box(selfie, is_id_card=False)
        id_emb, id_box = self._aligned_embedding_with_box(id_img, is_id_card=True)

        if selfie_emb is None or id_emb is None:
            return {
                "match_score": 0.0,
                "status": "NO_FACE",
                "face_count_selfie": 0 if selfie_emb is None else 1,
                "face_count_id": 0 if id_emb is None else 1,
                "id_face_box": id_box,
                "selfie_face_box": selfie_box,
            }

        score = self.cosine_similarity(selfie_emb, id_emb)
        if score >= MATCH_THRESHOLD:
            status = "MATCH"
        elif score >= PARTIAL_THRESHOLD:
            status = "PARTIAL"
        else:
            status = "NO_MATCH"
        return {
            "match_score": round(score, 4),
            "status": status,
            "face_count_selfie": 1,
            "face_count_id": 1,
            "id_face_box": id_box,
            "selfie_face_box": selfie_box,
        }

    def check_liveness_consistency(
        self,
        selfie_b: Optional[bytes],
        liveness_frames: Optional[List[bytes]],
    ) -> Dict[str, Any]:
        """Verify that every liveness frame belongs to the same person as the frontal selfie."""
        if not selfie_b or not liveness_frames:
            return {"checked": False, "consistent": True, "min_score": None, "scores": []}

        selfie_emb = self._aligned_embedding(self.load_image(selfie_b))
        if selfie_emb is None:
            return {"checked": False, "consistent": True, "min_score": None, "scores": []}

        scores: List[float] = []
        for frame_b in liveness_frames:
            if not frame_b:
                continue
            try:
                emb = self._aligned_embedding(self.load_image(frame_b))
            except Exception:
                emb = None
            if emb is not None:
                scores.append(round(self.cosine_similarity(selfie_emb, emb), 4))

        if not scores:
            return {"checked": False, "consistent": True, "min_score": None, "scores": []}

        min_score = min(scores)
        return {
            "checked": True,
            "consistent": min_score >= LIVENESS_CONSISTENCY_THRESHOLD,
            "min_score": min_score,
            "threshold": LIVENESS_CONSISTENCY_THRESHOLD,
            "scores": scores,
        }
