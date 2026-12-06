from typing import Any, Dict, List, Optional, Sequence
import io
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

# Head-pose thresholds (degrees).
STRAIGHT_MAX = 12.0  # |yaw| <= this => looking straight
TURN_MIN = 18.0      # |yaw| >= this => turned to one side
MIN_FACE_RATIO = 0.8


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("false", "0", "no", "off")


class ActiveLivenessService:
    """Active (challenge-response) liveness using head pose.

    The user is asked to look straight, then turn the head to one side and the
    other. We estimate the yaw angle for every captured frame and verify that
    the required poses actually happened (a static photo / replayed image cannot
    produce two opposite head rotations).
    """

    def __init__(self):
        self._landmarker = None
        self._mp = None
        self.static_check = _env_flag("AI_ACTIVE_STATIC_CHECK", True)
        self.require_blink = _env_flag("AI_ACTIVE_REQUIRE_BLINK", False)
        self.static_diff = float(os.environ.get("AI_ACTIVE_STATIC_DIFF", "1.5"))

    # ------------------------------------------------------------------ setup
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
            num_faces=2,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.65,
            min_face_presence_confidence=0.65,
            min_tracking_confidence=0.65,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._mp = mp
        return self._landmarker

    @staticmethod
    def _to_rgb(image) -> np.ndarray:
        if isinstance(image, (bytes, bytearray, memoryview)):
            img = Image.open(io.BytesIO(bytes(image)))
            img = ImageOps.exif_transpose(img).convert("RGB")
            return np.array(img)
        return np.ascontiguousarray(image)

    @staticmethod
    def _skin_mask(rgb: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        y_ch, cr_ch, cb_ch = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        s_ch = hsv[:, :, 1]
        # Exclude neutral white/gray/black (Cr=128, Cb=128, low S) and blue/green masks.
        return (
            (cr_ch >= 133)
            & (cr_ch <= 175)
            & (cb_ch >= 77)
            & (cb_ch <= 127)
            & (y_ch >= 45)
            & (s_ch >= 22)
        )

    @staticmethod
    def _crop_box(arr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        h, w = arr.shape[:2]
        ix1, ix2 = max(0, int(x1)), min(w, int(x2))
        iy1, iy2 = max(0, int(y1)), min(h, int(y2))
        if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
            return np.empty((0, 0, 3), dtype=arr.dtype)
        return arr[iy1:iy2, ix1:ix2]

    def _check_occlusion(
        self, arr: np.ndarray, lms: Any, yaw: Optional[float]
    ) -> Optional[str]:
        """Return an occlusion reason code if glasses, mask, hair, or covered ears are detected."""
        h, w = arr.shape[:2]

        def pt(idx: int):
            return float(lms[idx].x * w), float(lms[idx].y * h)

        xs = [float(lm.x * w) for lm in lms]
        ys = [float(lm.y * h) for lm in lms]
        fx1, fx2, fy1, fy2 = min(xs), max(xs), min(ys), max(ys)
        fw, fh = max(fx2 - fx1, 1.0), max(fy2 - fy1, 1.0)

        face_crop = self._crop_box(arr, fx1, fy1, fx2, fy2)
        if face_crop.size == 0:
            return "blurry"

        # 1. Lighting & sharpness checks (before skin-ratio checks to avoid lighting false positives)
        gray_face = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
        mean_luma = float(np.mean(gray_face))
        if mean_luma < 45.0:
            return "too_dark"
        if mean_luma > 235.0:
            return "overexposed"
        if float(cv2.Laplacian(gray_face, cv2.CV_64F).var()) < 28.0:
            return "blurry"

        # 2. Mask / lower-face check (nose -> mouth -> chin)
        lower_crop = self._crop_box(arr, fx1 + fw * 0.20, fy1 + fh * 0.54, fx1 + fw * 0.80, fy1 + fh * 0.90)
        mouth_l, mouth_r = pt(61), pt(291)
        nose_mid, chin_pt = pt(6), pt(152)
        mouth_nose_crop = self._crop_box(
            arr,
            min(mouth_l[0], mouth_r[0]) - fw * 0.08,
            nose_mid[1],
            max(mouth_l[0], mouth_r[0]) + fw * 0.08,
            chin_pt[1],
        )
        if lower_crop.size > 0 and float(np.mean(self._skin_mask(lower_crop))) < 0.45:
            return "mask_or_lower_face"
        if mouth_nose_crop.size > 0 and float(np.mean(self._skin_mask(mouth_nose_crop))) < 0.45:
            return "mask_or_lower_face"

        # Compare forehead/upper-cheek skin color vs lower-face color in CIELAB
        # to catch even warm-tinted white, beige, or patterned masks.
        forehead_crop = self._crop_box(arr, fx1 + fw * 0.25, fy1 + fh * 0.08, fx1 + fw * 0.75, fy1 + fh * 0.26)
        if forehead_crop.size > 0 and lower_crop.size > 0:
            fh_skin_mask = self._skin_mask(forehead_crop)
            fh_lab = cv2.cvtColor(forehead_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
            lo_lab = cv2.cvtColor(lower_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
            fh_pixels = fh_lab[fh_skin_mask] if int(np.sum(fh_skin_mask)) >= 20 else fh_lab.reshape(-1, 3)
            lo_pixels = lo_lab.reshape(-1, 3)
            up_med = np.median(fh_pixels, axis=0)
            lo_med = np.median(lo_pixels, axis=0)
            delta_chroma = math.hypot(float(lo_med[1] - up_med[1]), float(lo_med[2] - up_med[2]))
            delta_luma = abs(float(lo_med[0] - up_med[0])) / 2.55
            if delta_chroma >= 14.0 or delta_luma >= 26.0:
                return "mask_or_lower_face"

        # 3. Sunglasses & prescription eyeglasses check (eyes + nose bridge + under-eye rim)
        le_out, le_in = pt(33), pt(133)
        le_top, le_bot = pt(159), pt(145)
        re_in, re_out = pt(362), pt(263)
        re_top, re_bot = pt(386), pt(374)
        bridge = pt(168)
        eye_w = max(abs(le_in[0] - le_out[0]), abs(re_out[0] - re_in[0]), fw * 0.14)
        le_cy = (le_top[1] + le_bot[1]) / 2.0
        re_cy = (re_top[1] + re_bot[1]) / 2.0

        forehead_v = 140.0
        if forehead_crop.size > 0:
            forehead_v = float(np.mean(cv2.cvtColor(forehead_crop, cv2.COLOR_RGB2HSV)[:, :, 2]))

        left_eye_crop = self._crop_box(arr, le_out[0] - eye_w * 0.15, le_cy - eye_w * 0.45, le_in[0] + eye_w * 0.15, le_cy + eye_w * 0.45)
        right_eye_crop = self._crop_box(arr, re_in[0] - eye_w * 0.15, re_cy - eye_w * 0.45, re_out[0] + eye_w * 0.15, re_cy + eye_w * 0.45)
        eye_skin_ratios: List[float] = []
        for eye_c in (left_eye_crop, right_eye_crop):
            if eye_c.size > 0:
                hsv = cv2.cvtColor(eye_c, cv2.COLOR_RGB2HSV)
                eye_v = float(np.mean(hsv[:, :, 2]))
                # Dark or tinted sunglasses lenses (absolute or relative to forehead)
                if eye_v < 75.0 or (forehead_v >= 95.0 and eye_v < forehead_v * 0.56):
                    return "glasses"
                eye_skin_ratios.append(float(np.mean(self._skin_mask(eye_c))))
        # Mirrored / reflective / colored sunglasses leave almost no skin around both eyes
        if len(eye_skin_ratios) == 2 and max(eye_skin_ratios) < 0.12:
            return "glasses"

        # Prescription glasses: strong horizontal edges across nose bridge or under both eyes
        bridge_crop = self._crop_box(
            arr,
            min(le_in[0], re_in[0]) + eye_w * 0.05,
            bridge[1] - eye_w * 0.28,
            max(le_in[0], re_in[0]) - eye_w * 0.05,
            bridge[1] + eye_w * 0.28,
        )
        bridge_edge = 0.0
        bridge_skin = 1.0
        if bridge_crop.size > 0:
            bg = cv2.cvtColor(bridge_crop, cv2.COLOR_RGB2GRAY)
            bridge_edge = float(np.mean(cv2.Canny(bg, 45, 120) > 0))
            bridge_skin = float(np.mean(self._skin_mask(bridge_crop)))

        under_edges: List[float] = []
        for ex1, ex2, ey in ((le_out[0], le_in[0], le_out[1]), (re_in[0], re_out[0], re_out[1])):
            uc = self._crop_box(arr, ex1, ey + eye_w * 0.28, ex2, ey + eye_w * 0.85)
            if uc.size > 0:
                ug = cv2.cvtColor(uc, cv2.COLOR_RGB2GRAY)
                under_edges.append(float(np.mean(cv2.Canny(ug, 45, 120) > 0)))

        if (bridge_edge > 0.16 and bridge_skin < 0.72) or (
            len(under_edges) == 2 and min(under_edges) > 0.13 and bridge_edge > 0.10
        ):
            return "glasses"

        # 4. Eyebrows / hair covering eyes or forehead
        brow_crop = self._crop_box(arr, fx1 + fw * 0.15, fy1 + fh * 0.12, fx1 + fw * 0.85, fy1 + fh * 0.42)
        if brow_crop.size > 0 and float(np.mean(self._skin_mask(brow_crop))) < 0.24:
            return "hair_or_eyebrows"

        # 5. Half-face / left-right cheek visibility check (catches hand/hair/object covering half of face)
        left_cheek = self._crop_box(arr, fx1 + fw * 0.10, fy1 + fh * 0.44, fx1 + fw * 0.46, fy1 + fh * 0.78)
        right_cheek = self._crop_box(arr, fx1 + fw * 0.54, fy1 + fh * 0.44, fx1 + fw * 0.90, fy1 + fh * 0.78)
        lc_skin = float(np.mean(self._skin_mask(left_cheek))) if left_cheek.size > 0 else 0.0
        rc_skin = float(np.mean(self._skin_mask(right_cheek))) if right_cheek.size > 0 else 0.0
        if yaw is not None and abs(yaw) <= 14.0:
            if lc_skin < 0.30 or rc_skin < 0.30:
                return "partial_face"
        else:
            if max(lc_skin, rc_skin) < 0.35:
                return "partial_face"

        # 6. Ears visibility on frontal pose (|yaw| <= 14 deg)
        if yaw is not None and abs(yaw) <= 14.0:
            ear_w = fw * 0.18
            ear_y1, ear_y2 = fy1 + fh * 0.30, fy1 + fh * 0.68
            left_ear = self._crop_box(arr, fx1 - ear_w, ear_y1, fx1 + fw * 0.04, ear_y2)
            right_ear = self._crop_box(arr, fx2 - fw * 0.04, ear_y1, fx2 + ear_w, ear_y2)
            l_skin = float(np.mean(self._skin_mask(left_ear))) if left_ear.size > 0 else 0.0
            r_skin = float(np.mean(self._skin_mask(right_ear))) if right_ear.size > 0 else 0.0
            if l_skin < 0.08 and r_skin < 0.08:
                return "ears_covered"

        return None

    # ------------------------------------------------------------------- pose
    def pose(self, image) -> Dict[str, Any]:
        """Return head pose for a single image."""
        arr = self._to_rgb(image)
        landmarker = self._get_landmarker()
        mp = self._mp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
        result = landmarker.detect(mp_image)

        if not result.face_landmarks:
            return {"face_found": False, "partial_face": False, "occluded": False, "occlusion_reason": None, "yaw": None, "pitch": None, "roll": None, "blink": None}

        if len(result.face_landmarks) > 1:
            return {"face_found": False, "partial_face": False, "occluded": True, "occlusion_reason": "multiple_faces", "yaw": None, "pitch": None, "roll": None, "blink": None}

        # Require the full face (forehead, chin, both cheeks, eyes, mouth) to be inside the frame.
        lms = result.face_landmarks[0]
        xs = [float(lm.x) for lm in lms]
        ys = [float(lm.y) for lm in lms]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        face_w = max_x - min_x
        face_h = max_y - min_y
        if min_x < 0.08 or max_x > 0.92 or min_y < 0.05 or max_y > 0.92:
            return {"face_found": False, "partial_face": True, "occluded": False, "occlusion_reason": None, "yaw": None, "pitch": None, "roll": None, "blink": None}
        if face_w < 0.16 or face_h < 0.20:
            return {"face_found": False, "partial_face": False, "occluded": True, "occlusion_reason": "too_far", "yaw": None, "pitch": None, "roll": None, "blink": None}
        if face_w > 0.82 or face_h > 0.86:
            return {"face_found": False, "partial_face": False, "occluded": True, "occlusion_reason": "too_close", "yaw": None, "pitch": None, "roll": None, "blink": None}

        blink = None
        is_smiling = False
        if result.face_blendshapes:
            bs = {c.category_name: c.score for c in result.face_blendshapes[0]}
            left, right = bs.get("eyeBlinkLeft"), bs.get("eyeBlinkRight")
            if left is not None and right is not None:
                blink = round(float(min(left, right)), 3)
            smile_l = float(bs.get("mouthSmileLeft") or 0.0)
            smile_r = float(bs.get("mouthSmileRight") or 0.0)
            smile_avg = (smile_l + smile_r) / 2.0
            smile_max = max(smile_l, smile_r)
            jaw_open = float(bs.get("jawOpen") or 0.0)
            upper_lip = max(
                float(bs.get("mouthUpperUpLeft") or 0.0),
                float(bs.get("mouthUpperUpRight") or 0.0),
            )
            # Detect closed-mouth smile ("cười mỉm"), asymmetric smirk,
            # and toothy/open-mouth smile ("cười nhe răng").
            if (
                smile_avg >= 0.25
                or smile_max >= 0.38
                or jaw_open >= 0.22
                or (smile_avg >= 0.18 and upper_lip >= 0.25)
            ):
                is_smiling = True

        yaw = pitch = roll = None
        if result.facial_transformation_matrixes:
            matrix = np.array(result.facial_transformation_matrixes[0]).reshape(4, 4)
            r = matrix[:3, :3]
            sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
            # yaw = rotation about the vertical axis (turn left/right). This is
            # the signal the challenge relies on. pitch/roll are informational.
            yaw = math.degrees(math.atan2(-r[2, 0], sy))
            pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
            roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))

        if yaw is None:
            h, w = arr.shape[:2]

            def pt(i: int):
                return lms[i].x * w, lms[i].y * h

            nose = pt(1)
            left_eye = pt(33)
            right_eye = pt(263)
            eye_dist = max(abs(right_eye[0] - left_eye[0]), 1e-6)
            yaw = math.degrees(
                math.atan2(nose[0] - (left_eye[0] + right_eye[0]) / 2.0, eye_dist)
            )

        occlusion_reason = self._check_occlusion(arr, lms, yaw)
        if (
            occlusion_reason is None
            and yaw is not None
            and abs(yaw) <= STRAIGHT_MAX
            and blink is not None
            and blink >= 0.55
        ):
            occlusion_reason = "eyes_closed"
        if occlusion_reason is None and is_smiling:
            occlusion_reason = "smiling"
        if occlusion_reason == "partial_face":
            return {
                "face_found": False,
                "partial_face": True,
                "occluded": False,
                "occlusion_reason": None,
                "yaw": None,
                "pitch": None,
                "roll": None,
                "blink": None,
            }
        if occlusion_reason is not None:
            return {
                "face_found": False,
                "partial_face": False,
                "occluded": True,
                "occlusion_reason": occlusion_reason,
                "yaw": None,
                "pitch": None,
                "roll": None,
                "blink": None,
            }

        return {
            "face_found": True,
            "partial_face": False,
            "occluded": False,
            "occlusion_reason": None,
            "yaw": round(float(yaw), 2),
            "pitch": round(float(pitch), 2) if pitch is not None else None,
            "roll": round(float(roll), 2) if roll is not None else None,
            "blink": blink,
        }

    @staticmethod
    def _is_frozen(arrs: Sequence[np.ndarray], diff_thresh: float) -> bool:
        """Detect a photo/screen replay as a set of near-identical frames."""
        if len(arrs) < 2:
            return False
        thumbs = []
        for a in arrs:
            try:
                g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
                thumbs.append(cv2.resize(g, (64, 64)).astype(np.float32))
            except Exception:
                return False
        diffs = [float(np.mean(np.abs(thumbs[i] - thumbs[i - 1]))) for i in range(1, len(thumbs))]
        return max(diffs) < diff_thresh

    # ---------------------------------------------------------------- verdict
    def analyze(self, frames: Sequence[Any]) -> Dict[str, Any]:
        """Verify a challenge sequence made of look-straight / turn-left / turn-right."""
        total = len(frames)
        if total == 0:
            return {
                "status": "FAIL",
                "message": "No liveness frames provided",
                "face_ratio": 0.0,
                "frames": 0,
                "yaw_sequence": [],
            }

        arrs: List[Any] = []
        for frame in frames:
            try:
                arrs.append(self._to_rgb(frame))
            except Exception:
                arrs.append(None)

        yaws: List[float] = []
        blinks: List[float] = []
        faces = 0
        for arr in arrs:
            if arr is None:
                continue
            r = self.pose(arr)
            if r.get("face_found"):
                faces += 1
                yaws.append(float(r["yaw"]))
                if r.get("blink") is not None:
                    blinks.append(float(r["blink"]))

        ratio = faces / total
        straight_ok = any(abs(y) <= STRAIGHT_MAX for y in yaws)
        # Sign convention: yaw > 0  => user turned head to their own LEFT,
        # yaw < 0 => user turned head to their own RIGHT.
        left_ok = any(y >= TURN_MIN for y in yaws)
        right_ok = any(y <= -TURN_MIN for y in yaws)
        yaw_range = (max(yaws) - min(yaws)) if yaws else 0.0
        movement_ok = yaw_range >= TURN_MIN

        valid = [a for a in arrs if a is not None]
        frozen = self.static_check and self._is_frozen(valid, self.static_diff)
        blink_detected = any(b >= 0.5 for b in blinks)
        eyes_open_seen = any(b <= 0.2 for b in blinks)

        reasons: List[str] = []
        if ratio < MIN_FACE_RATIO:
            reasons.append("Face not detected in enough frames")
        if not straight_ok:
            reasons.append("No straight (frontal) pose detected")
        if not (left_ok and right_ok):
            reasons.append("Did not turn head to both sides")
        if not movement_ok:
            reasons.append("Insufficient head movement")
        if frozen:
            reasons.append("Frames appear static (possible photo/screen replay)")
        if self.require_blink and not blink_detected:
            reasons.append("No blink detected")

        passed = (
            ratio >= MIN_FACE_RATIO
            and straight_ok
            and left_ok
            and right_ok
            and movement_ok
            and not frozen
            and (blink_detected or not self.require_blink)
        )

        return {
            "status": "PASS" if passed else "FAIL",
            "face_ratio": round(ratio, 3),
            "frames": total,
            "faces_detected": faces,
            "straight_ok": straight_ok,
            "left_ok": left_ok,
            "right_ok": right_ok,
            "yaw_range": round(float(yaw_range), 2),
            "yaw_sequence": [round(y, 2) for y in yaws],
            "frozen": frozen,
            "blink_detected": blink_detected,
            "eyes_open_seen": eyes_open_seen,
            "thresholds": {"straight_max": STRAIGHT_MAX, "turn_min": TURN_MIN},
            "message": "OK" if passed else "; ".join(reasons),
        }
