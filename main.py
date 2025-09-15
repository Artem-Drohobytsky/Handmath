import time, math
from collections import deque, Counter
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

MODEL_PATH = "models/hand_landmarker.task"

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
] #manual hand connections

PIP = {8:6, 12:10, 16:14, 20:18}

def finger_states(landmarks, handed_label):
    s = {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False}


    for tip, name in [(8,"index"), (12,"middle"), (16,"ring"), (20,"pinky")]:
        pip = PIP[tip]
        if landmarks[tip].y < landmarks[pip].y:
            s[name] = True


    tip = landmarks[4]; ip = landmarks[3]
    if handed_label == "Right":
        s["thumb"] = tip.x > ip.x
    else:
        s["thumb"] = tip.x < ip.x

    return s

def count_up(s):
    return sum(1 for v in s.values() if v)

def index_angle_deg(landmarks):
    p = landmarks[6]; t = landmarks[8]
    dx = t.x - p.x
    dy = t.y - p.y
    return math.degrees(math.atan2(dy, dx))

def is_index_only(s):
    return s["index"] and not (s["middle"] or s["ring"] or s["pinky"] or s["thumb"])

def wrap180(a):
    a = ((a + 180) % 360) - 180
    return a

def is_horizontal(a, tol=25):
    a = wrap180(a)
    return min(abs(a - 0), abs(a - 180), abs(a + 180)) <= tol

def is_vertical(a, tol=25):
    a = wrap180(a)
    return abs(abs(a) - 90) <= tol

def is_slanted(a, lo=25, hi=65):
    a = abs(wrap180(a))
    return lo <= a <= hi

def detect_operator(result):
    if result is None or not result.hand_landmarks:
        return None

    H = []
    for i, lms in enumerate(result.hand_landmarks):
        label = result.handedness[i][0].category_name if (result.handedness and i < len(result.handedness)) else "Right"
        s = finger_states(lms, label)
        cnt = count_up(s)
        ang = index_angle_deg(lms) if s["index"] else None
        H.append({"label": label, "states": s, "count": cnt, "angle": ang})


    if any(h["count"] == 0 for h in H):
        return "*"


    idx_only = []
    for h in H:
        if h["angle"] is not None and is_index_only(h["states"]):
            idx_only.append(h)

    if len(idx_only) >= 2:
        v = []
        for h in idx_only:
            if is_vertical(h["angle"]):
                v.append(h)

        h_ = []
        for h in idx_only:
            if is_horizontal(h["angle"]):
                h_.append(h)

        if v and h_:
            return "+"

    if len(idx_only) >= 2:
        a0 = idx_only[0]["angle"]; a1 = idx_only[1]["angle"]
        if is_slanted(a0) and is_slanted(a1):

            if (abs(wrap180(a0 - a1)) <= 15) and (a0 * a1 > 0):
                return "/"


    if any(h["angle"] is not None and is_index_only(h["states"]) and is_horizontal(h["angle"]) for h in H):
        return "-"

    return None


class StableValue:
    def __init__(self, window=7, commit=5, none_label=None):
        self.buf = deque(maxlen=window)
        self.commit = commit
        self.none_label = none_label
        self.last_committed = None

    def update(self, val):
        self.buf.append(val)
        vals = []
        for v in self.buf:
            if v is not None and v != self.none_label:
                vals.append(v)

        if not vals:
            return None
        label, count = Counter(vals).most_common(1)[0]
        if count >= self.commit:
            self.last_committed = label
            return label
        return None


def draw_landmarks(frame_bgr, result):
    h, w = frame_bgr.shape[:2]
    if not result or not result.hand_landmarks:
        return
    for i, lms in enumerate(result.hand_landmarks):
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
        for a,b in HAND_CONNECTIONS:
            cv2.line(frame_bgr, pts[a], pts[b], (255,170,30), 2)
        for x,y in pts:
            cv2.circle(frame_bgr, (x,y), 3, (50,220,50), -1)
        if result.handedness and i < len(result.handedness):
            lab = result.handedness[i][0].category_name
            cv2.putText(frame_bgr, lab, (pts[0][0]+6, pts[0][1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20,200,255), 2, cv2.LINE_AA)


def max_fingers_up_this_frame(result):
    if not result or not result.hand_landmarks:
        return None
    mx = 0
    for i, lms in enumerate(result.hand_landmarks):
        label = result.handedness[i][0].category_name if (result.handedness and i < len(result.handedness)) else "Right"
        mx = max(mx, count_up(finger_states(lms, label)))
    return mx


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check permissions / camera index.")

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    num_stable = StableValue(window=7, commit=5, none_label=None)
    op_stable  = StableValue(window=7, commit=5, none_label=None)

    state = "WAIT_NUM1"
    n1 = None; op = None; n2 = None

    t0 = time.time()
    fps_hist = deque(maxlen=30)

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_bgr = cv2.flip(frame_bgr, 1)
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int((time.time() - t0) * 1000)

            result = landmarker.detect_for_video(mp_img, ts)

            draw_landmarks(frame_bgr, result)


            cur_num = max_fingers_up_this_frame(result)
            cur_op  = detect_operator(result)

            commit_num = num_stable.update(cur_num)
            commit_op  = op_stable.update(cur_op)

            # FSM
            if state == "WAIT_NUM1":
                if commit_num is not None:
                    n1 = commit_num
                    state = "WAIT_OP"

            elif state == "WAIT_OP":
                if commit_op is not None:
                    op = commit_op
                    state = "WAIT_NUM2"

            elif state == "WAIT_NUM2":
                if commit_num is not None:
                    n2 = commit_num
                    state = "SHOW_RESULT"

            elif state == "SHOW_RESULT":
                pass

            #UI stuff
            expr = ""
            if n1 is not None: expr += str(n1)
            if op  is not None: expr += f" {op} "
            if n2 is not None: expr += str(n2)

            if state == "SHOW_RESULT" and n1 is not None and op is not None and n2 is not None:
                try:
                    if op == '+': val = n1 + n2
                    elif op == '-': val = n1 - n2
                    elif op == '*': val = n1 * n2
                    elif op == '/': val = (n1 / n2) if n2 != 0 else float("inf")
                    else: val = None
                except Exception:
                    val = None
                if val is not None:
                    expr += f" = {val}"

            cv2.putText(frame_bgr, f"Expr: {expr or '—'}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)


            cv2.putText(frame_bgr, f"State: {state}   (press 'c' to clear)",
                        (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240,240,240), 2, cv2.LINE_AA)


            now = time.time(); fps_hist.append(now)
            fps = 0.0 if len(fps_hist) < 2 else (len(fps_hist)-1)/(fps_hist[-1]-fps_hist[0])
            cv2.putText(frame_bgr, f"FPS: {fps:5.1f}",
                        (10, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240,240,240), 2, cv2.LINE_AA)

            cv2.imshow("Gesture Calculator (q to quit, c to clear)", frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('c'):
                state, n1, op, n2 = "WAIT_NUM1", None, None, None

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
