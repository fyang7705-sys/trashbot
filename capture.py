import av
import cv2
import time
import threading
import numpy as np
from ultralytics import YOLO

# =========================
# 配置
# =========================
DEVICE = r"video=USB2.0 Camera RGB"
W, H, FPS = 1280, 480, 60
MODEL_PATH = r"runs/detect/stage13/weights/best.pt"

CONF_THRES = 0.25

# =========================
# 加载标定参数
# =========================
data = np.load("stereo_calibration.npz")

mtx_l = data["mtx_l"]
dist_l = data["dist_l"]
mtx_r = data["mtx_r"]
dist_r = data["dist_r"]
R = data["R"]
T = data["T"]

image_size = (640, 480)

# 立体校正
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    mtx_l, dist_l, mtx_r, dist_r,
    image_size, R, T,
    flags=cv2.CALIB_ZERO_DISPARITY
)

map1x, map1y = cv2.initUndistortRectifyMap(
    mtx_l, dist_l, R1, P1, image_size, cv2.CV_32FC1
)
map2x, map2y = cv2.initUndistortRectifyMap(
    mtx_r, dist_r, R2, P2, image_size, cv2.CV_32FC1
)

# =========================
# Stereo matcher
# =========================
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=64,
    blockSize=5,
    P1=8 * 3 * 5**2,
    P2=32 * 3 * 5**2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

latest_frame = None
lock = threading.Lock()

def capture_thread():
    global latest_frame

    options = {
        "video_size": f"{W}x{H}",
        "framerate": str(FPS),
        "vcodec": "mjpeg",
        "rtbufsize": "64M",
    }

    container = av.open(DEVICE, format="dshow", options=options)
    stream = next(s for s in container.streams if s.type == "video")

    for packet in container.demux(stream):
        for frame in packet.decode():
            img = frame.to_ndarray(format="bgr24")
            with lock:
                latest_frame = img


def compute_depth_roi(left, right, box):
    x1, y1, x2, y2 = map(int, box)

    h, w = left.shape[:2]

    # =========================
    # 1. 边界保护（必须）
    # =========================
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w - 1, x2)
    y2 = min(h - 1, y2)

    if x2 <= x1 or y2 <= y1:
        return None

    # =========================
    # 2. 只裁 y，不裁 x（关键！！！）
    # =========================
    roi_l = left[y1:y2, :]
    roi_r = right[y1:y2, :]

    # 太小直接跳过
    if roi_l.shape[0] < 10:
        return None

    # =========================
    # 3. 灰度
    # =========================
    gray_l = cv2.cvtColor(roi_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(roi_r, cv2.COLOR_BGR2GRAY)

    # =========================
    # 4. 计算视差
    # =========================
    disp = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0

    disp[disp <= 0] = np.nan

    # =========================
    # 5. 只取 bbox 内区域
    # =========================
    disp_roi = disp[:, x1:x2]

    if disp_roi.size == 0:
        return None

    # =========================
    # 6. 用中值抗噪
    # =========================
    d = np.nanmedian(disp_roi)

    if np.isnan(d) or d <= 0:
        return None

    # =========================
    # 7. 三维坐标计算 (利用Q矩阵)
    # =========================
    # 这里我们计算包围框中心的三维坐标
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    
    vec = np.array([[cx], [cy], [d], [1.0]])
    vec3d = Q @ vec
    vec3d /= vec3d[3]
    
    X, Y, Z = vec3d[:3].flatten()

    return float(X), float(Y), float(Z)


def main():
    global latest_frame

    model = YOLO(MODEL_PATH)

    threading.Thread(target=capture_thread, daemon=True).start()

    prev_time = time.time()

    while True:
        with lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()

        # =========================
        # 分割左右图 + 校正
        # =========================
        left = frame[:, :640]
        right = frame[:, 640:]

        left = cv2.remap(left, map1x, map1y, cv2.INTER_LINEAR)
        right = cv2.remap(right, map2x, map2y, cv2.INTER_LINEAR)

        # =========================
        # YOLO
        # =========================
        results = model.predict(
            [left, right],
            imgsz=416,
            conf=CONF_THRES,
            device=0,
            verbose=False
        )

        left_annotated = results[0].plot()

        # =========================
        # ROI深度计算
        # =========================
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            coords = compute_depth_roi(left, right, (x1, y1, x2, y2))

            if coords is not None:
                X, Y, Z = coords
                # Z其实就对应真实世界的深度（距离），X左右，Y上下
                text = f"X:{X:.2f} Y:{Y:.2f} Z:{Z:.2f}m"
                cv2.putText(left_annotated,
                            text,
                            (x1, y1 - 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 0), 2)

        combined = np.hstack((left_annotated, right))

        # FPS
        now = time.time()
        fps = 1 / (now - prev_time)
        prev_time = now

        cv2.putText(combined, f"FPS: {fps:.1f}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

        cv2.imshow("Stereo ROI Depth", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()