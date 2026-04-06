import av
import cv2
import time
import threading
import numpy as np
import os

# =========================
# 配置
# =========================
DEVICE = r"video=USB2.0 Camera RGB"
W, H, FPS = 1280, 480, 60

SAVE_DIR_L = "left"
SAVE_DIR_R = "right"

os.makedirs(SAVE_DIR_L, exist_ok=True)
os.makedirs(SAVE_DIR_R, exist_ok=True)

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


def main():
    global latest_frame

    # 启动采集线程
    threading.Thread(target=capture_thread, daemon=True).start()

    print("按 空格 保存标定图像，按 q 退出")

    count = 0

    while True:
        with lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()

        # =========================
        # 分割左右图
        # =========================
        left = frame[:, :640]
        right = frame[:, 640:]

        # 显示
        combined = np.hstack((left, right))
        cv2.imshow("Stereo Capture (Calibration)", combined)

        key = cv2.waitKey(1) & 0xFF

        # =========================
        # 保存图像（关键）
        # =========================
        if key == ord(' '):
            cv2.imwrite(f"{SAVE_DIR_L}/left_{count}.jpg", left)
            cv2.imwrite(f"{SAVE_DIR_R}/right_{count}.jpg", right)

            print(f"已保存第 {count} 组")
            count += 1

        elif key == ord('q'):
            break

    cv2.destroyAllWindows()
    print(f"采集完成，共保存 {count} 组图像")


if __name__ == "__main__":
    main()