import cv2
from pathlib import Path

# =========================
# 配置
# =========================
CLASSES = ["A", "B", "C", "D"]
ROOT_DIR = Path(".")
RAW_VIDEO_DIR = ROOT_DIR / "raw_videos"
DATASET_IMG_DIR = ROOT_DIR / "dataset" / "images"
VIDEO_SUFFIXES = [".mp4", ".avi", ".mov", ".mkv"]
JPG_QUALITY = 95
DEFAULT_STEP = 3  # 默认每次前进3帧

def ensure_dirs():
    RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_IMG_DIR.mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        (RAW_VIDEO_DIR / c).mkdir(parents=True, exist_ok=True)
        (DATASET_IMG_DIR / c).mkdir(parents=True, exist_ok=True)

def choose_class():
    print("\n请选择类别：")
    for i, c in enumerate(CLASSES):
        print(f"{i+1}. {c}")
    while True:
        s = input("输入编号（或 q 退出）：").strip().lower()
        if s == 'q':
            return None
        if s.isdigit():
            idx = int(s) - 1
            if 0 <= idx < len(CLASSES):
                return CLASSES[idx]
        print("输入无效，请重新输入。")

def list_videos(class_name):
    class_dir = RAW_VIDEO_DIR / class_name
    videos = []
    for suf in VIDEO_SUFFIXES:
        videos.extend(class_dir.glob(f"*{suf}"))
    return sorted(videos)

def choose_video(class_name):
    videos = list_videos(class_name)
    if not videos:
        print(f"\n类别 {class_name} 下没有视频，请把视频放到：{RAW_VIDEO_DIR / class_name}")
        return None

    print(f"\n类别 {class_name} 下可选视频：")
    for i, v in enumerate(videos):
        print(f"{i+1}. {v.name}")

    while True:
        s = input("输入视频编号（或 q 返回）：").strip().lower()
        if s == 'q':
            return None
        if s.isdigit():
            idx = int(s) - 1
            if 0 <= idx < len(videos):
                return videos[idx]
        print("输入无效，请重新输入。")

def main():
    ensure_dirs()

    print("========== 视频选帧保存工具 ==========")
    print(f"原始视频目录：{RAW_VIDEO_DIR.resolve()}")
    print(f"数据集保存目录：{DATASET_IMG_DIR.resolve()}")

    class_name = choose_class()
    if class_name is None:
        return

    video_path = choose_video(class_name)
    if video_path is None:
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("无法打开视频：", video_path)
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"\n已打开视频：{video_path}")
    print(f"总帧数：{total_frames}")
    print(f"FPS：{fps:.2f}")
    print("\n操作说明：")
    print("  d : 保存当前帧")
    print("  k / 空格 : 跳过当前帧")
    print("  a : 后退1帧")
    print("  j : 前进10帧")
    print("  h : 后退10帧")
    print("  q : 退出")
    print(f"默认每次前进步长：{DEFAULT_STEP} 帧")

    dataset_dir = DATASET_IMG_DIR / class_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    current_idx = 0
    saved_count = 0

    def read_frame_at(frame_idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        return ret, frame

    while True:
        if current_idx < 0:
            current_idx = 0
        if current_idx >= total_frames:
            print("已到视频末尾。")
            break

        ret, frame = read_frame_at(current_idx)
        if not ret:
            print("读取帧失败。")
            break

        show = frame.copy()
        text1 = f"[{current_idx+1}/{total_frames}] {video_path.name}"
        text2 = f"class={class_name} | saved={saved_count}"
        text3 = "d:save  k/space:skip  a:-1  j:+10  h:-10  q:quit"

        cv2.putText(show, text1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(show, text2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2)
        cv2.putText(show, text3, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

        cv2.imshow("Frame Selector", show)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('d'):
            save_name = f"{video_path.stem}_f{current_idx:06d}.jpg"
            save_path = dataset_dir / save_name
            cv2.imwrite(str(save_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPG_QUALITY])
            saved_count += 1
            print(f"已保存：{save_path}")
            current_idx += DEFAULT_STEP

        elif key == ord('k') or key == 32:  # 空格
            current_idx += DEFAULT_STEP

        elif key == ord('a'):
            current_idx -= 1

        elif key == ord('j'):
            current_idx += 10

        elif key == ord('h'):
            current_idx -= 10

        elif key == ord('q'):
            break

        else:
            current_idx += DEFAULT_STEP

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n完成，共保存 {saved_count} 张图像到：{dataset_dir.resolve()}")

if __name__ == "__main__":
    main()
