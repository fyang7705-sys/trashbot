import cv2
import numpy as np
import glob

# 棋盘格参数
CHECKERBOARD = (13, 11)

# 世界坐标
objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp[:, :2] *= 0.018 
objpoints = []
imgpoints_l = []
imgpoints_r = []

# 读取图片
left_images = sorted(glob.glob('left/*.jpg'))
right_images = sorted(glob.glob('right/*.jpg'))

for img_l_path, img_r_path in zip(left_images, right_images):
    img_l = cv2.imread(img_l_path)
    img_r = cv2.imread(img_r_path)

    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    ret_l, corners_l = cv2.findChessboardCorners(gray_l, CHECKERBOARD)
    ret_r, corners_r = cv2.findChessboardCorners(gray_r, CHECKERBOARD)

    if ret_l and ret_r:
        objpoints.append(objp)
        imgpoints_l.append(corners_l)
        imgpoints_r.append(corners_r)

# 单目标定
ret_l, mtx_l, dist_l, _, _ = cv2.calibrateCamera(objpoints, imgpoints_l, gray_l.shape[::-1], None, None)
ret_r, mtx_r, dist_r, _, _ = cv2.calibrateCamera(objpoints, imgpoints_r, gray_r.shape[::-1], None, None)

# 双目标定
flags = cv2.CALIB_FIX_INTRINSIC

ret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
    objpoints,
    imgpoints_l,
    imgpoints_r,
    mtx_l,
    dist_l,
    mtx_r,
    dist_r,
    gray_l.shape[::-1],
    criteria=(cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 100, 1e-5),
    flags=flags
)

print("R:", R)
print("T:", T)
np.savez("stereo_calibration.npz", mtx_l=mtx_l, mtx_r=mtx_r, dist_l=dist_l, dist_r=dist_r, R=R, T=T)