# src/utils.py
# General utilities: image scaling, mask generation, contour extraction, metric computation, drawing, etc.

import cv2
import numpy as np
import os
from PIL import Image
import tkinter as tk
from src.config import config

# ---------- screen size ----------
def get_screen_max_size():
    root = tk.Tk()
    w = root.winfo_screenwidth()
    h = root.winfo_screenheight()
    root.destroy()
    return w - 50, h - 100

# ---------- image scaling ----------
def resize_for_display(img, max_w, max_h):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale
    return img.copy(), 1.0

def pil_image_from_cv(cv_img):
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))

# ---------- HSV mask ----------
def compute_mask_from_hsv():
    if config.img_original is None:
        return None
    hsv = cv2.cvtColor(config.img_original, cv2.COLOR_BGR2HSV)
    lower1 = np.array([config.h_low1, config.s_low1, config.v_low1])
    upper1 = np.array([config.h_high1, config.s_high1, config.v_high1])
    mask1 = cv2.inRange(hsv, lower1, upper1)
    if config.use_second:
        lower2 = np.array([config.h_low2, config.s_low2, config.v_low2])
        upper2 = np.array([config.h_high2, config.s_high2, config.v_high2])
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)
    else:
        mask = mask1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    config.mask = mask
    return mask

# ---------- contour extraction ----------
def extract_flame_contour():
    if config.mask is None:
        return None
    contours, _ = cv2.findContours(config.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    config.contour = max(contours, key=cv2.contourArea)
    return config.contour

# ---------- metric computation ----------
def compute_metrics():
    if config.contour is None or config.pixels_per_mm is None or config.root_y_original is None:
        return
    area_px = cv2.contourArea(config.contour)
    config.area_mm2 = area_px / (config.pixels_per_mm ** 2)
    if config.top_point_original is not None:
        height_px = config.root_y_original - config.top_point_original[1]
        config.height_mm = max(height_px, 0) / config.pixels_per_mm

# ---------- auto-detect top point ----------
def auto_detect_top_point():
    if config.contour is None:
        return None
    top = tuple(config.contour[config.contour[:, 0, 1].argmin()][0])
    config.top_point_original = top
    return top

# ---------- dashed contour drawing ----------
def draw_dashed_contour(img, contour, color=(255,255,255), thickness=2, dash_length=15):
    if contour is None or len(contour) < 2:
        return
    epsilon = 2.0
    approx = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) < 2:
        cv2.drawContours(img, [contour], -1, color, thickness)
        return
    points = approx.squeeze().astype(np.float32)
    if len(points) < 2:
        cv2.drawContours(img, [contour], -1, color, thickness)
        return
    num_points = len(points)
    for i in range(num_points):
        p1 = points[i]
        p2 = points[(i+1) % num_points]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = np.hypot(dx, dy)
        if length < 1e-6:
            continue
        solid_len = dash_length
        gap_len = dash_length * 0.6
        step = solid_len + gap_len
        t = 0.0
        while t < length:
            t_start = t
            t_end = min(t + solid_len, length)
            if t_end > t_start:
                x1 = p1[0] + dx * (t_start / length)
                y1 = p1[1] + dy * (t_start / length)
                x2 = p1[0] + dx * (t_end / length)
                y2 = p1[1] + dy * (t_end / length)
                cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
            t += step

# ---------- recursively find image files ----------
def get_all_image_files(root_dir='.'):
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.JPEG', '.PNG', '.BMP', '.TIFF')
    image_files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for f in filenames:
            if f.lower().endswith(exts):
                rel_path = os.path.relpath(os.path.join(dirpath, f), root_dir)
                image_files.append(rel_path)
    return sorted(image_files)