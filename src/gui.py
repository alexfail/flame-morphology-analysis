# src/gui.py
# Main interface class

import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import ImageTk

from src.config import config
from src.utils import (
    get_screen_max_size, resize_for_display, pil_image_from_cv,
    compute_mask_from_hsv, extract_flame_contour, auto_detect_top_point,
    compute_metrics, draw_dashed_contour, get_all_image_files
)
from src.mask_correction import MaskCorrectionWindow

class FlameAnalysisGUI:
    def __init__(self, root):
        self.root = root
        root.title("Flame Height and Area Analysis System - subfolder support & enhanced manual correction")
        root.geometry("1200x800")
        self.canvas_image_id = None
        self.current_display_img = None
        self.click_mode = None
        self.temp_points_display = []
        self.temp_points_original = []
        
        # Display setting defaults
        self.contour_thickness = 2
        self.dash_length = 15
        self.font_scale = 0.8
        
        self.create_widgets()
        self.load_image_list()
    
    def create_widgets(self):
        left_frame = ttk.Frame(self.root, width=300, relief=tk.RAISED)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        right_frame = ttk.Frame(self.root)
        right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=5, pady=5)
        
        canvas_frame = ttk.Frame(right_frame)
        canvas_frame.pack(expand=True, fill=tk.BOTH)
        self.canvas = tk.Canvas(canvas_frame, bg='gray')
        self.canvas.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        scroll_v = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        scroll_h = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=scroll_v.set, xscrollcommand=scroll_h.set)
        scroll_v.pack(side=tk.RIGHT, fill=tk.Y)
        scroll_h.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        
        # Left control panel
        ttk.Label(left_frame, text="Image selection", font=('Arial',12,'bold')).pack(anchor=tk.W, pady=(10,5))
        self.image_combo = ttk.Combobox(left_frame, state="readonly", width=30)
        self.image_combo.pack(fill=tk.X, pady=5)
        self.image_combo.bind("<<ComboboxSelected>>", self.on_image_selected)
        ttk.Button(left_frame, text="Refresh list", command=self.load_image_list).pack(fill=tk.X, pady=2)
        
        ttk.Label(left_frame, text="Calibration", font=('Arial',12,'bold')).pack(anchor=tk.W, pady=(15,5))

        # Diameter parameter input
        diam_frame = ttk.Frame(left_frame)
        diam_frame.pack(fill=tk.X, pady=2)
        ttk.Label(diam_frame, text="Dish diameter (mm):").pack(side=tk.LEFT)
        self.diameter_var = tk.DoubleVar(value=config.dish_diameter_mm)
        self.diameter_var.trace_add('write', self.on_diameter_changed)
        diam_entry = ttk.Entry(diam_frame, textvariable=self.diameter_var, width=6)
        diam_entry.pack(side=tk.LEFT, padx=5)

        self.diameter_btn = ttk.Button(left_frame, text="1. Calibrate dish diameter", command=self.start_diameter_calib)
        self.diameter_btn.pack(fill=tk.X, pady=2)
        self.root_btn = ttk.Button(left_frame, text="2. Calibrate flame root", command=self.start_root_calib, state=tk.DISABLED)
        self.root_btn.pack(fill=tk.X, pady=2)
        self.calib_status = ttk.Label(left_frame, text="Status: not calibrated", foreground="red")
        self.calib_status.pack(anchor=tk.W, pady=5)
        
        ttk.Label(left_frame, text="Flame segmentation parameters", font=('Arial',12,'bold')).pack(anchor=tk.W, pady=(15,5))
        self.hsv_btn = ttk.Button(left_frame, text="Open HSV tuning window", command=self.open_hsv_window, state=tk.DISABLED)
        self.hsv_btn.pack(fill=tk.X, pady=2)
        
        self.correct_btn = ttk.Button(left_frame, text="Manually correct flame region", command=self.manual_correct_mask, state=tk.DISABLED)
        self.correct_btn.pack(fill=tk.X, pady=2)
        
        self.top_auto_btn = ttk.Button(left_frame, text="Auto-detect flame top point", command=self.auto_detect_and_show, state=tk.DISABLED)
        self.top_auto_btn.pack(fill=tk.X, pady=2)
        self.top_manual_btn = ttk.Button(left_frame, text="Manually select flame top point", command=self.start_manual_top, state=tk.DISABLED)
        self.top_manual_btn.pack(fill=tk.X, pady=2)
        
        # Display settings
        ttk.Label(left_frame, text="Display settings", font=('Arial',12,'bold')).pack(anchor=tk.W, pady=(15,5))
        settings_frame = ttk.Frame(left_frame)
        settings_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(settings_frame, text="Contour thickness:").grid(row=0, column=0, sticky=tk.W)
        self.thickness_var = tk.IntVar(value=self.contour_thickness)
        thickness_slider = ttk.Scale(settings_frame, from_=1, to=5, variable=self.thickness_var, orient=tk.HORIZONTAL, command=self.on_display_setting_changed)
        thickness_slider.grid(row=0, column=1, sticky=tk.EW, padx=5)
        thickness_entry = ttk.Entry(settings_frame, textvariable=self.thickness_var, width=3)
        thickness_entry.grid(row=0, column=2, padx=2)
        
        ttk.Label(settings_frame, text="Dash length (px):").grid(row=1, column=0, sticky=tk.W)
        self.dash_var = tk.IntVar(value=self.dash_length)
        dash_slider = ttk.Scale(settings_frame, from_=5, to=30, variable=self.dash_var, orient=tk.HORIZONTAL, command=self.on_display_setting_changed)
        dash_slider.grid(row=1, column=1, sticky=tk.EW, padx=5)
        dash_entry = ttk.Entry(settings_frame, textvariable=self.dash_var, width=3)
        dash_entry.grid(row=1, column=2, padx=2)
        
        ttk.Label(settings_frame, text="Font size:").grid(row=2, column=0, sticky=tk.W)
        self.font_var = tk.DoubleVar(value=self.font_scale)
        font_slider = ttk.Scale(settings_frame, from_=0.5, to=1.5, variable=self.font_var, orient=tk.HORIZONTAL, command=self.on_display_setting_changed)
        font_slider.grid(row=2, column=1, sticky=tk.EW, padx=5)
        font_entry = ttk.Entry(settings_frame, textvariable=self.font_var, width=3)
        font_entry.grid(row=2, column=2, padx=2)
        
        settings_frame.columnconfigure(1, weight=1)
        
        ttk.Label(left_frame, text="Analysis results", font=('Arial',12,'bold')).pack(anchor=tk.W, pady=(15,5))
        self.result_text = tk.Text(left_frame, height=6, width=30, state=tk.DISABLED)
        self.result_text.pack(fill=tk.X, pady=5)
        self.save_btn = ttk.Button(left_frame, text="Save result image", command=self.save_result_image, state=tk.DISABLED)
        self.save_btn.pack(fill=tk.X, pady=(2,0))

        self.save_mask_var = tk.BooleanVar(value=False)
        save_mask_cb = ttk.Checkbutton(left_frame, text="Also save black-and-white mask", variable=self.save_mask_var)
        save_mask_cb.pack(anchor=tk.W, pady=(0,2))
        
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def on_display_setting_changed(self, *args):
        self.contour_thickness = self.thickness_var.get()
        self.dash_length = self.dash_var.get()
        self.font_scale = self.font_var.get()
        if config.contour is not None and config.top_point_original is not None:
            self.show_top_point_on_display()

    def on_diameter_changed(self, *args):
        """Synchronize the diameter entry value to config."""
        try:
            val = self.diameter_var.get()
            if val > 0:
                config.dish_diameter_mm = val
        except tk.TclError:
            pass  # Ignore invalid input and keep the current value
    
    def load_image_list(self):
        image_files = get_all_image_files('.')
        self.image_combo['values'] = image_files
        if image_files:
            self.image_combo.current(0)
            self.on_image_selected(None)
        else:
            self.image_combo.set('')
            messagebox.showinfo("Info", "No image files found (supported: jpg, jpeg, png, bmp, tiff)")
    
    def on_image_selected(self, event):
        path = self.image_combo.get()
        if not path or not os.path.exists(path):
            return
        config.current_image_path = path
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "Failed to read image")
            return
        config.img_original = img
        config.orig_h, config.orig_w = img.shape[:2]
        # Reset everything
        config.pixels_per_mm = None
        config.root_y_original = None
        config.diameter_points_original = []
        config.mask = None
        config.contour = None
        config.top_point_original = None
        config.height_mm = None
        config.area_mm2 = None
        self.click_mode = None
        self.temp_points_display.clear()
        self.temp_points_original.clear()
        self.root_btn.config(state=tk.DISABLED)
        self.hsv_btn.config(state=tk.DISABLED)
        self.correct_btn.config(state=tk.DISABLED)
        self.top_auto_btn.config(state=tk.DISABLED)
        self.top_manual_btn.config(state=tk.DISABLED)
        self.save_btn.config(state=tk.DISABLED)
        self.calib_status.config(text="Status: not calibrated", foreground="red")
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Waiting for analysis...\n")
        self.result_text.config(state=tk.DISABLED)
        self.display_original_image()
        self.status_var.set(f"Loaded: {path}")
    
    def display_original_image(self, add_overlay=False):
        if config.img_original is None:
            return
        img = config.img_original.copy()
        if add_overlay and config.mask is not None:
            overlay = img.copy()
            overlay[config.mask > 0] = [0,0,255]
            img = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)
        max_w, max_h = get_screen_max_size()
        disp_w = max_w - 320
        disp_h = max_h - 100
        disp_img, scale = resize_for_display(img, disp_w, disp_h)
        config.display_scale = scale
        config.display_h, config.display_w = disp_img.shape[:2]
        self.current_display_img = disp_img
        self.canvas.config(scrollregion=(0,0,config.display_w,config.display_h))
        if self.canvas_image_id:
            self.canvas.delete(self.canvas_image_id)
        pil_img = pil_image_from_cv(disp_img)
        tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas_image_id = self.canvas.create_image(0,0, image=tk_img, anchor=tk.NW)
        self.canvas.image = tk_img
    
    def on_canvas_resize(self, event):
        if hasattr(self,'current_display_img'):
            self.canvas.config(scrollregion=(0,0,config.display_w,config.display_h))
    
    def on_canvas_click(self, event):
        if self.click_mode is None:
            return
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        if x<0 or y<0 or x>config.display_w or y>config.display_h:
            return
        x_orig = int(x / config.display_scale)
        y_orig = int(y / config.display_scale)
        self.temp_points_display.append((x,y))
        self.temp_points_original.append((x_orig,y_orig))
        img_marked = self.current_display_img.copy()
        for (px,py) in self.temp_points_display:
            cv2.circle(img_marked, (int(px),int(py)), 6, (0,255,0), -1)
        pil_img = pil_image_from_cv(img_marked)
        tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.itemconfig(self.canvas_image_id, image=tk_img)
        self.canvas.image = tk_img
        
        if self.click_mode == 'diameter' and len(self.temp_points_original)==2:
            (x1,y1),(x2,y2) = self.temp_points_original
            pix_dist = np.hypot(x2-x1, y2-y1)
            config.pixels_per_mm = pix_dist / config.dish_diameter_mm
            self.calib_status.config(text=f"Diameter calibration done ({config.pixels_per_mm:.2f} px/mm)", foreground="green")
            self.root_btn.config(state=tk.NORMAL)
            self.click_mode = None
            self.status_var.set("Diameter calibrated; please calibrate the flame root")
        elif self.click_mode == 'root' and len(self.temp_points_original)==1:
            config.root_y_original = self.temp_points_original[0][1]
            self.calib_status.config(text=f"Root calibration done (y={config.root_y_original})", foreground="green")
            self.hsv_btn.config(state=tk.NORMAL)
            self.click_mode = None
            self.status_var.set("Root calibrated; please open the HSV tuning window")
        elif self.click_mode == 'top_manual' and len(self.temp_points_original)==1:
            config.top_point_original = self.temp_points_original[0]
            compute_metrics()
            self.update_result_display()
            self.show_top_point_on_display()
            self.click_mode = None
            self.status_var.set("Top point marked manually")
    
    def start_diameter_calib(self):
        self.click_mode = 'diameter'
        self.temp_points_display.clear()
        self.temp_points_original.clear()
        self.status_var.set("Click the two ends of the dish diameter")
        self.display_original_image()
    
    def start_root_calib(self):
        if config.pixels_per_mm is None:
            messagebox.showwarning("Warning", "Please complete diameter calibration first")
            return
        self.click_mode = 'root'
        self.temp_points_display.clear()
        self.temp_points_original.clear()
        self.status_var.set("Click the center of the dish top edge")
        self.display_original_image()
    
    def open_hsv_window(self):
        if config.img_original is None:
            return
        win = tk.Toplevel(self.root)
        win.title("HSV threshold tuning - flame segmentation")
        win.geometry("1000x700")
        
        left_frame = ttk.Frame(win)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        right_frame = ttk.Frame(win)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        left_canvas = tk.Canvas(left_frame, bg='gray')
        left_canvas.pack(expand=True, fill=tk.BOTH)
        right_canvas = tk.Canvas(right_frame, bg='black')
        right_canvas.pack(expand=True, fill=tk.BOTH)
        
        control = ttk.Frame(win)
        control.pack(side=tk.BOTTOM, fill=tk.X, padx=5, pady=5)
        
        # Variables
        var_h1_low = tk.IntVar(value=config.h_low1)
        var_h1_high = tk.IntVar(value=config.h_high1)
        var_s1_low = tk.IntVar(value=config.s_low1)
        var_s1_high = tk.IntVar(value=config.s_high1)
        var_v1_low = tk.IntVar(value=config.v_low1)
        var_v1_high = tk.IntVar(value=config.v_high1)
        var_use2 = tk.BooleanVar(value=config.use_second)
        var_h2_low = tk.IntVar(value=config.h_low2)
        var_h2_high = tk.IntVar(value=config.h_high2)
        var_s2_low = tk.IntVar(value=config.s_low2)
        var_s2_high = tk.IntVar(value=config.s_high2)
        var_v2_low = tk.IntVar(value=config.v_low2)
        var_v2_high = tk.IntVar(value=config.v_high2)
        
        def update_mask(*args):
            config.h_low1 = var_h1_low.get()
            config.h_high1 = var_h1_high.get()
            config.s_low1 = var_s1_low.get()
            config.s_high1 = var_s1_high.get()
            config.v_low1 = var_v1_low.get()
            config.v_high1 = var_v1_high.get()
            config.use_second = var_use2.get()
            config.h_low2 = var_h2_low.get()
            config.h_high2 = var_h2_high.get()
            config.s_low2 = var_s2_low.get()
            config.s_high2 = var_s2_high.get()
            config.v_low2 = var_v2_low.get()
            config.v_high2 = var_v2_high.get()
            mask = compute_mask_from_hsv()
            if mask is None:
                return
            overlay = config.img_original.copy()
            overlay[mask>0] = [0,0,255]
            blended = cv2.addWeighted(config.img_original, 0.6, overlay, 0.4, 0)
            w1 = left_canvas.winfo_width() or 500
            h1 = left_canvas.winfo_height() or 400
            disp_left, _ = resize_for_display(blended, w1, h1)
            pil_left = pil_image_from_cv(disp_left)
            tk_left = ImageTk.PhotoImage(pil_left)
            left_canvas.delete("all")
            left_canvas.create_image(0,0, image=tk_left, anchor=tk.NW)
            left_canvas.image = tk_left
            disp_right, _ = resize_for_display(mask, w1, h1)
            pil_right = pil_image_from_cv(disp_right)
            tk_right = ImageTk.PhotoImage(pil_right)
            right_canvas.delete("all")
            right_canvas.create_image(0,0, image=tk_right, anchor=tk.NW)
            right_canvas.image = tk_right
        
        def add_control(parent, label, var, from_, to, row):
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, padx=5, pady=2)
            slider = ttk.Scale(parent, from_=from_, to=to, variable=var, orient=tk.HORIZONTAL, command=lambda x: update_mask())
            slider.grid(row=row, column=1, sticky=tk.EW, padx=5)
            entry = ttk.Entry(parent, textvariable=var, width=5)
            entry.grid(row=row, column=2, padx=5)
            var.trace_add('write', lambda *a: update_mask())
        
        frame1 = ttk.LabelFrame(control, text="First red range")
        frame1.pack(fill=tk.X, pady=5)
        add_control(frame1, "H low", var_h1_low, 0, 180, 0)
        add_control(frame1, "H high", var_h1_high, 0, 180, 1)
        add_control(frame1, "S low", var_s1_low, 0, 255, 2)
        add_control(frame1, "S high", var_s1_high, 0, 255, 3)
        add_control(frame1, "V low", var_v1_low, 0, 255, 4)
        add_control(frame1, "V high", var_v1_high, 0, 255, 5)
        
        frame2 = ttk.LabelFrame(control, text="Second red range")
        frame2.pack(fill=tk.X, pady=5)
        ttk.Checkbutton(frame2, text="Enable second range", variable=var_use2, command=update_mask).grid(row=0, column=0, columnspan=3, sticky=tk.W)
        add_control(frame2, "H low", var_h2_low, 0, 180, 1)
        add_control(frame2, "H high", var_h2_high, 0, 180, 2)
        add_control(frame2, "S low", var_s2_low, 0, 255, 3)
        add_control(frame2, "S high", var_s2_high, 0, 255, 4)
        add_control(frame2, "V low", var_v2_low, 0, 255, 5)
        add_control(frame2, "V high", var_v2_high, 0, 255, 6)
        
        def confirm():
            update_mask()
            contour = extract_flame_contour()
            if contour is None:
                messagebox.showwarning("Warning", "No flame contour detected")
                return
            messagebox.showinfo("Success", "Segmentation parameters saved")
            win.destroy()
            self.display_original_image(add_overlay=True)
            self.correct_btn.config(state=tk.NORMAL)
            self.top_auto_btn.config(state=tk.NORMAL)
            self.top_manual_btn.config(state=tk.NORMAL)
            self.status_var.set("Flame segmentation done; you may manually correct or detect the top point")
        ttk.Button(control, text="Apply and close", command=confirm).pack(pady=10)
        update_mask()
    
    def manual_correct_mask(self):
        if config.img_original is None or config.mask is None:
            messagebox.showwarning("Warning", "Please complete flame segmentation first")
            return
        def on_correct_done():
            self.display_original_image(add_overlay=True)
            extract_flame_contour()
            if config.top_point_original is not None:
                if cv2.pointPolygonTest(config.contour, config.top_point_original, False) < 0:
                    auto_detect_top_point()
            else:
                auto_detect_top_point()
            compute_metrics()
            self.update_result_display()
            self.show_top_point_on_display()
            self.status_var.set("Manual correction done; flame region updated")
        MaskCorrectionWindow(self.root, config.img_original, config.mask, on_correct_done)
    
    def auto_detect_and_show(self):
        if config.pixels_per_mm is None or config.root_y_original is None:
            messagebox.showwarning("Warning", "Please complete diameter and root calibration first")
            return
        if config.contour is None:
            messagebox.showwarning("Warning", "Please complete flame segmentation first")
            return
        auto_detect_top_point()
        compute_metrics()
        self.update_result_display()
        self.show_top_point_on_display()
        self.status_var.set("Top point detected automatically")
    
    def start_manual_top(self):
        if config.contour is None:
            messagebox.showwarning("Warning", "Please complete flame segmentation first")
            return
        self.click_mode = 'top_manual'
        self.temp_points_display.clear()
        self.temp_points_original.clear()
        self.status_var.set("Please click the flame top point")
        self.display_original_image()
    
    def show_top_point_on_display(self):
        if config.img_original is None or config.contour is None:
            return
        img = config.img_original.copy()
        draw_dashed_contour(img, config.contour,
                            color=(255,255,255),
                            thickness=self.contour_thickness,
                            dash_length=self.dash_length)
        if config.top_point_original:
            cv2.circle(img, config.top_point_original, 8, (0,0,255), -1)
        if config.root_y_original:
            cv2.line(img, (0, config.root_y_original), (img.shape[1], config.root_y_original), (255,255,255), 2)
        if config.top_point_original and config.root_y_original:
            pt = config.top_point_original
            cv2.line(img, (pt[0], pt[1]), (pt[0], config.root_y_original), (255,255,0), 2)
            mid_y = (pt[1] + config.root_y_original)//2
            if config.height_mm is not None:
                cv2.putText(img, f"H = {config.height_mm:.1f} mm", (pt[0]+5, mid_y),
                            cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (255,255,0), 2)
        if config.area_mm2 is not None:
            cv2.putText(img, f"Area = {config.area_mm2:.1f} mm2", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (255,255,255), 2)
        max_w, max_h = get_screen_max_size()
        disp_img, _ = resize_for_display(img, max_w-320, max_h-100)
        pil_img = pil_image_from_cv(disp_img)
        tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.itemconfig(self.canvas_image_id, image=tk_img)
        self.canvas.image = tk_img
        self.current_display_img = disp_img
    
    def update_result_display(self):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        if config.height_mm is not None and config.area_mm2 is not None:
            txt = f"Flame height: {config.height_mm:.2f} mm\n"
            txt += f"Flame area: {config.area_mm2:.2f} mm²\n"
            if config.top_point_original:
                txt += f"Top point: {config.top_point_original}\n"
            self.result_text.insert(tk.END, txt)
            self.save_btn.config(state=tk.NORMAL)
        else:
            self.result_text.insert(tk.END, "Analysis incomplete; please calibrate and segment the flame first.")
        self.result_text.config(state=tk.DISABLED)
    
    def save_result_image(self):
        if config.img_original is None or config.contour is None:
            return
        img = config.img_original.copy()
        draw_dashed_contour(img, config.contour,
                            color=(255,255,255),
                            thickness=self.contour_thickness,
                            dash_length=self.dash_length)
        if config.top_point_original:
            cv2.circle(img, config.top_point_original, 8, (0,0,255), -1)
        if config.root_y_original:
            cv2.line(img, (0, config.root_y_original), (img.shape[1], config.root_y_original), (255,255,255), 2)
        if config.top_point_original and config.root_y_original:
            pt = config.top_point_original
            cv2.line(img, (pt[0], pt[1]), (pt[0], config.root_y_original), (255,255,0), 2)
            mid_y = (pt[1] + config.root_y_original)//2
            if config.height_mm is not None:
                cv2.putText(img, f"H = {config.height_mm:.1f} mm", (pt[0]+5, mid_y),
                            cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (255,255,0), 2)
        if config.area_mm2 is not None:
            cv2.putText(img, f"Area = {config.area_mm2:.1f} mm2", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (255,255,255), 2)
        base, ext = os.path.splitext(config.current_image_path)
        save_path = f"{base}_result{ext}"
        cv2.imwrite(save_path, img)

        saved_files = [save_path]

        # Also save the black-and-white mask when the option is checked
        if self.save_mask_var.get() and config.mask is not None:
            mask_path = f"{base}_mask{ext}"
            cv2.imwrite(mask_path, config.mask)
            saved_files.append(mask_path)

        msg = "\n".join(saved_files)
        messagebox.showinfo("Saved", f"Saved to:\n{msg}")