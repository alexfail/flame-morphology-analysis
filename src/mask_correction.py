# src/mask_correction.py
# Window for manual mask correction

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import ImageTk
from src.config import config
from src.utils import resize_for_display, pil_image_from_cv, extract_flame_contour, auto_detect_top_point, compute_metrics

class MaskCorrectionWindow:
    def __init__(self, parent, original_img, mask, on_apply_callback):
        self.parent = parent
        self.original_img = original_img.copy()
        self.current_mask = mask.copy()
        self.on_apply = on_apply_callback
        self.drawing = False
        self.mode = 'add'
        self.brush_size = 10
        self.display_scale = 1.0
        self.circle_id = None
        self.mouse_inside = False
        self.last_mouse_display = (0, 0)
        
        self.win = tk.Toplevel(parent)
        self.win.title("Manual flame region correction - left-click to draw (add/erase)  circle shows brush size")
        self.win.geometry("1400x800")
        
        # Left: original image with semi-transparent flame overlay
        left_frame = ttk.Frame(self.win)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.canvas = tk.Canvas(left_frame, bg='gray')
        self.canvas.pack(expand=True, fill=tk.BOTH)
        
        # Right: black-and-white mask reference (same size)
        right_frame = ttk.Frame(self.win)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        ttk.Label(right_frame, text="Current mask (black & white)", font=('Arial',10,'bold')).pack(anchor=tk.NW, pady=(0,5))
        self.mask_canvas = tk.Canvas(right_frame, bg='black')
        self.mask_canvas.pack(expand=True, fill=tk.BOTH)
        
        # Right control panel (below the mask)
        control_frame = ttk.LabelFrame(right_frame, text="Control panel")
        control_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(control_frame, text="Mode", font=('Arial',10,'bold')).pack(anchor=tk.W, pady=(5,0))
        self.mode_var = tk.StringVar(value='add')
        add_btn = ttk.Radiobutton(control_frame, text="Add flame region", variable=self.mode_var, value='add', command=self.set_mode)
        add_btn.pack(anchor=tk.W)
        erase_btn = ttk.Radiobutton(control_frame, text="Erase flame region", variable=self.mode_var, value='erase', command=self.set_mode)
        erase_btn.pack(anchor=tk.W)
        
        ttk.Label(control_frame, text="Brush size", font=('Arial',10,'bold')).pack(anchor=tk.W, pady=(10,0))
        self.brush_var = tk.IntVar(value=self.brush_size)
        brush_slider = ttk.Scale(control_frame, from_=3, to=30, variable=self.brush_var, orient=tk.HORIZONTAL, command=self.set_brush)
        brush_slider.pack(fill=tk.X, pady=5)
        self.brush_label = ttk.Label(control_frame, text=f"Radius: {self.brush_size} px")
        self.brush_label.pack()
        
        ttk.Button(control_frame, text="Reset to auto-segmented mask", command=self.reset_mask).pack(pady=10)
        
        self.result_frame = ttk.LabelFrame(control_frame, text="Current measurements")
        self.result_frame.pack(fill=tk.X, pady=10)
        self.height_label = ttk.Label(self.result_frame, text="Height: -- mm")
        self.height_label.pack(anchor=tk.W)
        self.area_label = ttk.Label(self.result_frame, text="Area: -- mm²")
        self.area_label.pack(anchor=tk.W)
        
        ttk.Button(control_frame, text="Apply and close", command=self.apply).pack(pady=10)
        ttk.Button(control_frame, text="Cancel", command=self.win.destroy).pack()
        
        # Mouse event bindings
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.canvas.bind("<Motion>", self.on_mouse_move)
        self.canvas.bind("<Enter>", self.on_mouse_enter)
        self.canvas.bind("<Leave>", self.on_mouse_leave)
        
        self.display_img = None
        self.canvas_image_id = None
        self.mask_canvas_image_id = None
        
        self.update_display()
        self.update_metrics()
    
    def set_mode(self):
        self.mode = self.mode_var.get()
    
    def set_brush(self, val):
        self.brush_size = int(float(val))
        self.brush_label.config(text=f"Radius: {self.brush_size} px")
        if self.mouse_inside:
            self.update_circle(self.last_mouse_display[0], self.last_mouse_display[1])
    
    def reset_mask(self):
        if config.mask is not None:
            self.current_mask = config.mask.copy()
        else:
            self.current_mask = np.zeros_like(self.original_img[:,:,0], dtype=np.uint8)
        self.update_display()
        self.update_metrics()
    
    def start_draw(self, event):
        self.drawing = True
        self.draw(event)
    
    def draw(self, event):
        if not self.drawing:
            return
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        self.update_circle_forced(x, y)
        x_orig = int(x / self.display_scale)
        y_orig = int(y / self.display_scale)
        r = self.brush_size
        h, w = self.current_mask.shape
        x1 = max(0, x_orig - r)
        y1 = max(0, y_orig - r)
        x2 = min(w, x_orig + r)
        y2 = min(h, y_orig + r)
        if self.mode == 'add':
            self.current_mask[y1:y2, x1:x2] = 255
        else:
            self.current_mask[y1:y2, x1:x2] = 0
        self.update_display()
        self.update_metrics()
    
    def stop_draw(self, event):
        self.drawing = False
    
    def on_canvas_resize(self, event):
        self.update_display()
    
    def update_display(self):
        # Update the left overlay image
        overlay = self.original_img.copy()
        overlay[self.current_mask > 0] = [0, 0, 255]
        blended = cv2.addWeighted(self.original_img, 0.6, overlay, 0.4, 0)
        canvas_w = self.canvas.winfo_width() or 800
        canvas_h = self.canvas.winfo_height() or 600
        disp_img, scale = resize_for_display(blended, canvas_w, canvas_h)
        self.display_scale = scale
        pil_img = pil_image_from_cv(disp_img)
        tk_img = ImageTk.PhotoImage(pil_img)
        if self.canvas_image_id is None:
            self.canvas_image_id = self.canvas.create_image(0, 0, image=tk_img, anchor=tk.NW)
        else:
            self.canvas.itemconfig(self.canvas_image_id, image=tk_img)
        self.canvas.image = tk_img
        self.canvas.config(scrollregion=(0, 0, disp_img.shape[1], disp_img.shape[0]))
        
        # Update the right black-and-white mask (same size as left)
        mask_canvas_w = self.mask_canvas.winfo_width() or canvas_w
        mask_canvas_h = self.mask_canvas.winfo_height() or canvas_h
        mask_disp, _ = resize_for_display(self.current_mask, mask_canvas_w, mask_canvas_h)
        if len(mask_disp.shape) == 2:
            mask_disp = cv2.cvtColor(mask_disp, cv2.COLOR_GRAY2BGR)
        pil_mask = pil_image_from_cv(mask_disp)
        tk_mask = ImageTk.PhotoImage(pil_mask)
        if self.mask_canvas_image_id is None:
            self.mask_canvas_image_id = self.mask_canvas.create_image(0, 0, image=tk_mask, anchor=tk.NW)
        else:
            self.mask_canvas.itemconfig(self.mask_canvas_image_id, image=tk_mask)
        self.mask_canvas.image = tk_mask
        self.mask_canvas.config(scrollregion=(0, 0, mask_disp.shape[1], mask_disp.shape[0]))
        
        if self.mouse_inside:
            self.update_circle(self.last_mouse_display[0], self.last_mouse_display[1])
        else:
            self.hide_circle()
    
    def update_metrics(self):
        contours, _ = cv2.findContours(self.current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self.height_label.config(text="Height: -- mm")
            self.area_label.config(text="Area: -- mm²")
            return
        main_contour = max(contours, key=cv2.contourArea)
        area_px = cv2.contourArea(main_contour)
        area_mm2 = area_px / (config.pixels_per_mm ** 2) if config.pixels_per_mm else 0
        if config.root_y_original is not None:
            min_y = np.min(main_contour[:, 0, 1])
            height_px = config.root_y_original - min_y
            height_mm = max(height_px, 0) / config.pixels_per_mm if config.pixels_per_mm else 0
            self.height_label.config(text=f"Height: {height_mm:.2f} mm")
        else:
            self.height_label.config(text="Height: root not calibrated")
        self.area_label.config(text=f"Area: {area_mm2:.2f} mm²")
    
    def update_circle(self, x, y):
        if not self.mouse_inside:
            return
        radius = self.brush_size * self.display_scale
        if radius < 1:
            radius = 1
        if self.circle_id is None:
            self.circle_id = self.canvas.create_oval(x - radius, y - radius,
                                                     x + radius, y + radius,
                                                     outline='white', width=2, tags='cursor_circle')
        else:
            self.canvas.coords(self.circle_id, x - radius, y - radius, x + radius, y + radius)
        self.canvas.tag_raise(self.circle_id)
    
    def update_circle_forced(self, x, y):
        radius = self.brush_size * self.display_scale
        if radius < 1:
            radius = 1
        if self.circle_id is None:
            self.circle_id = self.canvas.create_oval(x - radius, y - radius,
                                                     x + radius, y + radius,
                                                     outline='white', width=2, tags='cursor_circle')
        else:
            self.canvas.coords(self.circle_id, x - radius, y - radius, x + radius, y + radius)
        self.canvas.tag_raise(self.circle_id)
        self.last_mouse_display = (x, y)
    
    def hide_circle(self):
        if self.circle_id is not None:
            self.canvas.delete(self.circle_id)
            self.circle_id = None
    
    def on_mouse_enter(self, event):
        self.mouse_inside = True
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        self.last_mouse_display = (x, y)
        self.update_circle(x, y)
    
    def on_mouse_move(self, event):
        if not self.mouse_inside:
            return
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        self.last_mouse_display = (x, y)
        self.update_circle(x, y)
    
    def on_mouse_leave(self, event):
        self.mouse_inside = False
        self.hide_circle()
    
    def apply(self):
        config.mask = self.current_mask.copy()
        extract_flame_contour()
        if config.top_point_original is not None:
            if cv2.pointPolygonTest(config.contour, config.top_point_original, False) < 0:
                auto_detect_top_point()
        compute_metrics()
        self.on_apply()
        self.win.destroy()