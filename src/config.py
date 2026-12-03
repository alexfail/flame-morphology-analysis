# src/config.py
# Global configuration class and singleton instance

import json
import os

class GlobalConfig:
    def __init__(self):
        self.img_original = None
        self.display_scale = 1.0
        self.orig_h, self.orig_w = 0, 0
        self.display_h, self.display_w = 0, 0
        self.pixels_per_mm = None
        self.root_y_original = None
        self.diameter_points_original = []
        self.mask = None
        # HSV parameters (first red range)
        self.h_low1 = 0
        self.h_high1 = 10
        self.s_low1 = 80
        self.s_high1 = 255
        self.v_low1 = 150
        self.v_high1 = 255
        # Second red range
        self.use_second = True
        self.h_low2 = 160
        self.h_high2 = 180
        self.s_low2 = 80
        self.s_high2 = 255
        self.v_low2 = 150
        self.v_high2 = 255
        self.contour = None
        self.top_point_original = None
        self.height_mm = None
        self.area_mm2 = None
        self.current_image_path = None

        # Physical calibration parameters: loaded from config.json; defaults used if the file is missing
        self.dish_diameter_mm = 70.0
        self._load_physical_config()

    def _load_physical_config(self):
        """Load physical calibration parameters from config.json in the project root."""
        config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config.json')
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            calib = data.get('calibration', {})
            self.dish_diameter_mm = float(calib.get('dish_diameter_mm', 70.0))
        except (FileNotFoundError, json.JSONDecodeError, ValueError):
            # Fall back to defaults if the config file is missing or malformed
            pass

config = GlobalConfig()