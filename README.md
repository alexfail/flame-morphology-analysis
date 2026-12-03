# Flame Morphology Analysis

A Tkinter-based GUI tool for measuring flame height and projected area from
combustion video frames. It implements the HSV-based image-processing protocol
used to extract the flame geometric parameters reported in the accompanying
manuscript on flame-retardant microcapsules for lithium-ion battery safety
(see the figure on electrolyte ignition tests).

## What it does

- Loads a sequence of video frames (JPG/PNG/BMP/TIFF) from the `data/` folder.
- Calibrates pixel-to-millimeter scale using the known surface-dish diameter.
- Segments the flame region in HSV color space.
- Provides a manual mask-correction window to add or erase flame pixels.
- Detects the flame top point automatically or manually.
- Reports flame height (mm) and projected area (mm²), and saves annotated images.

## Dependencies

- Python 3.x
- opencv-python
- numpy
- Pillow

Install with:

```bash
pip install -r requirements.txt
```

## Usage

1. Run `python main.py` (on Windows you can also double-click `run.bat`).
2. Select an image from the dropdown (images are auto-discovered recursively
   under `data/`).
3. Calibrate: click "Calibrate dish diameter" and click the two ends of the dish
   diameter; then "Calibrate flame root" and click the center of the dish top edge.
4. Open the HSV tuning window to segment the flame; adjust the ranges if needed.
5. Optionally use "Manual correction" to refine the mask.
6. Detect the flame top point (auto or manual); height and area are displayed and
   can be saved together with the mask.

## Calibration

The pixel-to-millimeter scale is set by the surface-dish diameter in
`config.json` (`calibration.dish_diameter_mm`, default 70 mm). Change this value
to match the dish used in your experiment.

## Segmentation (HSV) settings

We recommend using **only the first red range** (leave "Enable second range"
unchecked). For a black background, the following first-range parameters work
well:

| Parameter | Value   |
|-----------|---------|
| H low     | 0       |
| H high    | 180     |
| S low     | 0       |
| S high    | 255     |
| V low     | adjust  |
| V high    | 255     |

Keep H, S, and V high fixed as above, and only adjust **V low** until all flame
features are captured (V low mainly separates the bright flame from the dark
background).

## Experimental setup recommendations

To make segmentation robust, keep the experimental background as clean and dark
as possible. The stand and the igniter should be as close to black (consistent
with the background) as possible, so that the flame is the dominant bright region
and can be reliably extracted.

## Disclaimer

This program is provided solely for the quantitative identification of the
electrolyte ignition test results. The program itself is independent of the
results reported in the accompanying paper; the paper focuses only on the
combustion intensity of the electrolyte ignition.

## License

MIT — see [LICENSE](LICENSE).
