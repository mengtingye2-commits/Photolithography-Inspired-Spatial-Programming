"""
Process an image to generate:
1. A transparency black image based on wavelength-to-non_translucency mapping
2. A simulated hue-only image

Usage:
    python process_image.py <input_image> <height> <width> <pixel_size_mm>

Example:
    python process_image.py input.jpg 100 100 0.5
"""

import os
import sys
import csv
import numpy as np
from PIL import Image
import colorsys


def get_data_path(filename):
    """Get path to data files, works for both dev and PyInstaller bundle."""
    if getattr(sys, 'frozen', False):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, 'data', filename)


def load_wavelength_mapping():
    """Load the wavelength to non_translucency mapping."""
    wavelengths = []
    non_translucencies = []
    with open(get_data_path('wavelength_to_non_translucency.csv'), 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            wavelengths.append(float(row['wavelength']))
            non_translucencies.append(float(row['non_translucency']))
    return np.array(wavelengths), np.array(non_translucencies)


def hue_to_wavelength(hue):
    """Convert hue (0-1) to approximate wavelength in nm via piecewise linear interpolation."""
    hue_to_wl_points = [
        (0.0, 650), (0.05, 620), (0.10, 600), (0.17, 580),
        (0.25, 560), (0.33, 530), (0.42, 510), (0.50, 490),
        (0.58, 480), (0.67, 470), (0.75, 450),
    ]

    if hue > 0.75:
        # Magenta is non-spectral; interpolate back toward red
        t = (hue - 0.75) / 0.25
        return 450 + t * 200

    for i in range(len(hue_to_wl_points) - 1):
        h1, wl1 = hue_to_wl_points[i]
        h2, wl2 = hue_to_wl_points[i + 1]
        if h1 <= hue <= h2:
            t = (hue - h1) / (h2 - h1)
            return wl1 + t * (wl2 - wl1)

    return 550  # fallback


def find_non_translucency(wavelength, wavelengths, non_translucencies):
    """Find non_translucency for a given wavelength using interpolation."""
    wavelength = np.clip(wavelength, wavelengths.min(), wavelengths.max())
    return np.interp(wavelength, wavelengths[::-1], non_translucencies[::-1])


def hue_to_rgb(hue):
    """Convert hue (0-1) to RGB with full saturation and lightness=0.5."""
    r, g, b = colorsys.hls_to_rgb(hue, 0.5, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def process_image(input_path, target_height, target_width, pixel_size_mm, output_dir='.', progress_callback=None):
    """
    Process an image and generate two outputs:
    1. Transparency black image (RGBA, alpha = non_translucency)
    2. Hue-only simulated image (RGB, full saturation)
    """
    wavelengths, non_translucencies = load_wavelength_mapping()

    img = Image.open(input_path).convert('RGB')
    img_resized = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
    pixels = np.array(img_resized)

    transparency_img = np.zeros((target_height, target_width, 4), dtype=np.uint8)
    hue_img = np.zeros((target_height, target_width, 3), dtype=np.uint8)

    total_pixels = target_height * target_width
    processed = 0

    for y in range(target_height):
        for x in range(target_width):
            r, g, b = pixels[y, x]

            # White or black pixels → fully transparent
            if (r >= 250 and g >= 250 and b >= 250) or (r <= 5 and g <= 5 and b <= 5):
                transparency_img[y, x] = [0, 0, 0, 0]
                hue_img[y, x] = [255, 255, 255]
            else:
                h, l, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
                wavelength = hue_to_wavelength(h)
                non_trans = int(np.clip(find_non_translucency(wavelength, wavelengths, non_translucencies), 0, 255))
                transparency_img[y, x] = [0, 0, 0, non_trans]
                hue_img[y, x] = hue_to_rgb(h)

            processed += 1
            if progress_callback and processed % 100 == 0:
                progress_callback(processed / total_pixels * 100)

    dpi = 25.4 / pixel_size_mm
    transparency_pil = Image.fromarray(transparency_img, mode='RGBA')
    hue_pil = Image.fromarray(hue_img, mode='RGB')

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    transparency_path = os.path.join(output_dir, f'{base_name}_transparency.png')
    hue_path = os.path.join(output_dir, f'{base_name}_hue.png')

    transparency_pil.save(transparency_path, dpi=(dpi, dpi))
    hue_pil.save(hue_path, dpi=(dpi, dpi))

    if progress_callback:
        progress_callback(100)

    print(f"Processed image: {input_path}")
    print(f"Target resolution: {target_width}x{target_height}")
    print(f"Pixel size: {pixel_size_mm} mm")
    print(f"Output DPI: {dpi:.2f}")
    print(f"Transparency image saved to: {transparency_path}")
    print(f"Hue image saved to: {hue_path}")

    return transparency_path, hue_path


def main():
    if len(sys.argv) != 5:
        print("Usage: python process_image.py <input_image> <height> <width> <pixel_size_mm>")
        print("Example: python process_image.py input.jpg 100 100 0.5")
        sys.exit(1)

    input_path = sys.argv[1]
    target_height = int(sys.argv[2])
    target_width = int(sys.argv[3])
    pixel_size_mm = float(sys.argv[4])

    process_image(input_path, target_height, target_width, pixel_size_mm)


if __name__ == '__main__':
    main()
