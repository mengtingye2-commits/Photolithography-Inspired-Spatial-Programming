"""
Process color_wavelength.csv and intensity_curve.csv to generate
a mapping from wavelength to non_translucency.
"""

import csv
import numpy as np
from scipy import interpolate


def read_csv(filepath):
    """Read CSV file and return data as dict of lists."""
    data = {}
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, value in row.items():
                if key not in data:
                    data[key] = []
                data[key].append(float(value))
    return data


def main():
    # Read the input files
    color_wavelength = read_csv('data/color_wavelength.csv')
    intensity_curve = read_csv('data/intensity_curve.csv')

    # Extract arrays
    cw_intensity = np.array(color_wavelength['intensity'])
    cw_wavelength = np.array(color_wavelength['color_wavelength'])

    ic_non_translucency = np.array(intensity_curve['non_translucency'])
    ic_intensity = np.array(intensity_curve['intensity'])

    # Create interpolation function: intensity -> wavelength
    # Using the color_wavelength data
    intensity_to_wavelength = interpolate.interp1d(
        cw_intensity, cw_wavelength,
        kind='linear', fill_value='extrapolate'
    )

    # Create interpolation function: intensity -> non_translucency
    # Using the intensity_curve data (note: need to invert since we want intensity -> non_translucency)
    intensity_to_non_translucency = interpolate.interp1d(
        ic_intensity, ic_non_translucency,
        kind='linear', fill_value='extrapolate'
    )

    # Generate wavelength -> non_translucency mapping
    # Use the wavelengths from color_wavelength.csv as our reference points
    wavelengths = cw_wavelength
    intensities = cw_intensity

    # Map each wavelength to non_translucency via intensity
    non_translucencies = intensity_to_non_translucency(intensities)

    # Write output CSV
    output_path = 'data/wavelength_to_non_translucency.csv'
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['wavelength', 'non_translucency'])
        for wl, nt in zip(wavelengths, non_translucencies):
            writer.writerow([round(wl, 2), round(nt, 4)])

    print(f"Output written to {output_path}")
    print(f"Total entries: {len(wavelengths)}")
    print(f"Wavelength range: {wavelengths.min():.2f} - {wavelengths.max():.2f} nm")
    print(f"Non-translucency range: {non_translucencies.min():.4f} - {non_translucencies.max():.4f}")


if __name__ == '__main__':
    main()
