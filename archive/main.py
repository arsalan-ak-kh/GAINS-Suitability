
# main.py

from data_loader_bilinear import interpolate_gravity
from archive.mca_old_version2 import calculate_mca
import os
import pandas as pd

def main():

    if "interpolated_gravity_map.csv" in os.listdir():
        print("Found existing interpolated gravity map. Skipping interpolation.")
        interpolated_data = pd.read_csv("interpolated_gravity_map.csv")
    else:
        print("Starting gravity interpolation...")
        interpolated_data, interpolator = interpolate_gravity(
            grid_size=200,
            show_plot=True
        )

    print("\nInterpolation complete.")
    print("Number of interpolated points:", len(interpolated_data))

    # interpolated data is currently a DataFrame with columns: longitude, latitude, gravity

    # 2. Pass interpolated gravity grid into MCA
    print("\nStarting MCA calculation...")

    mca_mean, mca_minimum, heading_maps = calculate_mca(
        interpolated_data=interpolated_data,
        interpolator = interpolator,  # Pass the interpolator to the MCA function

        # MCA parameters
        trajectory_half_length_km=10.0,
        sample_spacing_km=0.5,

        search_half_width_km=5.0,
        search_step_km=1.0,

        map_error_mgal=3.0,
        gravimeter_error_mgal=3.0,

        ins_drift_nmi_per_day=0.5,
        speed_kmh=10.0,  # Replace with your assumed vehicle speed

        success_half_width_km=1.0,

        headings=(0, 45, 90, 135),

        # Start with a larger stride to reduce computation
        mca_stride=5
    )

    print("\nMCA calculation complete.")

    print("Saved:")
    print("- interpolated_gravity_map.csv")
    print("- MCA_mean.csv")
    print("- MCA_minimum.csv")
    print("- Individual heading MCA CSV files")


if __name__ == "__main__":
    main()
