
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tkinter import Tk, filedialog
from scipy.interpolate import RegularGridInterpolator


def interpolate_gravity(file_path=None, grid_size=200, show_plot=True):

    """
    Load raw gravity data and use bilinear interpolation
    to produce an interpolated regular gravity grid.
    """

    # 1. Select input file
    if file_path is None:

        root = Tk()
        root.withdraw()

        file_path = filedialog.askopenfilename(
            title="Select the Gravity file",
            filetypes=[("Text files", "*.txt")]
        )

        root.destroy()

        if not file_path:
            raise ValueError("No gravity file selected.")

    # 2. data is read in as a DataFrame with columns: longitude, latitude, gravity 
    data = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=["longitude", "latitude", "gravity"]
    )

    # Remove rows with missing values or infinite values in any of the columns
    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    # 3. Arrange gravity data into a 2D grid ( i.e Lat/Long grid )
    grid = data.pivot_table(
        index="latitude",
        columns="longitude",
        values="gravity",
        aggfunc="mean"
    )

    grid = grid.sort_index().sort_index(axis=1)

    latitudes = grid.index.to_numpy()
    longitudes = grid.columns.to_numpy()
    gravity_values = grid.to_numpy()

    # Check original grid
    if np.isnan(gravity_values).any():
        raise ValueError("Original gravity grid contains missing values.")

    # 4. Create a regular interpolation grid
    lon_min, lon_max = longitudes.min(), longitudes.max()
    lat_min, lat_max = latitudes.min(), latitudes.max()

    lon_grid = np.linspace(lon_min, lon_max, grid_size)
    lat_grid = np.linspace(lat_min, lat_max, grid_size)

    mesh_lon, mesh_lat = np.meshgrid(lon_grid, lat_grid) # takes in 2 1D arrays and returns 2D arrays for the grid coordinates
    # 1D = [1 2 3],
    # 2D = [[1 1 1],
    #       [2 2 2], ... etc 

    # 5. Perform bilinear interpolation
    interpolator = RegularGridInterpolator(
        (latitudes, longitudes), # co-ordinates of the original grid
        gravity_values, # gravity values at the original grid points
        method="linear", #  interpolation method: 'linear' for bilinear interpolation
        bounds_error=False, 
        fill_value=np.nan # The value to use for points outside of the interpolation domain. If None, values outside the domain are extrapolated.
    )

    points = np.column_stack([ # creates a 2D array of points for interpolation
        mesh_lat.ravel(),
        mesh_lon.ravel()
    ])

    interpolated_data = interpolator(points).reshape(
        grid_size, grid_size
    ) # Reshape the interpolated data back into a NumPY 2D grid ( currently 1d array )

    # 6. Plot interpolated gravity map
    if show_plot:

        plt.figure(figsize=(10, 7))

        plot = plt.contourf(
            mesh_lon,
            mesh_lat,
            interpolated_data,
            levels=100,
            cmap="seismic"
        )

        plt.colorbar(
            plot,
            label="Gravity anomaly (mGal)"
        )

        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.title("Bilinear Interpolated Gravity Map")

        plt.tight_layout()
        plt.show()

        interpolated_data = pd.DataFrame({
            "longitude": mesh_lon.ravel(),  # turns the 2D arrays into 1D arrays i.e 1 1 1 2 2 2 
            "latitude": mesh_lat.ravel(),
            "gravity": interpolated_data.ravel() # turns the grid back down into a 1D array 
        })
        interpolated_data.to_csv( #use this for ref for MCA 
            "interpolated_gravity_map.csv",
            index=False
        )

    return interpolated_data, interpolator
