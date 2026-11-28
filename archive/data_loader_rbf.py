# Task : Data Loader for Gravity Anomaly Data using RBF Interpolation
# Origin  : Arsalan


# Libaries needed
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
import matplotlib.pyplot as plt

# Read the three Long,Lat,Grav columns
Grav_anomaly_data = pd.read_csv("Data2.txt", sep=r"\s+", header=None, names=["longitude", "latitude", "gravity_anomaly"])
# Remove NaN values
Grav_anomaly_data = Grav_anomaly_data.dropna()
# Extract Coordinates and Gravity Anomaly values
lat = Grav_anomaly_data["latitude"].to_numpy()
long = Grav_anomaly_data["longitude"].to_numpy()
gravity_anomaly_values = Grav_anomaly_data["gravity_anomaly"].to_numpy()

measurement_points = np.column_stack((long, lat)) #pairs up the lat , long 

#Generate a grid for interpolation

grid_resolution = 200  # Define the resolution of the griD

Grid_lat = np.linspace(lat.min(), lat.max(), grid_resolution) # Generate 200 evenly spaced latitude points
Grid_long = np.linspace(long.min(), long.max(), grid_resolution) # Generate 200 evenly spaced longitude points

Grid_long, Grid_lat = np.meshgrid(Grid_long, Grid_lat) # Generates a mesh grid from the latitude and longitude points (so that we can evaluate the interpolated values at each grid point)

Grid_points = np.column_stack((Grid_long.ravel(), Grid_lat.ravel()))  # Create a grid of points for interpolation

# Create the RBF interpolation model ( Ref N. Mao et al., "Marine Gravity Anomaly From Satellite Altimetry: Interpolation and Matching Navigation," in IEEE Transactions on Geoscience and Remote Sensing, vol. 61, pp. 1-19, 2023, Art no. 5918919, doi: 10.1109/TGRS.2023.3317395.
# Based on the RBF interpolation method, we can create a model to interpolate the gravity anomaly data onto the grid points. This will allow us to estimate gravity anomaly values at locations where we do not have direct measurements.

rbf_interpolator = RBFInterpolator(measurement_points, gravity_anomaly_values, kernel="cubic", smoothing=0)

# Finally, we can use the RBF interpolation model to predict gravity anomaly values at the grid points. This will give us a smooth representation of the gravity anomaly field over the area of interest.

Grid_gravity_anomaly = rbf_interpolator(Grid_points)

Grid_gravity_anomaly = Grid_gravity_anomaly.reshape(Grid_lat.shape) #Shape the interpolated gravity anomaly values to match the grid shape

# Plot for visulaisation 

plt.figure(figsize=(10, 7))
plt.pcolormesh(Grid_long, Grid_lat, Grid_gravity_anomaly, shading='auto', cmap='seismic')
plt.scatter(long, lat, c=gravity_anomaly_values, edgecolor='none',  cmap="seismic", s=15)
plt.colorbar(label='Gravity Anomaly (mGal)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Gravity Anomaly Interpolation using RBF')
plt.tight_layout()
plt.show()
#print("this run is done")


#
