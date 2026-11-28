# Task: Compare Gravity Anomaly Interpolation Methods
# Origin: Arsalan

# Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import RBFInterpolator

from sklearn.ensemble import BaggingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. Load the gravity anomaly data
# --------------------------------------------------

# read in the data and assign the dataframe columns
Grav_anomaly_data = pd.read_csv("Data1.txt",sep=r"\s+",header=None,names=["longitude", "latitude", "gravity_anomaly"])

# Remove missing values
Grav_anomaly_data = Grav_anomaly_data.dropna(subset=["longitude", "latitude", "gravity_anomaly"])

# Extract coordinates and gravity values
lat = Grav_anomaly_data["latitude"].to_numpy()
long = Grav_anomaly_data["longitude"].to_numpy()
gravity_anomaly_values = Grav_anomaly_data["gravity_anomaly"].to_numpy()

# Original measurement coordinates: [longitude, latitude]
measurement_points = np.column_stack((long, lat))


# --------------------------------------------------
# 2. Generate the interpolation grid
# --------------------------------------------------

grid_resolution = 200

Grid_lat = np.linspace(lat.min(), lat.max(), grid_resolution)

Grid_long = np.linspace(long.min(), long.max(), grid_resolution)

Grid_long, Grid_lat = np.meshgrid(Grid_long, Grid_lat)

Grid_points = np.column_stack((Grid_long.ravel(),Grid_lat.ravel()))


# --------------------------------------------------
# 3. Method 1: Cubic RBF
# --------------------------------------------------

cubic_rbf = RBFInterpolator(
    measurement_points,
    gravity_anomaly_values,
    kernel="cubic",
    smoothing=0
)
Grid_gravity_cubic = cubic_rbf(Grid_points).reshape(Grid_lat.shape)


# --------------------------------------------------
# 4. Method 2: Thin-plate spline RBF
# --------------------------------------------------

thin_plate_rbf = RBFInterpolator(measurement_points,gravity_anomaly_values,kernel="thin_plate_spline",smoothing=0)

Grid_gravity_thin_plate = thin_plate_rbf(Grid_points).reshape(Grid_lat.shape)


# --------------------------------------------------
# 5. Method 3: BP-Bagging approximation
# --------------------------------------------------

# Scale the input coordinates
coordinate_scaler = StandardScaler()

scaled_measurement_points = coordinate_scaler.fit_transform(measurement_points)

scaled_grid_points = coordinate_scaler.transform(Grid_points)


# Scale gravity anomaly values
gravity_scaler = StandardScaler()

scaled_gravity = gravity_scaler.fit_transform(gravity_anomaly_values.reshape(-1, 1)).ravel()


# Neural network trained using backpropagation
neural_network = MLPRegressor(
    hidden_layer_sizes=(64, 64), # two layers with 64 neurons each (i.e you throw in lat,long -> layer 1 -> layer 2 -> output gravity anomaly)
    activation="relu",
    solver="adam",
    max_iter=1000,
    early_stopping=True,
    random_state=69
)


# Bagging ensemble of neural networks
bp_bagging = BaggingRegressor( #trains multiple neural networks on different subsets of the data and averages their predictions to improve generalisation and reduce overfitting
    estimator=neural_network, 
    n_estimators=20, # requests 20 neural networks to be trained on different subsets of the data
    max_samples=0.8, # defines the fraction of the training data to be used for each neural network (80% of the training data will be used for each neural network)
    bootstrap=True, # indicates that the subsets of the training data for each neural network will be sampled with replacement (i.e. some data points may be repeated in the subsets) - this helps to create diversity among the neural networks in the ensemble
    random_state=78, # ensures that the random sampling of the training data is reproducible (i.e. the same subsets of the training data will be used each time the code is run) . I just randomally picked a number 78
    n_jobs=-1 # use all available CPU cores to train the neural networks in parallel
)

# Train the ensemble
bp_bagging.fit(
    scaled_measurement_points,
    scaled_gravity
)

# Used the trained ensemble to predict gravity at grid locations
Grid_gravity_bp_scaled = bp_bagging.predict(
    scaled_grid_points
)

# Convert predictions back to the original gravity units
Grid_gravity_bp = gravity_scaler.inverse_transform(
    Grid_gravity_bp_scaled.reshape(-1, 1)
).ravel()

Grid_gravity_bp = Grid_gravity_bp.reshape(
    Grid_lat.shape
)


# --------------------------------------------------
# 6. Plot all three methods
# --------------------------------------------------

# Use common colour limits to make the maps comparable
all_predictions = np.concatenate([
    Grid_gravity_cubic.ravel(),
    Grid_gravity_thin_plate.ravel(),
    Grid_gravity_bp.ravel()
])

vmin = np.nanmin(all_predictions) # find the lowest value in the three methods and set it as the minimum value for the colour scale
vmax = np.nanmax(all_predictions)

fig, axes = plt.subplots( # make 3 subplots in a single row with shared x and y axes
    1, 3,
    figsize=(20, 6), # set the figure size
    sharex=True,
    sharey=True
)

# Cubic RBF
plot1 = axes[0].pcolormesh( #first panel - plotting the cubic RBF interpolation results
    Grid_long,
    Grid_lat,
    Grid_gravity_cubic,
    shading="auto",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax
)

axes[0].set_title("Cubic RBF")

# Thin-plate spline RBF
axes[1].pcolormesh(
    Grid_long,
    Grid_lat,
    Grid_gravity_thin_plate,
    shading="auto",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax
)

axes[1].set_title("Thin-plate spline RBF")

# BP-Bagging
axes[2].pcolormesh(
    Grid_long,
    Grid_lat,
    Grid_gravity_bp,
    shading="auto",
    cmap="viridis",
    vmin=vmin,
    vmax=vmax
)

axes[2].set_title("BP-Bagging Neural Network")

# Label the axes
for ax in axes:
    ax.set_xlabel("Longitude")

axes[0].set_ylabel("Latitude")

# Shared colour bar
fig.colorbar(plot1,ax=axes,label="Gravity Anomaly (mGal)",shrink=0.85,pad=1,location="left")

fig.suptitle(
    "Comparison of Gravity Anomaly Interpolation Methods",
    fontsize=15
)

fig.tight_layout(rect=[0, 0, 0.93, 0.93])
plt.show()

print("All three interpolation methods have finished.")