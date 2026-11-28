# Import NumPy for numerical operations and handling arrays
import numpy as np

# Import Pandas for loading and processing the gravity data
import pandas as pd

# Import Matplotlib for creating graphs and visualising the gravity data
import matplotlib.pyplot as plt

# Import Matplotlib's Colorizer module to share colour settings between plots
import matplotlib.colorizer as mcolorizer

# Import Matplotlib's colours module to create a shared normalisation object
import matplotlib.colors as mcolors

# Import MLPRegressor, which creates the neural network used in BP-Bagging
from sklearn.neural_network import MLPRegressor

# Import BaggingRegressor, which combines multiple neural networks into an ensemble
from sklearn.ensemble import BaggingRegressor

# Import StandardScaler to standardise the input coordinates and gravity values
from sklearn.preprocessing import StandardScaler

# Import train_test_split to divide the dataset into training and testing data
from sklearn.model_selection import train_test_split

# Import metrics to assess how accurately the model predicts gravity values
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ---------------------------------------------------------
# 1. LOAD GRAVITY DATA
# ---------------------------------------------------------

# Read the gravity data from Data2.txt
data = pd.read_csv(
    "Data2.txt",                 # Name of the file containing the gravity measurements
    sep=r"\s+",                   # Separate columns using one or more spaces or tabs
    header=None,                  # Tell Pandas that the file does not contain column headings
    names=["longitude", "latitude", "gravity"]  # Assign names to the three columns
)

# Remove rows containing missing values
data = data.dropna()

# Extract longitude and latitude as the input coordinates for the neural network
coordinates = data[["longitude", "latitude"]].to_numpy()

# Extract gravity anomaly as the output value the neural network must learn to predict
gravity = data["gravity"].to_numpy()


# ---------------------------------------------------------
# 2. SPLIT DATA INTO TRAINING AND TESTING SETS
# ---------------------------------------------------------

# Split the coordinates and gravity measurements into training and testing datasets
Co_ords_train, Co_ords_test, Grav_train, Grav_test = train_test_split(
    coordinates,                   # Input features: longitude and latitude
    gravity,                       # Target values: gravity anomaly
    test_size=0.20,                 # Reserve 20% of measurements for testing
    random_state=42                 # Keep the split consistent every time the code runs
)


# ---------------------------------------------------------
# 3. SCALE THE DATA
# ---------------------------------------------------------

# Create a scaler for the longitude and latitude coordinates
X_scaler = StandardScaler()

# Create a separate scaler for the gravity anomaly values
y_scaler = StandardScaler()

# Calculate the mean and standard deviation of the training coordinates and standardise them
Co_ords_train_scaled = X_scaler.fit_transform(Co_ords_train)

# Apply the same coordinate scaling to the testing coordinates
Co_ords_test_scaled = X_scaler.transform(Co_ords_test)

# Reshape the training gravity values into a two-dimensional array, standardise them,
# and convert them back into a one-dimensional array
Grav_train_scaled = y_scaler.fit_transform(
    Grav_train.reshape(-1, 1)
).ravel()


# ---------------------------------------------------------
# 4. CREATE BP-BAGGING MODEL
# ---------------------------------------------------------

# Create a BaggingRegressor containing multiple neural networks
bp_model = BaggingRegressor(

    # Define the individual neural network used as the base estimator
    estimator=MLPRegressor(

        hidden_layer_sizes=(20,),   # Create one hidden layer containing 20 neurons

        activation="relu",          # Use the ReLU activation function in the hidden layer

        solver="adam",              # Use the Adam optimisation algorithm to update network weights

        learning_rate_init=0.1,     # Set the initial learning rate used during training

        max_iter=2000,              # Allow up to 2000 training iterations for each neural network

        random_state=69             # Make the neural network initialisation reproducible
    ),

    n_estimators=10,                # Train 10 separate neural networks

    max_samples=0.90,               # Select 90% of the training dataset for each neural network

    bootstrap=True,                 # Sample the training data with replacement

    random_state=78                 # Make the bootstrap sampling reproducible
)


# ---------------------------------------------------------
# 5. TRAIN THE MODEL
# ---------------------------------------------------------

# Train the 10 neural networks using the scaled training coordinates and gravity values
bp_model.fit(Co_ords_train_scaled, Grav_train_scaled)


# ---------------------------------------------------------
# 6. EVALUATE THE MODEL
# ---------------------------------------------------------

# Use the trained ensemble to predict gravity values for the testing coordinates
# The predictions are initially in standardised gravity units
predictions_scaled = bp_model.predict(Co_ords_test_scaled)

# Convert the standardised predictions back into the original gravity units (mGal)
predictions = y_scaler.inverse_transform(
    predictions_scaled.reshape(-1, 1)
).ravel()

# Calculate RMSE, which measures the typical size of prediction errors
rmse = np.sqrt(mean_squared_error(Grav_test, predictions))

# Calculate MAE, which measures the average absolute prediction error
mae = mean_absolute_error(Grav_test, predictions)

# Calculate R-squared, which measures how well the model explains variation in gravity
r2 = r2_score(Grav_test, predictions)

# Print a heading for the evaluation results
print("BP-Bagging Results")

# Print the root mean squared error in mGal
print("RMSE:", rmse, "mGal")

# Print the mean absolute error in mGal
print("MAE:", mae, "mGal")

# Print the R-squared value
print("R2:", r2)


# ---------------------------------------------------------
# 7. RETRAIN USING ALL AVAILABLE MEASUREMENTS
# ---------------------------------------------------------

# Fit the coordinate scaler using every available coordinate
X_all = X_scaler.fit_transform(coordinates)

# Fit the gravity scaler using every available gravity measurement
# Reshape the gravity array before scaling and flatten it afterwards
y_all = y_scaler.fit_transform(
    gravity.reshape(-1, 1)
).ravel()

# Retrain the BP-Bagging model using all available measurements
# This allows the final interpolation map to use the entire dataset
bp_model.fit(X_all, y_all)


# ---------------------------------------------------------
# 8. CREATE INTERPOLATION GRID
# ---------------------------------------------------------

# Generate 200 evenly spaced longitude values across the dataset
grid_long = np.linspace(
    coordinates[:, 0].min(),        # Minimum longitude in the dataset
    coordinates[:, 0].max(),        # Maximum longitude in the dataset
    200                             # Number of longitude positions
)

# Generate 200 evenly spaced latitude values across the dataset
grid_lat = np.linspace(
    coordinates[:, 1].min(),        # Minimum latitude in the dataset
    coordinates[:, 1].max(),        # Maximum latitude in the dataset
    200                             # Number of latitude positions
)

# Create a two-dimensional grid from the longitude and latitude values
X_grid, Y_grid = np.meshgrid(grid_long, grid_lat)

# Combine the longitude and latitude grid coordinates into pairs
# ravel() converts each two-dimensional grid into a one-dimensional array
grid_points = np.column_stack(
    (X_grid.ravel(), Y_grid.ravel())
)

# Standardise the grid coordinates using the coordinate scaler
# This ensures the grid uses the same scaling as the neural network training data
grid_points_scaled = X_scaler.transform(grid_points)


# ---------------------------------------------------------
# 9. PREDICT GRAVITY ACROSS THE GRID
# ---------------------------------------------------------

# Predict gravity values at every grid coordinate using the trained BP-Bagging model
# Convert the predictions back into the original gravity units (mGal)
grid_gravity = y_scaler.inverse_transform(
    bp_model.predict(grid_points_scaled).reshape(-1, 1)
).ravel()

# Reshape the predicted gravity values back into a two-dimensional grid
# This allows Matplotlib to plot the predicted values geographically
grid_gravity = grid_gravity.reshape(X_grid.shape)


# ---------------------------------------------------------
# 10. CREATE A SHARED COLOUR SCALE
# ---------------------------------------------------------

# Set the minimum colour scale value using the minimum measured gravity anomaly
vmin = gravity.min()

# Set the maximum colour scale value using the maximum measured gravity anomaly
vmax = gravity.max()

# Create a normalisation object that maps gravity values onto the same colour range
# Both plots will use this exact same normalisation
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

# Create a Colorizer that combines the normalisation and the seismic colour map
# This ensures both graphs use identical data-to-colour mapping
colorizer = mcolorizer.Colorizer(
    norm=norm,                      # Use the shared gravity normalisation
    cmap="seismic"                  # Use blue-white-red colouring
)


# ---------------------------------------------------------
# 11. PLOT BOTH GRAPHS SIDE BY SIDE
# ---------------------------------------------------------

# Create a figure containing two graphs arranged in one row and two columns
# figsize controls the overall width and height of the figure
fig, ax = plt.subplots(1, 2, figsize=(16,7))

# Add an overall title above both graphs
fig.suptitle("Comparison of Original and BP-Bagging Gravity Data")


# ---------------------------------------------------------
# GRAPH 1: ORIGINAL GRAVITY MEASUREMENTS
# ---------------------------------------------------------

# Plot the original measured gravity values as individual points
# No interpolation is performed in this graph
plot1 = ax[0].scatter(
    coordinates[:, 0],              # Longitude coordinates for the horizontal axis
    coordinates[:, 1],              # Latitude coordinates for the vertical axis
    c=gravity,                      # Use gravity anomaly to determine each point's colour
    colorizer=colorizer,             # Apply the shared colour mapping
    s=5                             # Set the size of each measurement point
)

# Label the horizontal axis
ax[0].set_xlabel("Longitude")

# Label the vertical axis
ax[0].set_ylabel("Latitude")

# Give the first graph a title
ax[0].set_title("Original Gravity Measurements")


# ---------------------------------------------------------
# GRAPH 2: BP-BAGGING INTERPOLATED GRAVITY MAP
# ---------------------------------------------------------

# Plot the predicted gravity values across the entire interpolation grid
# contourf creates a continuous-looking colour map from the predicted grid values
plot2 = ax[1].contourf(
    X_grid,                         # Longitude coordinates of the interpolation grid
    Y_grid,                         # Latitude coordinates of the interpolation grid
    grid_gravity,                   # Predicted gravity values at each grid position
    levels=100,                     # Divide the gravity range into 100 colour levels
    colorizer=colorizer              # Apply the same colour mapping as the first graph
)

# Overlay the original measured gravity points on top of the interpolated map
# This helps show where the original measurements were taken
ax[1].scatter(
    coordinates[:, 0],              # Original longitude measurements
    coordinates[:, 1],              # Original latitude measurements
    c=gravity,                      # Colour the points using their measured gravity values
    colorizer=colorizer,             # Use the same colour mapping as both graphs
    s=5                             # Set the size of the measurement points
)

# Label the horizontal axis
ax[1].set_xlabel("Longitude")

# Label the vertical axis
ax[1].set_ylabel("Latitude")

# Give the second graph a title
ax[1].set_title("BP-Bagging Interpolated Gravity Map")


# ---------------------------------------------------------
# 12. ADD ONE SHARED COLOUR BAR
# ---------------------------------------------------------

# Create one colour bar representing the gravity values in both graphs
# plot1 is used as the colour bar reference because it uses the shared Colorizer
#fig.colorbar(
#    plot2,                          # Use the first plot as the colour bar reference
#    ax=ax,                           # Associate the colour bar with both graphs
#    orientation="vertical",        # Place the colour bar vertically
#    label="Gravity Anomaly (mGal)",  # Label the colour bar with the gravity units
#    fraction=0.1,                     # Control the relative size of the colour bar
#    pad = 0.5
#)

# Automatically adjust spacing to prevent graph labels and titles overlapping
plt.tight_layout()

# Display the completed figure
plt.show()