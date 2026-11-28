
# data_loader_bp.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tkinter import Tk, filedialog

from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def interpolate_gravity(file_path=None, grid_size=200, show_plot=True):
    """
    Load raw gravity data, train BP-Bagging and produce
    an interpolated regular gravity grid.

    Returns:
        interpolated_data: DataFrame containing longitude,
                           latitude and gravity.
        results: Dictionary containing model evaluation metrics.
    """

    # 1. Select input file if one was not supplied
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

    # 2. Load raw gravity measurements
    data = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=["longitude", "latitude", "gravity"]
    )

    data = data.dropna(subset=["longitude", "latitude", "gravity"])

    # Remove infinite values
    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    coordinates = data[["longitude", "latitude"]].to_numpy()
    gravity = data["gravity"].to_numpy()

    # 3. Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        coordinates,
        gravity,
        test_size=0.20,
        random_state=42
    )

    # 4. Scale coordinates and gravity
    X_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_scaled = X_scaler.fit_transform(X_train)
    X_test_scaled = X_scaler.transform(X_test)

    y_train_scaled = y_scaler.fit_transform(
        y_train.reshape(-1, 1)
    ).ravel()

    # 5. Create BP-Bagging model
    bp_model = BaggingRegressor(
        estimator=MLPRegressor(
            hidden_layer_sizes=(20,),
            activation="relu",
            solver="adam",
            learning_rate_init=0.1,
            max_iter=2000,
            random_state=69
        ),
        n_estimators=10,
        max_samples=0.90,
        bootstrap=True,
        random_state=78,
        n_jobs=1
    )

    # 6. Train model
    bp_model.fit(X_train_scaled, y_train_scaled)

    # 7. Evaluate model
    predictions = y_scaler.inverse_transform(
        bp_model.predict(X_test_scaled).reshape(-1, 1)
    ).ravel()

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results = {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }

    print("\nBP-Bagging Results")
    print(f"RMSE: {rmse:.4f} mGal")
    print(f"MAE:  {mae:.4f} mGal")
    print(f"R2:   {r2:.6f}")

    # 8. Retrain using ALL available measurements
    X_scaler.fit(coordinates)

    y_scaler.fit(gravity.reshape(-1, 1))

    X_all_scaled = X_scaler.transform(coordinates)

    y_all_scaled = y_scaler.transform(
        gravity.reshape(-1, 1)
    ).ravel()

    bp_model.fit(X_all_scaled, y_all_scaled)

    # 9. Create interpolation grid
    grid_long = np.linspace(
        coordinates[:, 0].min(),
        coordinates[:, 0].max(),
        grid_size
    )

    grid_lat = np.linspace(
        coordinates[:, 1].min(),
        coordinates[:, 1].max(),
        grid_size
    )

    X_grid, Y_grid = np.meshgrid(grid_long, grid_lat)

    grid_points = np.column_stack((
        X_grid.ravel(),
        Y_grid.ravel()
    ))

    grid_points_scaled = X_scaler.transform(grid_points)

    # 10. Predict gravity across the grid
    grid_gravity = y_scaler.inverse_transform(
        bp_model.predict(grid_points_scaled).reshape(-1, 1)
    ).ravel()

    grid_gravity = grid_gravity.reshape(X_grid.shape)

    # 11. Convert grid into a DataFrame
    interpolated_data = pd.DataFrame({
        "longitude": X_grid.ravel(),
        "latitude": Y_grid.ravel(),
        "gravity": grid_gravity.ravel()
    })

    # 12. Save interpolated grid
    interpolated_data.to_csv(
        "interpolated_gravity_map.csv",
        index=False
    )

    # 13. Plot interpolated gravity map
    if show_plot:

        plt.figure(figsize=(10, 7))

        plot = plt.contourf(
            X_grid,
            Y_grid,
            grid_gravity,
            levels=100,
            cmap="seismic"
        )

        plt.colorbar(plot, label="Gravity anomaly (mGal)")

        plt.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=gravity,
            cmap="seismic",
            s=5
        )

        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.title("BP-Bagging Gravity Anomaly Map")

        plt.tight_layout()
        plt.show()

    return interpolated_data, results
