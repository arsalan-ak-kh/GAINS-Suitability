
# mca.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.special import logsumexp
from scipy.stats import multivariate_normal


def calculate_mca(
    interpolated_data,
    trajectory_half_length_km=10.0,
    sample_spacing_km=0.5,
    search_half_width_km=5.0,
    search_step_km=1.0,
    map_error_mgal=3.0,
    gravimeter_error_mgal=3.0,
    ins_drift_nmi_per_day=0.5,
    speed_kmh=10.0,
    success_half_width_km=1.0,
    headings=(0, 45, 90, 135),
    mca_stride=5
):
    """
    Calculate Matching Capability of Areas (MCA)
    using an interpolated gravity map.

    Parameters
    ----------
    interpolated_data : pandas DataFrame
        Must contain longitude, latitude and gravity columns.

    trajectory_half_length_km : float
        Half-length of the reference trajectory.

    sample_spacing_km : float
        Distance between gravity measurements along trajectory.

    search_half_width_km : float
        Half-width of candidate search area.

    search_step_km : float
        Spacing between candidate positions.

    map_error_mgal : float
        Assumed gravity map error.

    gravimeter_error_mgal : float
        Assumed gravimeter measurement error.

    ins_drift_nmi_per_day : float
        Assumed INS drift rate in nautical miles per day.

    speed_kmh : float
        Assumed vehicle speed in km/h.

    success_half_width_km : float
        Half-width of acceptable matching-error square.

    headings : tuple
        Vehicle headings to evaluate.

    mca_stride : int
        Calculate MCA at every nth grid location.

    Returns
    -------
    mca_mean : numpy array
        Mean MCA across headings.

    mca_minimum : numpy array
        Minimum MCA across headings.

    heading_maps : dictionary
        Individual MCA arrays for each heading.
    """
    # =========================================================
    # Making sure we are working with the correct columns in the input data
    required_columns = ["longitude", "latitude", "gravity"]

    for column in required_columns:
        if column not in interpolated_data.columns:
            raise ValueError(
                f"Input data must contain a '{column}' column."
            )
    # Validate parameters
    if speed_kmh <= 0:
        raise ValueError("Vehicle speed must be greater than zero.")

    if sample_spacing_km <= 0 or search_step_km <= 0:
        raise ValueError("Sampling and search spacing must be positive.")

    if mca_stride < 1:
        raise ValueError("MCA stride must be at least 1.")

    if success_half_width_km <= 0:
        raise ValueError("Success half-width must be positive.")

    # Remove invalid measurements
    interpolated_data = interpolated_data.replace(
        [np.inf, -np.inf],
        np.nan # replace any infinite values with NaN
    ).dropna(subset=required_columns) # drop rows with NaN in any columns

    # ==========================================================
    # 2. CONVERT DATAFRAME INTO A REGULAR GRAVITY GRID
    # ==========================================================


    grid = interpolated_data.pivot( # turns back into a 2D grid with latitudes as rows and longitudes as columns
        index="latitude",
        columns="longitude",
        values="gravity"
    )

    grid = grid.sort_index().sort_index(axis=1) # sorts the grid by ASC  latitude and longitude

    lat = grid.index.to_numpy() # converts the index (latitude) into a numpy array of floats - Its now asc [ 1 2 3 4 5 6 7 8 9 10]
    lon = grid.columns.to_numpy() # converts the columns (longitude) into a numpy array of floats - Its now asc [ 1 2 3 4 5 6 7 8 9 10]

    gravity = grid.to_numpy() 

    if len(lat) < 2 or len(lon) < 2:
        raise ValueError("Gravity grid must contain at least 2 rows and columns.")

    if not np.all(np.isfinite(gravity)):
        raise ValueError("Gravity grid contains missing or invalid values.")

    # Check regular grid spacing
    if not np.allclose(np.diff(lat), np.diff(lat)[0]): # firsts generates an array to see difference between consecutive values , then checks if all the differences are equal to the first difference
        raise ValueError("Latitude coordinates are not regularly spaced.")

    if not np.allclose(np.diff(lon), np.diff(lon)[0]):
        raise ValueError("Longitude coordinates are not regularly spaced.")

    print("\nGravity grid loaded.")
    print("Grid dimensions:", gravity.shape)
    print("Longitude range:", lon.min(), "to", lon.max())
    print("Latitude range:", lat.min(), "to", lat.max())

    # ==========================================================
    # 3. CONVERT LONGITUDE AND LATITUDE INTO LOCAL DISTANCES
    # ==========================================================

    earth_radius = 6371.0

    mean_lat = np.mean(lat)

    # Approximate local Cartesian coordinates in kilometres
    x = (
        np.radians(lon)
        * earth_radius
        * np.cos(np.radians(mean_lat))
    )

    y = np.radians(lat) * earth_radius

    dx = np.mean(np.diff(x))
    dy = np.mean(np.diff(y))

    if dx <= 0 or dy <= 0:
        raise ValueError("Grid coordinates must increase.")

    print("\nGrid spacing:")
    print(f"Longitude direction: {dx:.4f} km")
    print(f"Latitude direction:  {dy:.4f} km")

    # ==========================================================
    # 4. CALCULATE GRAVITY GRADIENTS
    # ==========================================================

    # Units: mGal/km
    gradient_y, gradient_x = np.gradient(
        gravity,
        dy,
        dx
    )

    # ==========================================================
    # 5. CREATE INTERPOLATORS
    # ==========================================================

    gravity_interpolator = RegularGridInterpolator(
        (y, x),
        gravity,
        bounds_error=False,
        fill_value=np.nan
    )

    gx_interpolator = RegularGridInterpolator(
        (y, x),
        gradient_x,
        bounds_error=False,
        fill_value=np.nan
    )

    gy_interpolator = RegularGridInterpolator(
        (y, x),
        gradient_y,
        bounds_error=False,
        fill_value=np.nan
    )

    # ==========================================================
    # 6. CREATE REFERENCE TRAJECTORY
    # ==========================================================

    trajectory = np.arange(
        -trajectory_half_length_km,
        trajectory_half_length_km + sample_spacing_km / 2,
        sample_spacing_km
    )

    # ==========================================================
    # 7. CREATE CANDIDATE SEARCH POSITIONS
    # ==========================================================

    offsets = np.arange(
        -search_half_width_km,
        search_half_width_km + search_step_km / 2,
        search_step_km
    )

    offset_x, offset_y = np.meshgrid(
        offsets,
        offsets
    )

    candidate_offsets = np.column_stack((
        offset_x.ravel(),
        offset_y.ravel()
    ))

    print("\nNumber of trajectory samples:", len(trajectory))
    print("Number of candidate positions:", len(candidate_offsets))

    # ==========================================================
    # 8. CALCULATE INS POSITION UNCERTAINTY
    # ==========================================================

    # Convert nautical miles/day into kilometres/day
    drift_km_per_day = ins_drift_nmi_per_day * 1.852

    # Time elapsed from trajectory centre
    elapsed_days = (
        np.abs(trajectory)
        / speed_kmh
        / 24.0
    )

    # Accumulated INS drift uncertainty
    ins_sigma = drift_km_per_day * elapsed_days

    # Grid quantisation variance
    grid_variance_x = dx**2 / 12.0
    grid_variance_y = dy**2 / 12.0

    position_variance_x = (
        ins_sigma**2 + grid_variance_x
    )

    position_variance_y = (
        ins_sigma**2 + grid_variance_y
    )

    # ==========================================================
    # 9. FUNCTION TO CALCULATE MCA AT ONE POSITION
    # ==========================================================

    def mca_at_position(cx, cy, heading):

        # Convert heading into radians
        angle = np.radians(heading)

        # ------------------------------------------------------
        # A. Generate reference trajectory
        # ------------------------------------------------------

        ref_x = (
            cx
            + trajectory * np.cos(angle)
        )

        ref_y = (
            cy
            + trajectory * np.sin(angle)
        )

        reference_points = np.column_stack((
            ref_y,
            ref_x
        ))

        # Extract gravity along reference trajectory
        reference_gravity = gravity_interpolator(
            reference_points
        )

        # Extract spatial gravity gradients
        gx = gx_interpolator(reference_points)
        gy = gy_interpolator(reference_points)

        # Check whether reference trajectory is inside map
        if not (
            np.all(np.isfinite(reference_gravity))
            and np.all(np.isfinite(gx))
            and np.all(np.isfinite(gy))
        ):
            return np.nan

        # ------------------------------------------------------
        # B. Calculate gravity measurement uncertainty
        # ------------------------------------------------------

        sigma_z_squared = (
            map_error_mgal**2
            + gravimeter_error_mgal**2
            + gx**2 * position_variance_x
            + gy**2 * position_variance_y
        )

        sigma_z = np.sqrt(sigma_z_squared)

        # ------------------------------------------------------
        # C. Generate candidate trajectories
        # ------------------------------------------------------

        candidate_x = (
            cx
            + candidate_offsets[:, 0, None]
            + trajectory[None, :] * np.cos(angle)
        )

        candidate_y = (
            cy
            + candidate_offsets[:, 1, None]
            + trajectory[None, :] * np.sin(angle)
        )

        candidate_points = np.column_stack((
            candidate_y.ravel(),
            candidate_x.ravel()
        ))

        # Extract gravity along candidate trajectories
        candidate_gravity = gravity_interpolator(
            candidate_points
        )

        candidate_gravity = candidate_gravity.reshape(
            len(candidate_offsets),
            len(trajectory)
        )

        # ------------------------------------------------------
        # D. Remove candidates outside gravity map
        # ------------------------------------------------------

        valid_candidates = np.all(
            np.isfinite(candidate_gravity),
            axis=1
        )

        if not np.any(valid_candidates):
            return np.nan

        candidate_gravity = candidate_gravity[
            valid_candidates
        ]

        valid_offsets = candidate_offsets[
            valid_candidates
        ]

        # ------------------------------------------------------
        # E. Calculate gravity residuals
        # ------------------------------------------------------

        residuals = (
            candidate_gravity
            - reference_gravity[None, :]
        )

        # ------------------------------------------------------
        # F. Calculate candidate likelihoods
        # ------------------------------------------------------

        log_likelihood = -0.5 * np.sum(
            (residuals / sigma_z[None, :])**2,
            axis=1
        )

        # ------------------------------------------------------
        # G. Convert likelihoods into probabilities
        # ------------------------------------------------------

        probabilities = np.exp(
            log_likelihood
            - logsumexp(log_likelihood)
        )

        # ------------------------------------------------------
        # H. Calculate weighted mean position error
        # ------------------------------------------------------

        mean_offset = np.sum(
            probabilities[:, None] * valid_offsets,
            axis=0
        )

        # ------------------------------------------------------
        # I. Calculate weighted covariance matrix
        # ------------------------------------------------------

        centred_offsets = (
            valid_offsets - mean_offset
        )

        covariance = (
            centred_offsets.T
            @ (centred_offsets * probabilities[:, None])
        )

        # Make covariance symmetric
        covariance = (
            covariance + covariance.T
        ) / 2.0

        # ------------------------------------------------------
        # J. Ensure covariance is positive definite
        # ------------------------------------------------------

        eigenvalues, eigenvectors = np.linalg.eigh(
            covariance
        )

        # Minimum numerical variance
        minimum_variance = 1e-8

        # Prevent zero or negative eigenvalues
        eigenvalues = np.maximum(
            eigenvalues,
            minimum_variance
        )

        # Reconstruct covariance matrix
        covariance = (
            eigenvectors
            @ np.diag(eigenvalues)
            @ eigenvectors.T
        )

        # Ensure symmetry after reconstruction
        covariance = (
            covariance + covariance.T
        ) / 2.0

        # ------------------------------------------------------
        # K. Create bivariate normal distribution
        # ------------------------------------------------------

        distribution = multivariate_normal(
            mean=mean_offset,
            cov=covariance
        )

        # ------------------------------------------------------
        # L. Calculate probability within acceptable error
        # ------------------------------------------------------

        r = success_half_width_km

        p_upper_right = distribution.cdf([r, r])
        p_lower_right = distribution.cdf([-r, r])
        p_upper_left = distribution.cdf([r, -r])
        p_lower_left = distribution.cdf([-r, -r])

        # Probability inside square [-r,r] x [-r,r]
        mca = (
            p_upper_right
            - p_lower_right
            - p_upper_left
            + p_lower_left
        )

        return np.clip(mca, 0.0, 1.0)

    # ==========================================================
    # 10. CALCULATE MCA FOR EACH HEADING
    # ==========================================================

    heading_maps = {}

    for heading in headings:

        print(
            f"\nCalculating MCA for heading {heading} degrees..."
        )

        mca_grid = np.full(
            gravity.shape,
            np.nan
        )

        # Evaluate selected grid positions
        for i in range(0, len(y), mca_stride):

            for j in range(0, len(x), mca_stride):

                mca_grid[i, j] = mca_at_position(
                    x[j],
                    y[i],
                    heading
                )

        heading_maps[heading] = mca_grid

        # ------------------------------------------------------
        # Save directly calculated MCA values
        # ------------------------------------------------------

        direct_results = pd.DataFrame({
            "longitude": np.tile(lon, len(lat)),
            "latitude": np.repeat(lat, len(lon)),
            "MCA": mca_grid.ravel()
        })

        direct_results.to_csv(
            f"MCA_heading_{heading}.csv",
            index=False
        )

        print(
            f"Heading {heading} degrees complete."
        )

    # ==========================================================
    # 11. COMBINE MCA RESULTS ACROSS HEADINGS
    # ==========================================================

    all_maps = np.stack(
        list(heading_maps.values())
    )

    with np.errstate(invalid="ignore"):
        mca_mean = np.nanmean(
            all_maps,
            axis=0
        )

        mca_minimum = np.nanmin(
            all_maps,
            axis=0
        )

    # ==========================================================
    # 12. SAVE COMBINED MCA RESULTS
    # ==========================================================

    mean_data = pd.DataFrame({
        "longitude": np.tile(lon, len(lat)),
        "latitude": np.repeat(lat, len(lon)),
        "MCA": mca_mean.ravel()
    })

    minimum_data = pd.DataFrame({
        "longitude": np.tile(lon, len(lat)),
        "latitude": np.repeat(lat, len(lon)),
        "MCA": mca_minimum.ravel()
    })

    mean_data.to_csv(
        "MCA_mean.csv",
        index=False
    )

    minimum_data.to_csv(
        "MCA_minimum.csv",
        index=False
    )

    # ==========================================================
    # 13. INTERPOLATE MCA FOR VISUALISATION
    # ==========================================================

    X_map, Y_map = np.meshgrid(
        lon,
        lat
    )

    # Mean MCA visual interpolation
    valid_mean = np.isfinite(mca_mean)

    if np.count_nonzero(valid_mean) >= 3:

        mean_visual = griddata(
            (X_map[valid_mean], Y_map[valid_mean]),
            mca_mean[valid_mean],
            (X_map, Y_map),
            method="linear"
        )

    else:
        mean_visual = mca_mean.copy()

    # Minimum MCA visual interpolation
    valid_minimum = np.isfinite(mca_minimum)

    if np.count_nonzero(valid_minimum) >= 3:

        minimum_visual = griddata(
            (
                X_map[valid_minimum],
                Y_map[valid_minimum]
            ),
            mca_minimum[valid_minimum],
            (X_map, Y_map),
            method="linear"
        )

    else:
        minimum_visual = mca_minimum.copy()

    # ==========================================================
    # 14. PLOT COMBINED MCA MAPS
    # ==========================================================

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6)
    )

    # Mean MCA map
    mean_plot = axes[0].contourf(
        lon,
        lat,
        mean_visual,
        levels=50,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    axes[0].set_title(
        "Mean MCA Across Headings"
    )

    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")

    fig.colorbar(
        mean_plot,
        ax=axes[0],
        label="MCA"
    )

    # Minimum MCA map
    minimum_plot = axes[1].contourf(
        lon,
        lat,
        minimum_visual,
        levels=50,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    axes[1].set_title(
        "Minimum MCA Across Headings"
    )

    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")

    fig.colorbar(
        minimum_plot,
        ax=axes[1],
        label="MCA"
    )

    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 15. RETURN RESULTS TO MAIN.PY
    # ==========================================================

    return (
        mca_mean,
        mca_minimum,
        heading_maps
    )
