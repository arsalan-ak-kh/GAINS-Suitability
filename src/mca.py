
"""MCA functions for calculating minimum cost paths."""

# solution by arsalan , calculates for one position 

import math
from geographiclib.geodesic import Geodesic
import numpy as np
import pandas as pd

from scipy.integrate import dblquad # integrate over double integral 

def calculate_mca(
    interpolator,
    headings,
    true_lat,
    true_long
):
    """
    Calculate the Minimum Cost Analysis (MCA) for a given interpolated gravity grid.

    Parameters:
        
        interpolator (RegularGridInterpolator): Interpolator object trained for the selected gravity data.
        headings (tuple): Tuple of headings to consider for MCA calculation.

    """

    # algorithm 1 implementation

    # parameters:
    trajectory_half_length_km = 10.0  # investigate how this impacts the algorithm !!! , l 
    sample_spacing_km = 2.0  # how far apart the samples are taken along the trajectory.
    # Take into consideration the resolution prior to interpolation.
    # If the resolution is 1km then the sample spacing should be 1km or greater.

    candidate_spacing_km = .5  # spacing between candidate starting positions.

    # ---- Start point of algorithm 1
    #true_lat = 28.0
    #true_long = 141.75
    # ---

    map_error_mgal = 3.0  # map error in mGal. Error associated with the gravity map used for interpolation.
    gravimeter_error_mgal = 3.0  # gravimeter error in mGal.
    position_related_error = 3.0  # position-related gravity error due to INS drift rate and DGM resolution.
    # This is the gravity error associated with uncertainty in the gravimeter's position.


    ins_uncertainty = 3.0  # Units = KM. Position uncertainty Gaussian error model.
    # Evolve to drift_rate * down_sampling time.

    # Define the search area and trajectory based on the provided parameters.

    search_area_radius = ins_uncertainty * 3  # Table 1: MCA search area radius = 3 * INS uncertainty.  IT IS ALSO m

    # Generate the candidates position within the searching Area M 
    candidate_centres = generate_candidate_centres(
        true_lat,
        true_long,
        search_area_radius,
        candidate_spacing_km
    )

        # Theoretical number of candidate centres in a square search grid: (2m + 1)^2 = N 
    number_of_trajectory_candidates_theoretical = (2 * search_area_radius + 1)**2

    #print(
    #    f"Theoretical number of candidate centres: "
    #    f"{number_of_trajectory_candidates_theoretical}"
    #)

    # Actual number of candidate centres within the circular search area.
    number_of_trajectory_candidates = len(candidate_centres)

    #print(
    #    f"Actual number of candidate centres: "
    #    f"{number_of_trajectory_candidates}"
    #)

    # Generate the distances at which gravity measurements are taken along each trajectory.
    trajectory_length_km = trajectory_half_length_km * 2 # L 

    sample_distances = np.arange(
        0,
        trajectory_length_km + sample_spacing_km * 0.5,
        sample_spacing_km
    )

    Num_of_samples_along_trajectory = len(sample_distances)  # L = 2l + 1 in the paper.

    # Calculate the standard deviation of the total error (Equation 10).
    sigma_theta = np.sqrt(
        map_error_mgal**2
        + gravimeter_error_mgal**2
        + position_related_error**2
    )

    # Generate repeatable random measurement errors.
    rng = np.random.default_rng()
    # Assume the same error at every sample point for this simplified implementation.
    sigma = np.full(Num_of_samples_along_trajectory, sigma_theta)

    # Covariance matrix: diagonal entries are variances (standard deviation squared).
    covariance_matrix = np.diag(sigma**2)

    # Calculate the determinant and inverse of the covariance matrix.
    determinant_covariance_matrix = np.linalg.det(covariance_matrix)

    if determinant_covariance_matrix <= 0:
        raise ValueError("Covariance matrix must have a positive determinant.")

    inverse_covariance_matrix = np.linalg.inv(covariance_matrix)

    # ---- Start of trajectory matching for each heading ----

    results = {}

    for heading in headings:

        #---------------
        # Step 2 of algorithm 1 
        #---------------
        # Generate the reference (true) trajectory.
        reference_trajectory = generate_trajectory(
            start_lat=true_lat,
            start_lon=true_long,
            heading=heading,
            trajectory_length_km=trajectory_length_km,
            sample_spacing_km=sample_spacing_km
        )

        # Obtain the reference gravity sequence from the interpolator.
        # Obtain the reference gravity sequence from the interpolator.
        reference_gravity = np.asarray(
            interpolator(reference_trajectory)
        ).reshape(-1)

        # Add Gaussian measurement error to the reference gravity sequence.
        #reference_gravity_noise = rng.normal(
        #    loc=0,
        #    scale=sigma_theta,
        #    size=Num_of_samples_along_trajectory
        #)
        reference_gravity_noise =(2*sigma_theta)
        reference_gravity = reference_gravity + reference_gravity_noise # equation 17 

        # Check that the interpolator returned the expected number of samples.
        if len(reference_gravity) != Num_of_samples_along_trajectory:
            raise ValueError("Reference gravity sequence has an incorrect length.")

        if not np.all(np.isfinite(reference_gravity)):
            raise ValueError("Reference gravity contains NaN or infinite values.")

        candidate_trajectories = []

        # Generate candidate trajectories for this heading.
        for candidate_lat, candidate_lon in candidate_centres:

            trajectory = generate_trajectory(
                start_lat=candidate_lat,
                start_lon=candidate_lon,
                heading=heading,
                trajectory_length_km=trajectory_length_km,
                sample_spacing_km=sample_spacing_km
            )

            candidate_trajectories.append({
                "start": (candidate_lat, candidate_lon),
                "heading": heading,
                "trajectory": trajectory
            })

        # Gravity interpolator provides a predicted gravity sequence for each candidate trajectory.
        # Calculate the residual function based on the difference between predicted and reference gravity values.

        for candidate in candidate_trajectories:

            trajectory = candidate["trajectory"]

            gravity_values = np.asarray(
                interpolator(trajectory)
            ).reshape(-1)

            if len(gravity_values) != Num_of_samples_along_trajectory:
                raise ValueError("Candidate gravity sequence has an incorrect length.")

            if not np.all(np.isfinite(gravity_values)):
                raise ValueError(
                    "Candidate gravity contains NaN or infinite values. "
                    "Check the interpolator's geographic bounds."
                )

            candidate["gravity_values"] = gravity_values

            # Residual is a vector of differences between corresponding gravity samples.
            candidate["residual"] = reference_gravity - gravity_values # y - f(x) equation 12

        # ---- Calculate the likelihood of each candidate trajectory ----

        for candidate in candidate_trajectories:

            residual = candidate["residual"]

            # e_k^T * inverse(covariance_matrix) * e_k
            # Convert the residual into a column vector so that the matrix multiplication
            # follows the equation directly.

            residual_column = residual.reshape(-1, 1)
            residual_transpose = residual_column.T

            exponent = (
                residual_transpose
                @ inverse_covariance_matrix
                @ residual_column
            ).item()
            
            exponent = exponent * -0.5

            denominator = (((2 * np.pi)**(Num_of_samples_along_trajectory / 2))* np.sqrt(determinant_covariance_matrix))

            # Proability of residual (Equation 13).
            if denominator == 0:
                print("denominator is 0 ")

            probability_residual = ((1 / denominator) * np.exp(exponent))

            candidate["probability_residual"] = probability_residual

    

        # Calculate the sum of all candidate likelihoods.
        total_probability = sum(
            candidate["probability_residual"]
            for candidate in candidate_trajectories
        )

        if total_probability <= 0 or not np.isfinite(total_probability):
            raise ValueError("Total candidate probability is zero or invalid.")

        # Calculate W (Equation 18).
        W = np.zeros(number_of_trajectory_candidates)

        # Step 3 in algorithm 1 
        for k in range(number_of_trajectory_candidates): # should be the same as N = ( 2m + 1 ) ^ 2 

            candidate = candidate_trajectories[k]

            candidate["matrix W"] = (
                candidate["probability_residual"] / total_probability
            )

            W[k] = candidate["matrix W"] # tells you if the matcher picks this candidate position , how likely the error is 

        # ------- calculate error expecations and covariance ( Equaiton 19)
        # Diagnose probability concentration.
        max_W = np.max(W)

        effective_candidates = 1.0 / np.sum(W**2)


        print(f"Maximum candidate probability: {max_W:.6f}")
        print(f"Effective number of candidates: {effective_candidates:.2f}")
        # carry on from equation 19a 



        # Calculate the position error of each candidate relative to the true position.
        position_errors = []

        for candidate in candidate_trajectories:

            candidate_lat, candidate_lon = candidate["start"] # candidate position with search area M 

            position_difference = Geodesic.WGS84.Inverse( # difference in position between candidate position and true position 
                true_lat,
                true_long,
                candidate_lat,
                candidate_lon
            )

            distance_km = position_difference["s12"] / 1000 # s12 is the distance between candidate - true in metres 
            bearing_rad = math.radians(position_difference["azi1"])

            # Calculate east/west and north/south position errors.
            u = distance_km * math.sin(bearing_rad)  # longitude direction error from true position 
            v = distance_km * math.cos(bearing_rad)  # latitude direction error from true position 

            position_errors.append((u, v))

        # Separate longitude and latitude errors.
        u_values = np.array([position[0] for position in position_errors])
        v_values = np.array([position[1] for position in position_errors])

        # Calculate the error expectations (Equations 19a and 19b).
        u_bar = np.sum(W * u_values)
        v_bar = np.sum(W * v_values)

        # Calculate the variances (Equations 19c and 19d).
        sigma_u_squared = np.sum(
            W * (u_values - u_bar)**2
        )

        sigma_v_squared = np.sum(
            W * (v_values - v_bar)**2
        )

        # Calculate standard deviations.
        sigma_u = np.sqrt(sigma_u_squared)
        sigma_v = np.sqrt(sigma_v_squared)

        # Calculate covariance (Equation 19e).
        covariance_uv = np.sum(
            W * (u_values - u_bar) * (v_values - v_bar)
        )

        # Calculate correlation (Equation 19f).
        if sigma_u > 0 and sigma_v > 0:
            rho = covariance_uv / (sigma_u * sigma_v)
        else:
            rho = 0.0
            print("error at line 295 ? rho is 0 ")

        # ------- calculate the analytical distribution p(u,v) (Equation 20)

        if sigma_u <= 0 or sigma_v <= 0:
            raise ValueError(
                "Position error standard deviations must be greater than zero "
                "to calculate the bivariate Gaussian distribution."
            )

        if abs(rho) >= 1:
            raise ValueError(
                "The correlation coefficient must be between -1 and 1 "
                "to calculate the bivariate Gaussian distribution."
            )

        position_covariance_matrix = np.array([
            [sigma_u_squared, covariance_uv],
            [covariance_uv, sigma_v_squared]
        ])

        determinant_position_covariance = np.linalg.det(
            position_covariance_matrix
        )

        if determinant_position_covariance <= 0:
            raise ValueError(
                "Position covariance matrix must have a positive determinant. "
                "The bivariate Gaussian distribution cannot be calculated."
            )

        analytical_distribution = lambda v, u: (
        1 / (
            2 * np.pi * sigma_u * sigma_v
            * np.sqrt(1 - rho**2)
        )
        ) * np.exp(
            (-1 / (2 * (1 - rho**2))) * (
                ((u - u_bar) / sigma_u)**2
                - ((2 * rho * (u - u_bar) * (v - v_bar)) / (sigma_u * sigma_v))
                + ((v - v_bar) / sigma_v)**2
            )
        )

    
        # defininig A , success area 

        success_area_radius_km = 2.0  # Example maximum acceptable error in km.

        success_area_u_min = -success_area_radius_km
        success_area_u_max = success_area_radius_km

        success_area_v_min = -success_area_radius_km
        success_area_v_max = success_area_radius_km

        # Integrate p(u,v) over the success area A.
        probability_of_success, integration_error = dblquad(
            analytical_distribution,
            success_area_u_min,
            success_area_u_max,
            lambda u: success_area_v_min,
            lambda u: success_area_v_max
        )
        # Store the results for this heading.
        results[heading] = {
            "candidate_trajectories": candidate_trajectories,
            "W": W,
            "u_values": u_values,
            "v_values": v_values,
            "u_bar": u_bar,
            "v_bar": v_bar,
            "sigma_u_squared": sigma_u_squared,
            "sigma_v_squared": sigma_v_squared,
            "sigma_u": sigma_u,
            "sigma_v": sigma_v,
            "covariance_uv": covariance_uv,
            "rho": rho,
            "position_covariance_matrix": position_covariance_matrix,
            "analytical_distribution": analytical_distribution,
            "probability_of_success": probability_of_success,
            "reference_gravity": reference_gravity,
            "reference_gravity_noise": reference_gravity_noise,
            "integration_error": integration_error,
            "max_W": max_W,
            "effective_candidates": effective_candidates,
        }
        print(f"\\nHeading: {heading} degrees")
        print(f"Number of candidate trajectories: {number_of_trajectory_candidates}")
        print(f"Number of samples along each trajectory: {Num_of_samples_along_trajectory}")
        print(f"Expected longitude error (u_bar): {u_bar:.4f} km")
        print(f"Expected latitude error (v_bar): {v_bar:.4f} km")
        print(f"Longitude error variance: {sigma_u_squared:.4f} km²")
        print(f"Latitude error variance: {sigma_v_squared:.4f} km²")
        print(f"Longitude error standard deviation: {sigma_u:.4f} km")
        print(f"Latitude error standard deviation: {sigma_v:.4f} km")
        print(f"Covariance: {covariance_uv:.4f} km²")
        print(f"Correlation: {rho:.4f}")
        print(f"Probability of successful matching: {probability_of_success:.6f}")
        print(f"Integration error: {integration_error:.6e}")

    return results


def generate_trajectory(
    start_lat,
    start_lon,
    heading,
    trajectory_length_km,
    sample_spacing_km
):

    distances = np.arange(
        0,
        trajectory_length_km + sample_spacing_km * 0.5,
        sample_spacing_km
    )

    trajectory = []

    for distance in distances:

        result = Geodesic.WGS84.Direct(
            start_lat,
            start_lon,
            heading,
            distance * 1000
        )

        trajectory.append([
            result["lat2"],
            result["lon2"]
        ])

    #print(
    #    f"Generated trajectory starting at ({start_lat}, {start_lon}) "
    #    f"with heading {heading} degrees and length {trajectory_length_km} km."
    #)

    return np.array(trajectory)


def generate_candidate_centres(  # generate candidate centres for the MCA search area based on the true position and search radius
    true_lat,  # according to gravimeter
    true_lon,  # according to gravimeter
    search_radius_km,  # according to INS uncertainty and drift rate
    shift_spacing_km  # according to map resolution. i.e. 1 arc min = 1.852 km
):

    # Generate offsets that include zero (the true starting position).
    number_of_steps = math.ceil(search_radius_km / shift_spacing_km)

    shifts = np.arange(
        -number_of_steps,
        number_of_steps + 1
    ) * shift_spacing_km

    candidate_centres = []

    for east in shifts:
        for north in shifts:

            # Calculate distance from the true position.
            distance_km = math.sqrt(east**2 + north**2)

            # Only include candidate centres within the circular search radius.
            if distance_km > search_radius_km:
                continue

            # Calculate heading clockwise from north.
            heading = math.degrees(math.atan2(east, north))

            # Calculate new coordinates using WGS84 / assumes the world is ellipsoidal and not flat.
            # This is more accurate than using simple trigonometry for large distances.
            result = Geodesic.WGS84.Direct(  # https://everycalculators.com/calculate-latitude-and-longitude-from-point-and-bearing.html
                true_lat,
                true_lon,
                heading,
                distance_km * 1000  # has to be in metres https://geographiclib.sourceforge.io/html/python/code.html
            )

            candidate_lat = result["lat2"]
            candidate_lon = result["lon2"]

            candidate_centres.append(
                (candidate_lat, candidate_lon)
            )

            #print(
            #    f"Candidate centre: Latitude = {candidate_lat}, "
            #    f"Longitude = {candidate_lon}, Distance = {distance_km} km, "
            #    f"Heading = {heading} degrees"
            #)

    #print(f"Total candidate centres generated: {len(candidate_centres)}")

    return candidate_centres



import matplotlib.pyplot as plt


if __name__ == "__main__":

    candidates = generate_candidate_centres(
        true_lat=28,
        true_lon=141.75,
        search_radius_km=3,
        shift_spacing_km=2
    )

    scatter_data = pd.DataFrame(
        candidates,
        columns=["Latitude", "Longitude"]
    )

    plt.figure(figsize=(8, 6))

    plt.scatter(
        scatter_data["Longitude"],
        scatter_data["Latitude"],
        label="Candidate centres"
    )

    plt.scatter(
        141.75,
        28,
        color="red",
        marker="x",
        s=100,
        label="True position"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Candidate Centres for MCA Search Area")

    plt.legend()
    plt.grid()
    plt.axis("equal")
    plt.show()
