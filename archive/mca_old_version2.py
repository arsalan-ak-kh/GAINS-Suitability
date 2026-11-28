"""MCA functions for calculating minimum cost paths.
"""

# solution by arsalan

import math
from geographiclib.geodesic import Geodesic
import numpy as np
import pandas as pd

def calculate_mca(
    interpolated_data,
    interpolator,
   
    headings,
):
    """
    Calculate the Minimum Cost Analysis (MCA) for a given interpolated gravity grid.

    Parameters:
        interpolated_data (pd.DataFrame): DataFrame containing the interpolated gravity data.
        interpolator (RegularGridInterpolator): Interpolator object trained for the selected gravity data.
        headings (tuple): Tuple of headings to consider for MCA calculation.

    """
    # algorithm 1 implementation 
    # parameters : 
    trajectory_half_length_km = 10.0 # investigate how this impact !!!
    sample_spacing_km = 2 # how far apart the samples are taken along the trajectory . Take into consideration the resolution prior to interpolation . If the resolution is 1km then the sample spacing should be 1km or greater.
    #---- Start point of algorithm 1 
    true_lat = 141.75
    true_long = 28
    # ---
    map_error_mgal = 3.0 # map error in mGal . This is the error associated with the gravity map used for interpolation. It is a measure of how accurate the gravity values are at each point on the map.
    gravimeter_error_mgal = 3.0 # gravimeter error in mGal .
    position_related_error = 3.0 # position related gravity error due to INS drift rate and DGM resolution . This is the error associated with the position of the gravimeter during the survey. It is a measure of how accurately the gravimeter can determine its position based on the INS drift rate and DGM resolution.
    ins_uncertainty = 1.0  # Units = KM . Position uncertained Gaussian error model . Evolve to drift_rate * down_sampling time 

    #define the search area and trajectory based on the provided parameters
    number_of_trajectorie_candidates = int((2 * trajectory_half_length_km)) + 1
    number_of_trajectorie_candidates = math.pow(number_of_trajectorie_candidates, 2) # number of candidate trajectories = (2 * trajectory_half_length_km + 1)^2
    search_area_radius = ins_uncertainty * 3 # table 1 : MCA search area radius = 3 * INS uncertainty

    candidate_centres = generate_candidate_centres(true_lat, true_long, search_area_radius, sample_spacing_km)

    true_gravity = interpolator([[true_lat, true_long]])[0] # get the true gravity value at the specified coordinates using the interpolator
    candidate_trajectories = []
    for candidate_lat, candidate_lon in candidate_centres:
        for heading in headings:

            trajectory = generate_trajectory(
                start_lat=candidate_lat,
                start_lon=candidate_lon,
                heading=heading,
                trajectory_length_km= trajectory_half_length_km * 2, # total length of the trajectory is twice the half length
                sample_spacing_km = sample_spacing_km
            )

            candidate_trajectories.append({
                "start": (candidate_lat, candidate_lon),
                "heading": heading,
                "trajectory": trajectory
            })
    for candidate in candidate_trajectories: # gravity interpolator provided pred grav sequece for each candidate trajectory and calculate the residual function based on the difference between the predicted and true gravity values
        trajectory = candidate["trajectory"]
        gravity_values = interpolator(trajectory)
        candidate["gravity_values"] = gravity_values
        candidate["residual"] = np.sum(np.abs(true_gravity-gravity_values)) # residual function is the sum of the absolute differences between the predicted and true gravity values

    Num_of_samples_along_trajectory = 2 * trajectory_half_length_km + 1 # number of samples along the trajectory
    sigma_theta = np.sqrt(map_error_mgal**2 + gravimeter_error_mgal**2 + position_related_error**2) # standard deviation of the total error ( equation 10 )

    sigma = np.array([sigma_theta(i,0) for i in range(-1*trajectory_half_length_km, trajectory_half_length_km + 1)])
    covariance_matrix = np.diag(sigma)
    determinant = np.linalg.det(covariance_matrix)
    inverse = np.linalg.inv(covariance_matrix)

    for k = 1:number_of_trajectorie_candidates:
        exponent = -0.5 * ()


        
        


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
    print(f"Generated trajectory starting at ({start_lat}, {start_lon}) with heading {heading} degrees and length {trajectory_length_km} km.")

    return np.array(trajectory)



def generate_candidate_centres( # generate candidate centres for the MCA search area based on the true position and search radius
    true_lat, # according to gravimeter
    true_lon, # according to gravimeter 
    search_radius_km, # according to INS uncertainty and drift rate
    shift_spacing_km # according to map resolution and sample spacing along the trajectory . i.e 1 arc min = 1.852 km . 1 arc sec = 0.0309 km
):

    shifts = np.arange(
        -search_radius_km,
        search_radius_km + shift_spacing_km * 0.5,
        shift_spacing_km
    )

    candidate_centres = []

    for east in shifts:
        for north in shifts:

            # Calculate distance from the true position
            distance_km = math.sqrt(east**2 + north**2)

            # Calculate heading clockwise from north
            heading = math.degrees(math.atan2(east, north))

            # Calculate new coordinates using WGS84 / assumes the world is ellipsoidal and not flat. This is more accurate than using simple trigonometry for large distances.
            result = Geodesic.WGS84.Direct( # https://everycalculators.com/calculate-latitude-and-longitude-from-point-and-bearing.html
                true_lat,
                true_lon,
                heading,
                distance_km * 1000 # has to be in metres https://geographiclib.sourceforge.io/html/python/code.html
            )

            candidate_lat = result["lat2"]
            candidate_lon = result["lon2"]

            candidate_centres.append(
                (candidate_lat, candidate_lon)
            )

            print(f"Candidate centre: Latitude = {candidate_lat}, Longitude = {candidate_lon}, Distance = {distance_km} km, Heading = {heading} degrees")
    
    print(f"Total candidate centres generated: {len(candidate_centres)}")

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
    columns=["Latitude", "Longitude"])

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
