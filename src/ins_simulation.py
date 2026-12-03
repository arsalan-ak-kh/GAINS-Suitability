# code by Arsalan 28/11/26

# goal : simulate INS measurements 

# parameters 

# understanding : 
# accelerometer measures specific force expressed in body frame (b-frame)
# gyroscope measures angular velocity of the navigation frame relative to the inertial frame expressed in body frame (b-frame)
import numpy as np

def calculate_velocity_in_ENU_frame(initial_velocity, initial_orientation,body_mounted_accelerometer, initial_position):

    # Extract position
    longitude, latitude, altitude = initial_position
    
    # Earth rotation in ENU frame
    Earth_rotation_rate, Earth_rotation_vector = Calculate_Earth_rotation_rate(latitude)

    # Transport rate in ENU frame
    transport_rate = calculate_transport_rate(
        initial_velocity,
        latitude
    )

    # Navigation frame rotation relative to inertial frame
    omega_in_n = 2* Earth_rotation_vector + transport_rate

    # Transform navigation frame rotation into body coordinates
    dcm = body_to_nav_dcm(initial_orientation)
    C_n_b = dcm.T

    omega_in_b = C_n_b @ omega_in_n

    # Calculate specific force in ENU frame
    g = np.array([0, 0, local_gravity_calculation(latitude, altitude)])  # local gravity vector in n-frame (ENU)
    specific_force = (
        body_mounted_accelerometer
        + np.cross(2 * omega_in_b + transport_rate, initial_velocity)
        - g
    )

    return specific_force  # specific force measured by the accelerometer in ENU frame


def specific_force_measured_ENU_frame(initial_orientation, body_mounted_accelerometer, initial_position, initial_velocity):
    # Extract position
    longitude, latitude, altitude = initial_position
    
    # Earth rotation in ENU frame
    Earth_rotation_rate, Earth_rotation_vector = Calculate_Earth_rotation_rate(latitude)

    # Transport rate in ENU frame
    transport_rate = calculate_transport_rate(
        initial_velocity,
        latitude
    )

    # Calculate specific force in ENU frame
    g = np.array([0, 0, local_gravity_calculation(latitude, altitude)])  # local gravity vector in n-frame (ENU) [ 0 0 g ] ^ T 
    
    specific_force = (
        body_mounted_accelerometer
        + np.cross(2 * Earth_rotation_vector + transport_rate, initial_velocity)
        - g
    )

    return specific_force  # specific force measured by the accelerometer in ENU frame

def angular_velocity_relative_to_navigation_frame(initial_orientation, body_mounted_gyroscope, initial_position, initial_velocity):
    # Extract position
    longitude, latitude, altitude = initial_position

    # Earth rotation in ENU frame
    Earth_rotation_rate, Earth_rotation_vector = Calculate_Earth_rotation_rate(latitude)

    # Transport rate in ENU frame
    transport_rate = calculate_transport_rate(
        initial_velocity,
        latitude
    )

    # Navigation frame rotation relative to inertial frame
    omega_in_n = Earth_rotation_vector + transport_rate

    # Transform navigation frame rotation into body coordinates
    dcm = body_to_nav_dcm(initial_orientation)
    C_n_b = dcm.T

    omega_in_b = C_n_b @ omega_in_n
    angular_velocity_relative_to_navigation_frame = body_mounted_gyroscope - omega_in_b

    return angular_velocity_relative_to_navigation_frame  # angular velocity of the navigation frame relative to the inertial frame expressed in body coordinates

def generate_gyroscope_measurement_body_frame(
    initial_orientation, # need this for the DCM to transform the navigation frame rotation into body coordinates
    angular_rate_of_body_frame_relative_to_navigation_frame, # need this for the gyroscope measurement generation / simulation
    initial_position,
    initial_velocity
):

    # Extract position
    longitude, latitude, altitude = initial_position

    # Earth rotation in ENU frame
    Earth_rotation_rate, Earth_rotation_vector = Calculate_Earth_rotation_rate(latitude)

    # Transport rate in ENU frame
    transport_rate = calculate_transport_rate(
        initial_velocity,
        latitude
    )

    # Navigation frame rotation relative to inertial frame
    omega_in_n = Earth_rotation_vector + transport_rate

    # Transform navigation frame rotation into body coordinates
    dcm = body_to_nav_dcm(initial_orientation)
    C_n_b = dcm.T

    omega_in_b = C_n_b @ omega_in_n
    gyroscope_bias = np.array([0.01, 0.01, 0.01])  # rad/s
    random_noise = np.random.normal(0, 0.001, 3) # rad/s
    # Ideal gyroscope measurement
    gyro_measurement = (
        angular_rate_of_body_frame_relative_to_navigation_frame + omega_in_b
    ) + gyroscope_bias + random_noise

    scale_factor_errors= np.array([0.001, 0.001, 0.001])  # scale factor errors
    unit_matrix = np.eye(3)  # identity matrix
    gyro_measurement = (unit_matrix - np.diag(scale_factor_errors)) @ gyro_measurement
    return gyro_measurement # what the body mounted gyroscope will measure in b-frame 

def Calculate_Earth_rotation_rate(latitude):
    turn_rate_of_earth = 7.2921151467e-5 # rad/s
    turn_rate_of_earth_vector = np.array([0,turn_rate_of_earth* np.cos(np.radians(latitude)), turn_rate_of_earth* np.sin(np.radians(latitude))]) # turn rate of the earth vector in n-frame ( ENU )
    return turn_rate_of_earth, turn_rate_of_earth_vector

def local_gravity_calculation(latitude, altitude):
    latitude = np.radians(latitude) # convert latitude to radians
    gravity = (9.780327 + (0.00051799 * np.sin(latitude)**2))-(0.94114e-6 * altitude) # equation 49 for local gravity 
    return gravity

def body_to_nav_dcm(initial_orientation): # equation 10
    y = initial_orientation[1]  # y = grid roll angle of the vehicle in b-frame with respect to p-frame ( ENU )
    w = initial_orientation[0]  # w = heading angle of the vehicle in b-frame with respect to p-frame ( ENU )
    O = initial_orientation[2]  # O = pitch angle of the vehicle in b-frame with respect to p-frame ( ENU )
    dcm = np.array([[(np.cos(w)*np.cos(y))-(np.sin(w)*np.sin(y)*np.sin(O)), -1*np.cos(O)*np.sin(w), np.sin(y)*np.cos(w)+np.sin(O)*np.cos(y)*np.sin(w)],
                                        [np.cos(y)*np.sin(w)+np.cos(w)*np.sin(O)*np.sin(y), np.cos(O)*np.cos(w), np.sin(w)*np.sin(y)-np.cos(w)*np.cos(y)*np.sin(O)], 
                                        [-1*np.sin(y)*np.cos(O), np.sin(O), np.cos(y)*np.cos(O)]])
                                    
    return dcm

def calculate_transport_rate(initial_velocity, latitude): # equation 11
    R_e = 6378140 # m (equatorial radius of the earth) defined in figure 6
    latitude_rad = np.radians(latitude) # convert latitude to radians
    e2 = 0.00335281066475**2
    R_N =  R_e * (1 - e2) / np.power((1 - e2 * np.sin(latitude_rad)**2), 1.5)
    R_E =  R_e / np.sqrt(1 - e2 * np.sin(latitude_rad)**2)
    transport_rate = np.array([-initial_velocity[1]/R_N, initial_velocity[0]/R_E, initial_velocity[0]*np.tan(latitude_rad)/R_N]) # Navigation frame rotation caused by vehicle motion over Earth's surface
    return transport_rate

def accelerometer_data_generator_in_body_frame(initial_orientation,specific_force_measured_nav): # equation 22
    dcm = body_to_nav_dcm(initial_orientation)
    dcm = dcm.T  # transpose of the DCM to transform from navigation frame to body frame
    bias = np.array([0.002, 0.0015, 0.0025])  # different bias per axis (m/s²)
    white_noise = np.random.normal(0, 0.01, 3)
    total_noise = bias + white_noise
    scale_factor_errors = np.array([0.001, 0.001, 0.001])  # scale factor errors
    unit_matrix = np.eye(3)  # identity matrix
    specific_forced_measured_body_frame = dcm @ specific_force_measured_nav 

    specific_force = (unit_matrix - np.diag(scale_factor_errors)) @ specific_forced_measured_body_frame + total_noise

    return specific_force

def simulate_ins(): # relative to e-frame ( ENU )
    # inital position 
    latitude = 27.5 # must be between -90 and 90 degrees
    longitude = 141.5
    #----
    initial_roll = np.radians(0)  # rad
    initial_pitch = np.radians(0)  # rad
    initial_heading = np.radians(90)  # rad
    initial_orientation = np.array([initial_heading, initial_roll, initial_pitch])  # [ heading , roll , pitch ]
    #----
    initial_velocity = np.array([2, 2, 2])  # m/s [ VEast , VNorth , VUp]
    acceleration = np.array([0, 0, 0])  # m/s^2 [ East , North , Up]
    body_mounted_gyroscope = np.array([0.01, 0.02, 0.03])  # rad/s [ heading , roll , pitch ]
    body_mounted_accelerometer = np.array([0.1, 0.2, 9.81])  # m/s^2
    altitude = 0 #surface of the earth ( Section 5.12)
    initial_position = np.array([longitude, latitude, altitude])  # [ longitude , latitude , altitude ]

