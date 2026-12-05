# code by Arsalan 28/11/26

# goal : simulate INS measurements 

# parameters 

# understanding : 
# accelerometer measures specific force expressed in body frame (b-frame)
# gyroscope measures angular velocity of the navigation frame relative to the inertial frame expressed in body frame (b-frame)
import numpy as np

def calculate_orientation_from_dcm(C_b_n):

    # Extract pitch
    pitch = np.arcsin(
        np.clip(C_b_n[2, 1], -1.0, 1.0)
    )

    # Extract roll
    roll = np.arctan2(
        -C_b_n[2, 0],
        C_b_n[2, 2]
    )

    # Extract heading
    heading = np.arctan2(
        -C_b_n[0, 1],
        C_b_n[1, 1]
    )

    return np.array([heading, roll, pitch])

def calculate_velocity_in_ENU_frame(initial_velocity, initial_orientation,specific_force_measured_in_body_frame, initial_position):

    # Extract position
    _, latitude, altitude = initial_position
    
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

    force_in_n_frame = dcm @ specific_force_measured_in_body_frame
    # Calculate specific force in ENU frame
    g = np.array([0, 0, local_gravity_calculation(latitude, altitude)])  # local gravity vector in n-frame (ENU)
    
    new_velocity = (
        force_in_n_frame
        - np.cross(omega_in_n, initial_velocity)
        + g
    )

    return new_velocity  # new velocity in ENU frame


def specific_force_measured_ENU_frame(initial_orientation, acceleration, initial_position, initial_velocity):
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
        acceleration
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
    gravity = (9.780327 + (0.051799 * np.sin(latitude)**2))-(0.94114e-6 * altitude) # equation 49 for local gravity 
    return (-1*gravity  ) # negative sign because gravity is acting downwards in the n-frame (ENU)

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

def generate_true_trajectory(duration=60, dt=0.1):
    """
    Generate a simple true trajectory to test the INS.
    Returns arrays of time, position, velocity, acceleration, orientation
    """
    t = np.arange(0, duration, dt)
    N = len(t)
    
    # Initial values
    lat0 = 27.5
    lon0 = 141.5
    alt0 = 0.0
    
    # Constant velocity - static configuration 
    v_east = 0   # m/s East
    v_north = 0  # m/s North
    v_up = 0.0     # m/s Up
    
    # Constant heading - needed to kick off the dcm
    heading0 = np.radians(90)
    roll0 = np.radians(0)
    pitch0 = np.radians(0)

    # STATIC CONFIGURATION - constant position, velocity, orientation
    # Make array for Lat, Lon, Alt over time
    lat = np.full(N, lat0) # fill array with constant latitude
    lon = np.full(N, lon0) # fill array with constant longitude
    alt = np.full(N, alt0) # fill array with constant altitude
    
    vel = np.array([np.full(N, v_east), np.full(N, v_north), np.full(N, v_up)]).T
    acc = np.gradient(vel, dt, axis=0)
    
    orient = np.array([np.full(N, heading0), np.full(N, roll0), np.full(N, pitch0)]).T
    
    return t, lat, lon, alt, vel, acc, orient

def ins_mechanisation(t, imu_f_b, imu_omega_ib_b, initial_pos, initial_vel, initial_orient):
    """
    Full INS algorithm — processes IMU data step by step
    Returns estimated position, velocity, orientation over time
    """
    dt = t[1] - t[0] # time step 
    N = len(t) # number of time steps
    
    # Unpack initial state
    lon, lat, alt = initial_pos
    v_enu = initial_vel.copy()
    orient = initial_orient.copy()  # [heading, roll, pitch]
    C_b_n = body_to_nav_dcm(orient)
    
    # Storage arrays
    pos_est = np.zeros((N, 3))
    vel_est = np.zeros((N, 3))
    orient_est = np.zeros((N, 3))
    
    pos_est[0] = [lon, lat, alt]
    vel_est[0] = v_enu
    orient_est[0] = orient
    
    for k in range(1, N):
        # Get current values
        lon, lat, alt = pos_est[k-1]
        v_prev = vel_est[k-1]
        C_prev = C_b_n
        
        # 1. Update ATTITUDE (DCM)
        omega_ib_b = imu_omega_ib_b[k-1] # angular rate that the gyro actually measures in body frame
        
        # Calculate omega_nb_b (Earth + transport rate in body frame)

        omega_nb_b = angular_velocity_relative_to_navigation_frame(orient, omega_ib_b, [lon, lat, alt], v_prev)
        
        
        # Skew-symmetric matrix
        wx, wy, wz = omega_nb_b
        Skew_symmetric_matrix = np.array([ # Appendicies A 
            [0, -wz, wy],
            [wz, 0, -wx],
            [-wy, wx, 0]
        ])
        
        # DCM update
        C_b_n = C_prev @ (np.eye(3) + Skew_symmetric_matrix * dt)
        
        orient = calculate_orientation_from_dcm(C_b_n)
        
        # 2. Update VELOCITY
        f_b = imu_f_b[k-1]

        v_dot = calculate_velocity_in_ENU_frame(v_prev, orient, f_b, [lon, lat, alt])

        v_enu = v_prev + v_dot * dt
        
        # 3. Update POSITION
        R_N = 6378140 * (1 - 0.00335281066475**2) / np.power(1 - 0.00335281066475**2 * np.sin(np.radians(lat))**2, 1.5)
        R_E = 6378140 / np.sqrt(1 - 0.00335281066475**2 * np.sin(np.radians(lat))**2)
        
        lat_dot = (v_enu[1] * dt) / R_N # v[1] is North velocity
        lon_dot = (v_enu[0] * dt) / (R_E * np.cos(np.radians(lat))) # sec(L) is sectant of latitude, v[0] is East velocity
        alt_dot = v_enu[2] * dt
        
        lat_new = lat + np.degrees(lat_dot) # 16
        lon_new = lon + np.degrees(lon_dot) # lon_dot was calculated in radians 
        alt_new = alt + alt_dot 
        
        # Store
        pos_est[k] = [lon_new, lat_new, alt_new]
        vel_est[k] = v_enu
        orient_est[k] = orient  # Keep angles synced — can extract from C_b_n if needed
    
    return pos_est, vel_est, orient_est

def simulate_ins(): # relative to e-frame ( ENU )
    # === MAIN SIMULATION ===
    print("🚀 Starting INS Simulation...") # debug message from ai 

    # Step 1: Generate TRUE trajectory
    duration = 60  # seconds
    dt = 0.1
    t, lat_true, lon_true, alt_true, vel_true, acc_true, orient_true = generate_true_trajectory(duration, dt)
    N = len(t)

    # Step 2: Generate SIMULATED IMU readings along the true path
    imu_f_b = np.zeros((N, 3))     # specific force in body frame
    imu_omega_ib_b = np.zeros((N, 3))  # angular rate in body frame

    for k in range(N): # for each time step, generate IMU readings based on true trajectory
        pos_k = np.array([lon_true[k], lat_true[k], alt_true[k]])
        vel_k = vel_true[k]
        acc_k = acc_true[k]
        orient_k = orient_true[k]
        
        # Compute true specific force in navigation frame
        
        f_n_true = specific_force_measured_ENU_frame(orient_k, acc_k, pos_k, vel_k)
        
        # Generate accelerometer reading (body frame with noise)
        imu_f_b[k] = accelerometer_data_generator_in_body_frame(orient_k, f_n_true)
        
        # Generate gyroscope reading
        True_angular_rate_in_body_frame = np.zeros(3)  # vehicle not turning in this simple trajectory
        
        imu_omega_ib_b[k] = generate_gyroscope_measurement_body_frame(
            orient_k, True_angular_rate_in_body_frame, pos_k, vel_k
        )

    print("✅ IMU data generated") # debug from ai 

    # Step 3: Run the INS — using ONLY the IMU data
    initial_pos = np.array([lon_true[0], lat_true[0], alt_true[0]])
    initial_vel = vel_true[0]
    initial_orient = orient_true[0]

    pos_est, vel_est, orient_est = ins_mechanisation(
        t, imu_f_b, imu_omega_ib_b,
        initial_pos, initial_vel, initial_orient
    )

    print("✅ INS processing complete") # debug from ai 

    # Step 4: Plot results
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 5))

    # East-North trajectory
    plt.subplot(1, 2, 1)
    plt.plot(lon_true - lon_true[0], lat_true - lat_true[0], 'b-', label='True Path')
    plt.plot(pos_est[:,0] - pos_est[0,0], pos_est[:,1] - pos_est[0,1], 'r--', label='INS Estimate')
    plt.xlabel('East (°)')
    plt.ylabel('North (°)')
    plt.title('Trajectory Comparison')
    plt.legend()
    plt.axis('equal')
    plt.grid(True)

    # Position error over time
    plt.subplot(1, 2, 2)
    error_e = (pos_est[:,0] - lon_true) * 111319 * np.cos(np.radians(lat_true[0]))
    error_n = (pos_est[:,1] - lat_true) * 111319
    plt.plot(t, error_e, label='East Error (m)')
    plt.plot(t, error_n, label='North Error (m)')
    plt.xlabel('Time (s)')
    plt.ylabel('Error (meters)')
    plt.title('INS Position Error Growth')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    print(f"📍 Final East error: {error_e[-1]:.2f} m") # debug from ai
    print(f"📍 Final North error: {error_n[-1]:.2f} m") # debug from ai 

if __name__ == "__main__":
    simulate_ins()