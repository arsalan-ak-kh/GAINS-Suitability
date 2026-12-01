# code by Arsalan 28/11/26

# goal : simulate INS measurements 

# parameters 
import numpy as np

def local_gravity_calculation(latitude, altitude):
    gravity = (9.780327 + (0.00051799 * np.sin(latitude)**2))-(0.94114e-6 * altitude) # equation 49 for local gravity 
    return gravity

def altitude_computer(boundy_mounted_gyroscope,inital_altitude): # equation 10
    y = boundy_mounted_gyroscope[2]  # y = grid roll angle of the vehicle in b-frame with respect to p-frame ( ENU )
    w = boundy_mounted_gyroscope[0]  # w = heading angle of the vehicle in b-frame with respect to p-frame ( ENU )
    O = boundy_mounted_gyroscope[1]  # O = pitch angle of the vehicle in b-frame with respect to p-frame ( ENU )
    vehicle_altitude_dcm = np.array([[(np.cos(w)*np.cos(y))-(np.sin(w)*np.sin(y)*np.sin(O)), -1*np.cos(O)*np.sin(w), np.sin(y)*np.cos(w)+np.sin(O)*np.cos(y)*np.sin(w)],
                                        [np.cos(y)*np.sin(w)+np.cos(w)*np.sin(O)*np.sin(y), np.cos(O)*np.cos(w), np.sin(w)*np.sin(y)-np.cos(w)*np.cos(y)*np.sin(O)], 
                                        [-1*np.sin(y)*np.cos(O), np.sin(O), np.cos(y)*np.cos(O)]])
                                    
    return vehicle_altitude_dcm

def accelerometer_data_generator(boundy_mounted_accelerometer, vehicle_altitude_dcm): # equation 22
    turn_rate_of_earth = 7.2921151467e-5 # rad/s
    transport_rate = ...  # Navigation frame rotation caused by vehicle motion over Earth's surface
    specific_force = ()

def simulate_ins(): # relative to e-frame ( ENU )
    # inital position 
    longitude = 27.5
    latitude = 141.5
    initial_velocity = np.array([2, 2, 2])  # m/s [ VEast , VNorth , VUp]
    acceleration = np.array([0, 0, 0])  # m/s^2 [ East , North , Up]
    body_mounted_gyroscope = np.array([0.01, 0.02, 0.03])  # rad/s [ heading , roll , pitch ]
    body_mounted_accelerometer = np.array([0.1, 0.2, 9.81])  # m/s^2
    altitude = 0 #surface of the earth ( Section 5.12)
    initial_position = np.array([longitude, latitude, altitude])  # [ longitude , latitude , altitude ]
    R_e = 6378140 # m (equatorial radius of the earth) defined in figure 6
    latitude_rad = np.radians(latitude) # convert latitude to radians
    e2 = 0.00335281066475**2
    R_N =  R_e * (1 - e2) / (1 - e2 * np.sin(latitude_rad)**2)
    R_E =  R_e / np.sqrt(1 - e2 * np.sin(latitude_rad)**2)
    # transport rate calculation W_en ^ N 
    transport_rate = np.array([-initial_velocity[1]/R_N, initial_velocity[0]/R_E, initial_velocity[2]*np.tan(latitude_rad)/R_N]) # Navigation frame rotation caused by vehicle motion over Earth's surface


