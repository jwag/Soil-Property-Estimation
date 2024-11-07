import gym
import gym_simple_blade
from gym_simple_blade.envs.simple_blade_env import get_chassis_transform, get_blade_transform
import matplotlib.pyplot as plt
import keyboard
import numpy as np
import math
import os
import time
import warnings

from elevation_mapping_cupy.parameter import Parameter
from elevation_mapping_cupy.elevation_mapping import ElevationMap

# For Plotting
from elevation_mapping_cupy.plot_utils import bar_elev_map_plot
import FEE

# For Reprocessing
import re

# For Soil Prop Estimation
from train_model import DozerSoilPropEstModel
import copy

import cupy as cp
xp = cp

# File is combination of record_soil_dataset.py and test_mapping.py
# Record soil dataset using the simple-blade-v0 environment, a simple gain scheduled
# depth of cut/forward velocity controller, and elevation mapping for extraction of FEE
# Geometric properties. The dataset is saved in a folder with compressed numpy files.

# Forward velocity and depth controller for bulldozer blade
# This controller assumes a velocity tracking controller exists for the tracking of the desired velocity(in x direction)
# and an IK controller exists for 
class BulldozerBladeController:
    def __init__(self, desired_velocity, desired_depth, max_velocity_error_percent = 20.0, max_z_change=0.02, seed = None, allow_reverse=False):
        self.set_setpoints(desired_velocity, desired_depth)
        # These gains are tuned to produce a relatively smooth entrance into the soil
        # and then a relatively smooth response to not meeting the desired velocity
        # such that the depth of cut reches an equilibrium value with only small oscillations
        self.max_velocity_error_percent = max_velocity_error_percent
        self.depth_offset = 0
        self.vel_gain = 0.5 # Proprotional gain for velocity tracking
        # TODO: Should get these limits from the environment, env.max_speed or something
        if allow_reverse:
            self.min_vel = -1.0
        else:
            self.min_vel = 0.2
        self.max_vel = 1.0
        self.vel_cross_P_base_gain = 0.01
        self.depth_Pgain = 3.0
        self.depth_offset_leak_rate = 0.002
        self.max_dist_above_surface = 0.1
        self.max_depth_offset = 0.2
        self.max_z_change = max_z_change
        self.z_rel_last = None
        self.rnd_gen = np.random.RandomState(seed)
    
    def set_setpoints(self, desired_velocity, desired_depth):
        self.desired_velocity = desired_velocity
        self.desired_depth = desired_depth
    
    def get_relative_z(self, depth_command, depth_current, pos, depth_Pgain=1.0):
        # Compute the target relative blade height (bottom of blade wrt chassis position)
        # pos is the format of get_obs()['position'] : blade x position, blade z position (bottom of blade), chassis x position, chassis z position
        # in z required to reach the desired depth.
        # If the current depth of cut is not provided, we assume it is the same as the depth command
        # i.e. maintain the current height for now
        
        # Make scalar if array with 1 element is passed in
        if type(depth_current) == np.ndarray and depth_current.shape == (1,):
            depth_current = depth_current[0]
        
        # If current depth is None then we don't have a good depth estimate
        # In that case we want to maintain the current height above the ground.
        # Assuming gravity keeps us from reaching the desired depth we assume a small tracking error.
        if depth_current == None:
            depth_error = -0.05
        else:
            depth_error = depth_command - depth_current

        depth_closed_loop = depth_Pgain * depth_error
        # Assume that we have IK for the blade so all we need to do now is to adjust the target relative z position
        # to account for the current depth of cut
        z_rel_target = pos[1] - pos[3] - depth_closed_loop
        # Limit the change in z_rel_target to max_z_change
        if self.z_rel_last is not None:
            z_rel_target = np.clip(z_rel_target, self.z_rel_last - self.max_z_change, self.z_rel_last + self.max_z_change)
        return z_rel_target
    
    def get_action_no_adjustment(self, x_vel, pos, depth_current):
        # Returns action without adjusing depth command to compensate for tracking velocity
        # action is [desired_velocity, z_relative_target]
        z_rel = self.get_relative_z(self.desired_depth, depth_current, pos)
        self.z_rel_last = z_rel
        return np.array([self.desired_velocity, z_rel], dtype=np.float32)
    
    def sign(self, x):
            return 1 if x >= 0 else -1
    
    def get_action_velocity_controller(self, x_vel, pos, depth_current, randomize_command=True):
        # Returns action adjusing depth command to compensate for tracking velocity
        # action is [desired_velocity, z_relative_target]
        if randomize_command:
            self.randomize_desired() # TODO: Uncomment this line to randomize the desired velocity and depth 
        # Get current velocity
        current_velocity = x_vel
        # Compute velocity error. Only count positive errors
        max_allowable_vel_error = abs(self.desired_velocity * self.max_velocity_error_percent /100.0)
        velocity_error = self.desired_velocity - current_velocity
        # Closed loop velocity command (simple P controller)
        vel_command = self.desired_velocity + self.vel_gain * velocity_error
        vel_command = np.clip(vel_command, self.min_vel, self.max_vel)
        v_crossPgain = self.vel_cross_P_base_gain / abs(self.desired_velocity)
        # Only adjust the depth offset using the gain if the velocity error is greater than the max allowable error
        # and if the velocity error is in the same direction as the desired velocity i.e. we are moving too slow
        if abs(velocity_error) > max_allowable_vel_error and self.sign(velocity_error) == self.sign(self.desired_velocity):
            doffset  = v_crossPgain * abs(velocity_error)
            # Only allow leak up to half of the change in depth offset to prevent stalling
            leak = min(self.depth_offset_leak_rate, doffset/2.0)
            doffset -= leak
        else:
            doffset = - self.depth_offset_leak_rate
        # Update depth offset ensuring it is is non-negative and less than max_depth_offset
        self.depth_offset = np.clip(self.depth_offset + doffset, 0, self.max_depth_offset)
        
        # Obtain the modified depth command
        depth_command = self.desired_depth - self.depth_offset
        # Limit depth command to be in [-self.max_dist_above_surface, desired_depth]
        depth_command = np.clip(depth_command, -self.max_dist_above_surface, self.desired_depth)
        z_rel = self.get_relative_z(depth_command, depth_current, pos, self.depth_Pgain)
        self.z_rel_last = z_rel

        return np.array([vel_command, z_rel], dtype=np.float32)
    
    # Randomize desired velocity and depth using a random walk
    def randomize_desired(self):
        self.desired_velocity += self.rnd_gen.uniform(-0.01,0.01) 
        self.desired_depth += self.rnd_gen.uniform(-0.005,0.005)
        self.desired_velocity = np.clip(self.desired_velocity,-1.0, 1.0) # TODO: Fix this self.env.max_speed
        self.desired_depth = np.clip(self.desired_depth,0.05,0.3) # TODO: FIx this self.env.blade_min_rel_z_pos
    
    def set_desired(self, action):
        # Set the desired velocity and depth from the action
        # action here is [desired_velocity, relative_depth_target]
        # Reduce the depth offset by the decrease in the depth command
        # in addition to the depth offset change
        depth_offset_decrease = np.clip(self.desired_depth - action[1], 0, self.desired_depth)
        self.depth_offset = np.clip(self.depth_offset - depth_offset_decrease, 0, self.max_depth_offset)        
        # if self.sign(action[0]) != self.sign(self.desired_velocity):
        #     # Changing direction of travel so reset the depth offset
        #     self.depth_offset = 0
        # Clip the desired velocity and depth to the limits
        self.desired_velocity = np.clip(action[0],self.min_vel, self.max_vel)
        self.desired_depth = np.clip(action[1], -self.max_dist_above_surface, 0.3)
    
    def get_desired(self):
        # Get the desired velocity and depth
        # return as action with [desired_velocity, z_relative_target]
        return np.array([self.desired_velocity, self.desired_depth], dtype=np.float32)


def get_em_params(em_config_name = 'vortex_simple_blade'):
    # Get the directory of the script
    # Which should be located at: ws_dir/test_mapping.py
    script_dir = os.path.dirname(os.path.realpath(__file__))
    config_dir = os.path.join(script_dir, 'elevation_mapping_cupy', 'elevation_mapping_cupy', 'config')
    # Navigate down to the core config directory
    # located here: ws_dir/elevation_mapping_cupy/elevation_mapping_cupy/config/core/plugin_config.yaml
    core_dir = os.path.join(config_dir, 'core')
    # Navigate down to the directory for the em_config_name platform
    em_config_GET_dir = os.path.join(config_dir, 'setups', em_config_name)
    param = Parameter(
        use_chainer=False, weight_file=os.path.join(core_dir, "weights.dat"), plugin_config_file=os.path.join(em_config_GET_dir, "plugin_config.yaml"),
    )
    param.load_from_yaml(os.path.join(em_config_GET_dir, "parameters.yaml"))
    param.load_from_yaml(os.path.join(em_config_GET_dir, "sensor_parameters.yaml"))
    param.update()

    return param


def record_run(N, env, options, em_params, controller, filename, mode, seed=None, PLOT=False, RECORD_MODE='record', new_filename=None, min_cut_depth_to_record=0.05, randomize_command=True, use_manual_control=False, flat_a_priori=False, no_point_cloud=False):
    EST_SOIL_PROPS = False
    if EST_SOIL_PROPS:
        checkpoint_path = './lightning_logs/Elevation-Mapping1-phys_inf/lightning_logs/version_42/checkpoints/last.ckpt'
        dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path, mode='deploy')
    # start = time.time()
    if RECORD_MODE == 'record':
        obs = env.reset(options=options, seed=seed)
        env.render(mode)
    elif RECORD_MODE in ['reprocess', 'playback_one']:
        # Load the log with the provided filename
        data = FEE.load_log_data(filename)

    # Initialize the EM
    xp.random.seed(seed)
    elevation = ElevationMap(em_params)
    # end = time.time()
    # print ("Time for reset: {}".format((end-start)))
    if flat_a_priori:
        # Initialize map to have a zero elevaiton everywere
        corner = em_params.true_map_length/2.0
        map_z_init = 0.0
        init_points = xp.array([[corner,-corner,map_z_init], [corner,corner,map_z_init], [-corner,corner,map_z_init], [-corner,-corner,map_z_init]])
        elevation.initialize_map(init_points, method="linear")
        # elevation.elevation_map[0,:,:] += xp.random.rand(elevation.cell_n, elevation.cell_n)*0.1
        # elevation.elevation_map[0,:,0:5] = 0.3

    # Other parameters for data recording that are hard coded
    # Parameter for filtering velocity for controller and plotting FEE
    vel_filter_window = 5
    em_min_translation = em_params.resolution*1.5 # we can safely say that param.resolution is fine because our grid is oriented with the movement of the blade
    # em_min_translation = .5
    em_max_GET_steps = 30 # Maximum number of steps to take before computing the GET sweep intersection (should align with pred_len in network)
    if em_min_translation < em_params.resolution * np.sqrt(2.0) :
        warnings.warn("Minimum translation distance is less sqrt(2) times than the resolution of the map. This could cause FEE width and surcharge calculation issues.")
    map_startup_steps = 120 # Number of steps to take before engaging the blade
    controller_startup_steps = 40 # Number of steps to take before engaging the velocity compenstation controller

    # Assume perfect knowledge of the base position for LiDAR uncertainty prop calcs
    Sigma_b_r_MB = xp.zeros((3,3))
    Sigma_Theta_MB = xp.zeros((3,3))
    point_cloud_channels = ["x", "y", "z"] + em_params.additional_layers

    if RECORD_MODE == 'record':
        # Initialize the Recording Variables
        M = N + map_startup_steps
        a = env.start_cmd # Initialize with random command
        # Turn relative z command (a) into absolute
        a_full = env.get_full_action(a, input_action_type='relative')
        recording_pos = np.zeros((M,)+obs['position'].shape, dtype=np.float32)
        recording_vel = np.zeros((M,)+obs['velocity'].shape, dtype=np.float32)
        recording_force = np.zeros((M,)+obs['cuttingForce'].shape, dtype=np.float32)
        recording_surcharge = np.zeros((M,)+obs['surchargeForce'].shape, dtype=np.float32)
        recording_FEE_force = np.zeros((M,)+obs['FEEForce'].shape, dtype=np.float32)
        recording_lidar_f = np.zeros((M,)+obs['lidar_front'].shape, dtype=np.float32)
        recording_lidar_r = np.zeros((M,)+obs['lidar_rear'].shape, dtype=np.float32)
        recording_action = np.zeros((M,)+a_full.shape, dtype=np.float32)
        soil_metadata = env.soil_metadata
        vel_buffer = np.zeros((vel_filter_window,)+obs['velocity'].shape, dtype=np.float32)
    elif RECORD_MODE in ['reprocess', 'playback_one']:
        M = data['position'].shape[0]
        recording_pos = data['position']
        recording_vel = data['velocity']
        recording_force = data['cuttingForce']
        recording_surcharge = data['surchargeForce']
        recording_FEE_force = data['FEEForce']
        recording_lidar_f = data['lidar_front']
        recording_lidar_r = data['lidar_rear']
        recording_action = data['action']
        soil_metadata = data['metadata'][()]
        vel_buffer = np.zeros((vel_filter_window,)+data['velocity'][0].shape, dtype=np.float32)
        # Don't pull out em_metadata as we are going to overrride it

    # Initialize the EM metadata recording - This is an array of dictionaries
    # with each dictionary containing the FEE parameters for a given sweep of the blade
    recording_FEE_em_params = np.array([], dtype=object)
    # Configure the sensor transforms
    T_BF = soil_metadata['T_chassis_to_flidar']
    C_BF = T_BF[0:3,0:3]
    B_r_BF = T_BF[0:3,3]
    elevation.sensor_processors['lidar_front'].set_BS_transform(C_BF, B_r_BF)
    T_BR = soil_metadata['T_chassis_to_rlidar']
    C_BR = T_BR[0:3,0:3]
    B_r_BR = T_BR[0:3,3]
    elevation.sensor_processors['lidar_rear'].set_BS_transform(C_BR, B_r_BR)
    T_MG0 = None
    M_r_MG = None
    var_h = 0.05 # Should come from uncertainty in the blade position in the z direction
    T_BG0 = soil_metadata['T_chassis_to_blade']
    blade_z_offset = soil_metadata['blade_z_offset']

    # time.sleep(1)
    s0 = 0
    s0_var = 0 # For tracking the start of the variance inflation
    if RECORD_MODE == 'record':
        vx0 = obs['velocity'][0]
    elif RECORD_MODE in ['reprocess', 'playback_one']:
        vx0 = data['velocity'][0,0]
    start = time.time()
    for s in range(M):
        if RECORD_MODE == 'record':
            recording_pos[s]  = obs['position']
            recording_vel[s] = obs['velocity']
            recording_force[s] = obs['cuttingForce']
            recording_surcharge[s] = obs['surchargeForce']
            recording_FEE_force[s] = obs['FEEForce']
            recording_lidar_f[s] = obs['lidar_front']
            recording_lidar_r[s] = obs['lidar_rear']
        elif RECORD_MODE in ['reprocess', 'playback_one']:
            obs = {'position': data['position'][s], 'velocity': data['velocity'][s], 'cuttingForce': data['cuttingForce'][s],
                    'surchargeForce': data['surchargeForce'][s], 'FEEForce': data['FEEForce'][s], 'lidar_front': data['lidar_front'][s],
                    'lidar_rear': data['lidar_rear'][s]}
        
        vel_buffer[s % vel_filter_window] = obs['velocity']
        vx = np.mean(vel_buffer[:np.min([s+1, vel_filter_window]), 0], axis=0)

        # Extract the transformation matrix from the environment
        T_MB = get_chassis_transform(obs['position'])
        C_MB = T_MB[0:3,0:3]
        b_r_MB = T_MB[0:3,3]
        T_MG1 = get_blade_transform(obs['position'],T_BG0, blade_z_offset)
        if T_MG0 is None:
            # Initialize the blade transform
            T_MG0 = T_MG1.copy()
            M_r_MG = T_MG1[0:3,3:].T
        else:
            # Record the blade position for the FEE interpolation
            M_r_MG = np.vstack((M_r_MG, T_MG1[0:3,3:].T))
        
        # Moved computing action to up here instead of after the EM update so that the action taken at timestep s
        # is available for the soil property estimation network. This is how the network was trained, but this could
        # be changed if needed.
        if RECORD_MODE == 'record':
            dir_d = np.array([vx, 0.0], dtype=np.float32) # Direction of travel we want FEE params for
            d_prime, d = elevation.get_GET_depth('simple_flat_blade', M_r_MG[-1], dir_d)
            # OVERRIDE d_prime to be based on position only now to reduce EM dependence for reproducability test
            # TODO: Remove this line when ready to test with EM
            # d_prime = -obs['position'][1]
            # print("d_prime: {}, d: {}".format(d_prime, d))
            if s < map_startup_steps:
                # Have blade maintain be raised up and vehicle move forward to build map of the terrain
                # before engaging the blade
                a[0] = 1.0
                a[1] = 0.5
                controller.z_rel_last = a[1]
            elif s < map_startup_steps + controller_startup_steps:
                a = controller.get_action_no_adjustment(obs['velocity'][0], obs['position'], d_prime)
            else:
                if use_manual_control:
                    # Use manual control to increment the depth and velocity commands
                    curr_des = controller.get_desired()
                    curr_des[1] *= -1.0 # Invert the depth command for flipping keyboard control
                    new_des = env.get_keyboard_action(curr_des.copy())
                    new_des[1] *= -1.0 # Invert the depth command back
                    controller.set_desired(new_des)
                
                a = controller.get_action_velocity_controller(obs['velocity'][0], obs['position'], d_prime, randomize_command)
            
            a_full = env.get_full_action(a, input_action_type='relative')
            
            # The action a_full is applied at timestep s based on the state (obs) at timestep s, and will therefore affect the observation at timestep s+1
            recording_action[s]  = a_full
        
        # Input the pointclouds into the EM
        if not no_point_cloud:
            elevation.input_pointcloud('lidar_front', obs['lidar_front'], point_cloud_channels, C_MB, b_r_MB, Sigma_b_r_MB, Sigma_Theta_MB)
            elevation.input_pointcloud('lidar_rear', obs['lidar_rear'], point_cloud_channels, C_MB, b_r_MB, Sigma_b_r_MB, Sigma_Theta_MB)
        # Update the time layer and inflate the variance at the specified rate
        dt = (s - s0_var)/60.0
        if dt >= em_params.time_interval:
            # TODO: probably just have these functions combined in the future
            elevation.update_time(dt)
            elevation.update_variance(dt)
            s0_var = s
        # print("Blade X Position: {}".format(T_MG1[0,3]))
        FEE_em_params = None
        # Update the EM with blade movement either if the blade has moved a minimum distance or changed direction
        if (np.linalg.norm(T_MG1[:3,3] - T_MG0[:3,3]) > em_min_translation or # Ensuring the blade has moved a minimum distance
            np.sign(vx) != np.sign(vx0) or # Triggering a new sweep if the blade changes direction
            s == M-1 or  # Ensuring the last sweep is recorded
            s == map_startup_steps or  # Ensuring that the first sweep starts at map_startup_steps
            s - s0 + 1 >= em_max_GET_steps): # Ensuring that the the maximum length of a sweep is not exceeded
            n_steps = s - s0 + 1
            soil_nn_input = None
            if elevation.param.use_soil_property_estimation:
                # Form dictionary of input data for soil property estimation
                soil_nn_input = {}
                # Add the position, velocity, and action up to 60 steps back
                sample_len = elevation.dz.hparams['sample_len']
                start_step = max(0, s - (sample_len-1))
                soil_nn_input['position'] = recording_pos[start_step:s+1]
                soil_nn_input['velocity'] = recording_vel[start_step:s+1]
                soil_nn_input['cuttingForce'] = recording_force[start_step:s+1] # Only used for plotting force layer on map
                soil_nn_input['action'] = recording_action[start_step:s+1]
                # NOTE: When running live, previously the action at time s was not known until after this point
                # because the controller wasn't run until after the EM update. However, now the action is computed
                # before the EM update so that it can be used for soil property estimation. In a real ROS2 based deployment,
                # more care will need to be taken with regard to this timing.
            # TODO: Could modify input_GET_movement to track the history and decide when to update the map using min translation.
            # This would mean we could put the erosion model in the same function and not have to worry about the timing of calling it.
            FEE_em_params, surf_points_dict = elevation.input_GET_movement('simple_flat_blade', T_MG0, T_MG1, M_r_MG, n_steps, var_h, roll=0.0, soil_nn_input=soil_nn_input)
            if FEE_em_params is not None and s < map_startup_steps:
                    warnings.warn("FEE params are not being recorded before the map is built. {} < {} and this indicates blade terrain interaction prior to recording".format(s, map_startup_steps))
                    FEE_em_params = None # Force to None so that we don't try to estimate params
            elif s == map_startup_steps:
                pass
            elif FEE_em_params is not None:
                # Don't record 'T_OD' ore 'G0_D' as they are not used in the FEE calculations
                FEE_em_params.pop('T_OD', None)
                FEE_em_params.pop('G0_D', None)
                FEE_em_params['step'] = FEE_em_params['d_step'] + s0
                FEE_em_params.pop('d_step', None)
                recording_FEE_em_params = np.append(recording_FEE_em_params, FEE_em_params)
            # Update the blade transform
            T_MG0 = T_MG1.copy()
            M_r_MG = M_r_MG[-1:]
            s0 = s
            vx0 = vx

        if RECORD_MODE == 'record':
            obs, reward, done, info = env.step(a_full[[0,2]])
            if s % 5 == 0:
                if d is not None and d_prime is not None:
                    env.set_overlay_text('Cut Depth d_prime: {:.2f}, X Position: {:.2f}'.format(d_prime.item(), T_MG1[0,3].item()))
                else:
                    env.set_overlay_text('Cut Depth d_prime: N/A, X Position: {:.2f}'.format(T_MG1[0,3].item()))
        if EST_SOIL_PROPS and FEE_em_params is not None:
            # Now test computing soil properties
            # First must form dictionary of input data
            soil_nn_input = {}
            # Add the position, velocity, and action up to 60 steps back
            sample_len = 60 # TODO: Get from hparams model
            start_step = max(0, s - (sample_len-1))
            soil_nn_input['position'] = recording_pos[start_step:s+1]
            soil_nn_input['velocity'] = recording_vel[start_step:s+1]
            # TODO: Think about how to handle the action as it is delayed by 1 step when live if done above after GET sweep.
            soil_nn_input['action'] = recording_action[start_step:s+1]
            # The force is only included for plotting purposes as a comparison to the FEE Index
            # It is not a required input for the estimation at run time
            soil_nn_input['cuttingForce'] = recording_force[start_step:s+1]

            # soil_nn_input['position'] = recording_pos
            # soil_nn_input['velocity'] = recording_vel
            # # TODO: Think about how to handle the action as it is delayed by 1 step when live if done above after GET sweep.
            # soil_nn_input['action'] = recording_action

            # Add the FEE parameters
            em_metadata = copy.deepcopy(FEE_em_params)
            em_metadata['step'] -= start_step # Adjust for not passing the full pos, vel, action history
            soil_nn_input['em_metadata'] = [em_metadata]
            soil_nn_input['metadata'] = {}
            dataset = dz.deploy_dataset([soil_nn_input])
            dataloader = dz.deploy_dataloader(dataset)
            metadata = dz.deploy_step(next(iter(dataloader)))
            print(metadata)
    

    end = time.time()
    print ("Average FPS: {}".format(M/(end-start)))
    if RECORD_MODE in ['record', 'reprocess']:
        if RECORD_MODE == 'record':
            full_filename = filename
        elif RECORD_MODE == 'reprocess':
            full_filename = new_filename
            # Remove the old file if it exists
            if os.path.exists(full_filename):
                os.remove(full_filename)
        if recording_FEE_em_params.shape[0] == 0:
            warnings.warn("No FEE params were recorded. This is likely due to the soil being too hard or the blade not engaging the terrain.")
            return
        # elif recording_FEE_em_params['d_prime'].max() < min_cut_depth_to_record:
        #     warnings.warn("The blade did not engage the terrain. The maximum depth recorded was {}".format(recording_FEE_em_params['d'].max()))
        #     return
        else:
            np.savez_compressed(full_filename, position=recording_pos, velocity=recording_vel, cuttingForce=recording_force,
                                                surchargeForce=recording_surcharge, FEEForce=recording_FEE_force,
                                                lidar_front=recording_lidar_f, lidar_rear=recording_lidar_r,
                                                action=recording_action, em_metadata=recording_FEE_em_params, metadata=soil_metadata)
        # Get metadata dict using strange indexing data['metadata'][()] where data is the structure loaded using np.load()

    # Plot For debugging
    if PLOT:
        coloration_modes = ["elevation", "elevation", "std_dev", "elevation_loose", "c", "c_std", "phi", "phi_std",'gamma', 'gamma_std', 'delta', 'delta_std', 'c_a', 'c_a_std', 'time', "FEE_index", "FEE_index_std", 'd', 'MeanCuttingForceMag']
        # make array of same length as coloration_modes to indicate if the layer is compact or not
        compact_layers = [False for _ in range(len(coloration_modes))]
        compact_layers[1] = True
        # Update the FEE_index layer if it is in the coloration modes
        if "FEE_index" in coloration_modes or "FEE_index_std" in coloration_modes:
            elevation.update_plugin(layer_name='FEE_index')
        nrows = ncols = elevation.cell_n - 2
        # Get coordinates of the map
        center = np.zeros((3,1), dtype=np.float32)
        elevation.get_position(center)
        z = np.zeros((nrows, ncols), dtype=np.float32)
        loose = np.zeros((nrows, ncols), dtype=np.float32)
        elevation.get_map_with_name_ref("elevation", z)
        elevation.get_map_with_name_ref("elevation_loose", loose)
        compact = z - loose
        if flat_a_priori:
            z[z == map_z_init] = np.nan # Don't plot the initial map value
        for i, coloration_mode in enumerate(coloration_modes):
            take_sqrt = False
            if coloration_mode == "elevation":
                layer = z
            else:
                layer = np.zeros((nrows, ncols), dtype=np.float32)
                if coloration_mode == "std_dev":
                    layer_name = "variance"
                    take_sqrt = True
                else:
                    layer_name = coloration_mode
                    if "std" in coloration_mode:
                        layer_name = layer_name.replace("_std", "_var")
                        take_sqrt = True
                elevation.get_map_with_name_ref(layer_name, layer)
                if take_sqrt:
                    layer = np.sqrt(layer)

            layer_color_rng = [None, None]
            layer_truth_str = None
            if coloration_mode == "c":
                layer_truth_str = "c= {:.0f} Pa".format(soil_metadata['soil_cohesion'])
            elif coloration_mode == "phi":
                layer_truth_str = "phi= {:.2f} rad.".format(soil_metadata['soil_internal_friction_angle'])
            elif coloration_mode == "FEE_index_std":
                # TODO: need to find a way to get ranges set in the neural network for plotting or just reproduce here
                layer_color_rng = [0.0, 40.0e3] # 36 kPa is the max FEE force magnitude of the machine
            
            # Debugging coordinate frames of plots. Leaving for future reference
            # Mark edges of map
            # layer[0,:] = 0.1
            # layer[-1,:] = 0.4
            # # Mark center 
            # if elevation.param.cell_n % 2 == 0:
            #     layer[nrows//2-1,:] = 0.1
            #     layer[nrows//2,:] = 0.2
            # elif elevation.param.cell_n % 2 == 1:
            #     layer[nrows//2,:] = 0.3
            # # nOw mark the start point of the blade at blade_x
            # if options is None:
            #     options = {}
            #     options['blade_x'] = -7.0
            # start_x_ind = int((options['blade_x'] - center[0,0]) / elevation.resolution + 0.5*elevation.param.cell_n)
            # if start_x_ind >= 0 and start_x_ind < ncols:
            #     layer[start_x_ind,:] = 0.5
            if compact_layers[i]:
                elev = compact
                elev_name = "Compact Elevation"
            else:
                elev = z
                elev_name = "Elevation"
            bar_elev_map_plot(elev, elev_name, layer, coloration_mode, nrows, elevation.resolution, center, scale_mode="equal", layer_truth_str=layer_truth_str, colormap='viridis', layer_color_rng=layer_color_rng)
            # surf_elev_map_plot(z, layer, nrows, elevation.resolution, center, scale_mode="equal")
            # surf_elev_map_plot_pretty(z, layer, coloration_mode, nrows, elevation.resolution, center, scale_mode="equal")
        # Set value of corners to 0.1 and -0.1 to make sure we can interpret the plot axes properly
        # map_data[0:10,0:2] = 0.1
        # map_data[0:2,0:10] = -0.1
        # plt.imshow(map_data)

        if RECORD_MODE in ['record', 'reprocess']:
            # Load the log that we just recorded or reprocessed
            data = FEE.load_log_data(full_filename)
            em_metadata = data['em_metadata'][()]
        elif RECORD_MODE == 'playback_one':
            # Override the data with the FEE params from EM 
            data = dict(data)
            em_metadata=recording_FEE_em_params

        # Plotting
        # TODO: Add plot for estimated FEE params and forces
        FEE.plot_FEE_param_comparison(data, em_metadata, window_len=vel_filter_window, override_sq=True, s_q=1.0) # vel_scaling=True, override_sq=True, s_q=0.5)
        # FEE.plot_FEE_vs_measured(data)
        # FEE.plot_FEE_vs_measured(data, use_EM=True, em_metadata=em_metadata)
        # FEE.plot_forces(data)
        FEE.plot_positions(data)
        # FEE.plot_velocities(data)
        # FEE.plot_depth(data)
        plt.show()

def reprocess_run(em_params, filename, new_filename, seed=None, PLOT=False, flat_a_priori=False, no_point_cloud=False):
    record_run(0, None, None, em_params, None, filename, None, seed=seed, PLOT=PLOT, RECORD_MODE='reprocess', new_filename=new_filename,flat_a_priori=flat_a_priori, no_point_cloud=no_point_cloud)

def playback_one_run(em_params, filename, seed=None, PLOT=False, flat_a_priori=False, no_point_cloud=False):
    record_run(0, None, None, em_params, None, filename, None, seed=seed, PLOT=PLOT, RECORD_MODE='playback_one', flat_a_priori=flat_a_priori, no_point_cloud=no_point_cloud)

import re

def parse_filename(filename):
    # Define the regex pattern
    pattern = r"_soil-(?P<soil_type>Clay|Sand|Loam|Gravel)_rd-(?P<relative_density>\d+(\.\d+)?)_depth-(?P<cut_depth>\d+\.\d+)_vel-(?P<forward_velocity>\d+\.\d+)_\d{4}-\d{2}-\d{2}--\d{4}\.\d{2}\.npz"
    
    # Search for the pattern in the filename
    match = re.search(pattern, filename)
    
    if match:
        # Extract the values using named groups
        soil_type = match.group('soil_type')
        relative_density = float(match.group('relative_density'))
        cut_depth = float(match.group('cut_depth'))
        forward_velocity = float(match.group('forward_velocity'))
        
        return soil_type, relative_density, cut_depth, forward_velocity
    else:
        raise ValueError("Filename does not match the expected pattern")

if __name__== "__main__":
    # Configure the Recording. Either 'record', 'record_one', 'reprocess', or 'playback_one'
    RECORD_MODE = 'playback_one'
    use_manual_control = True
    flat_a_priori = False
    no_point_cloud = False
    PLOT = True # Plotting for Debugging
    # DIR_NAME = 'data_mapping/EM_Dataset_July27_debug'
    DIR_NAME = 'data_mapping/EM_Soil_Prop_Map_Aug26_debug'

    # EM Parameters
    em_params = get_em_params(em_config_name='vortex_simple_blade')
    N = 60 * 6 # 15 seconds

    # Configure the seeds for reproducibility
    rnd_seed = 3
    # rnd_seed = None # TODO: SET TO None for dataset recording
    # WARNING: EM does not seem to be able to be made reproducible currently. IDK what the source of this is.
    # This affects the controller as well because it uses the EM to get the depth of cut.
    # For flat ground the blade z pos can be used in place of d_prime, (see action selection in record_run)

    # For reprocessing
    file_start_number = 1
    # playback_one_filename = 'Layer_full_60den_at_-3-1_cleanedupv0_soil-Loam_rd-10_depth-0.1_vel-0.76_2024-08-30--1347.58.npz'
    # playback_one_filename = 'Layer_full_60den_at_-3-1_cleanedupv0_soil-Loam_rd-10_depth-0.1_vel-0.76_2024-08-30--1347.58.npz'
    # playback_one_filename = 'Layer_full_60den_at_-3-1_cleanedupv2_.2depth_manual_soil-Loam_rd-10_depth-0.2_vel-0.76_2024-08-30--1404.03.npz'
    playback_one_filename = '.1depth_rnd_terr_small_layer-3to-2v0_soil-Loam_rd-10_depth-0.1_vel-0.76_2024-08-30--1657.45.npz' # Ok for rnd terrain
    # playback_one_filename = '.1depth_rnd_terr_small_layer-3to-2v1_soil-Loam_rd-10_depth-0.1_vel-0.76_2024-08-30--1703.03.npz' # Not great
    playback_one_filename = 'actually_flat_-3_to_-1_60_layer_manual_w_reverse_scan_v0_soil-Loam_rd-10_depth-0.1_vel-0.76_2024-09-09--2126.44.npz'
    # playback_one_filename = 'actually_flat_-3_to_-1_60_layer_manual_no_reverse_scan_v0_soil-Loam_rd-10_depth-0.1_vel-0.76_2024-09-24--1610.05.npz'
    if RECORD_MODE == 'reprocess':
        NEW_DIR_NAME = DIR_NAME+'_reprocessed'
        if not os.path.exists(NEW_DIR_NAME):
            os.makedirs(NEW_DIR_NAME)
        else:
            warnings.warn("Directory {} already exists. Files will be overwritten".format(NEW_DIR_NAME))
        # Get all the files in the directory
        files = os.listdir(DIR_NAME)
        # Get the files in order
        files.sort()
        I = len(files)
        i = file_start_number - 1
        for filename in files[file_start_number-1:]:
            soil_type, relative_density, cut_depth, forward_velocity = parse_filename(filename)
            filename = DIR_NAME + '/' + filename
            data = FEE.load_log_data(filename)
            print("----------------------------------")
            print("Reprocessing Trial with Soil Type: {}, Relative Density: {}, Cut Depth: {}, Forward Velocity: {}".format(soil_type, relative_density, cut_depth, forward_velocity))
            print("Reprocessing: {}".format(filename))
            print("Trial {}/{} = {:.2f}%".format(i+1, I, (i+1)/I*100))
            # Parse string filename to replace DIR_NAME with NEW_DIR_NAME
            # TODO: Resume work here once we have a file recorded
            new_filename = filename.replace(DIR_NAME, NEW_DIR_NAME)
            reprocess_run(em_params, filename, new_filename, seed=rnd_seed, PLOT=PLOT, flat_a_priori=flat_a_priori, no_point_cloud=no_point_cloud)
            print("Reprocessed: {}".format(new_filename))
            print("----------------------------------")
            i += 1
    elif RECORD_MODE == 'playback_one':
        playback_one_filename = DIR_NAME + '/' + playback_one_filename
        soil_type, relative_density, cut_depth, forward_velocity = parse_filename(playback_one_filename)
        print("----------------------------------")
        print("Playback Trial with Soil Type: {}, Relative Density: {}, Cut Depth: {}, Forward Velocity: {}".format(soil_type, relative_density, cut_depth, forward_velocity))
        print("Playback: {}".format(playback_one_filename))
        playback_one_run(em_params, playback_one_filename, seed=rnd_seed, PLOT=True, flat_a_priori=flat_a_priori, no_point_cloud=no_point_cloud)
        print("Played Back: {}".format(playback_one_filename))
        print("----------------------------------")
    elif RECORD_MODE == 'record' or RECORD_MODE == 'record_one':
        # Setup The Environment
        env = gym.make('simple-blade-v0')
        # mode = None
        mode = 'human_vortex'
        plt.ioff()
        # env.render(mode)
        # DIR_NAME = 'data_mapping/debug_dataset'
        if not os.path.exists(DIR_NAME):
            os.makedirs(DIR_NAME)
        TRIAL_NAME_PREFIX = 'actually_flat_-3_to_-1_60_layer_manual_no_reverse_scan_v0'
        randomize_hm = False
        randomize_slope = False
        slope_range = {'low': [-0.1, -0.1], 'high':[0.1, 0.1]}
        insert_obstacle = None
        obstacle_position = np.array([0.0,0.0]) # Make None to randomize position
        randomize_z_start = False
        blade_x = -7.0
        randomize_x_start = False
        blade_vx = 0.0
        particle_config = 'Enable' # allowing merging!
        FEE_compatible = True
        allow_reverse = use_manual_control # Allow reverse for manual control
        insert_soil_layer = True

        randomize_command = False # Set to false for debugging controller

        # Define parameter ranges
        soil_types = ["Sand", "Clay", "Loam", "Gravel"]
        relative_densities = list(range(0, 101, 10))
        cut_depths = [round(x, 2) for x in np.arange(0.05, 0.31, 0.05)]
        forward_velocities = [round(x, 2) for x in np.arange(0.3, 1.1, 0.23)]

        # For resuming interrupted trials
        start_soil_type = "Loam"
        start_relative_density = 10
        start_cut_depth = 0.1
        start_forward_velocity = 0.76
        start = True # Set to False to start at the start_ params
        if RECORD_MODE == 'record_one':
            soil_types = [start_soil_type]
            relative_densities = [start_relative_density]
            cut_depths = [start_cut_depth]
            forward_velocities = [start_forward_velocity]
            start =  False # Shouldn't matter

        i = 0
        I = len(soil_types) * len(relative_densities) * len(cut_depths) * len(forward_velocities)
        # Loop through all parameter combinations
        for cut_depth in cut_depths:
            for relative_density in relative_densities:
                for soil_type in soil_types:
                    for forward_velocity in forward_velocities:
                        # For resuming interrupted trials
                        if start == False and \
                        soil_type == start_soil_type and \
                        relative_density == start_relative_density and \
                        cut_depth == start_cut_depth and \
                        forward_velocity == start_forward_velocity:
                            start = True
                        elif start == False:
                            i += 1
                            continue
                        # else: # start == True
                        controller = BulldozerBladeController(forward_velocity, cut_depth, allow_reverse=allow_reverse)
                        timestr = time.strftime("%Y-%m-%d--%H%M.%S")
                        configstr = "_soil-{}_rd-{}_depth-{}_vel-{}_".format(soil_type, relative_density, cut_depth, forward_velocity)
                        filename = DIR_NAME+"/"+TRIAL_NAME_PREFIX + configstr + timestr + ".npz"
                        # Parse filename to pull out soil_type, relative_density, cut_depth, forward_velocity

                        print("----------------------------------")
                        print("Starting Trial with Soil Type: {}, Relative Density: {}, Cut Depth: {}, Forward Velocity: {}".format(soil_type, relative_density, cut_depth, forward_velocity))
                        print("Filename: {}".format(filename))
                        print("Trial {}/{} = {:.2f}%".format(i+1, I, (i+1)/I*100))
                        print("----------------------------------")
                        options = dict(
                            randomize_hm=randomize_hm,
                            randomize_slope=randomize_slope,
                            slope_range=slope_range,
                            insert_obstacle=insert_obstacle, 
                            obstacle_position=obstacle_position,  
                            blade_x=blade_x, 
                            blade_vx=blade_vx,
                            randomize_z_start=randomize_z_start,
                            randomize_x_start=randomize_x_start, 
                            plot_hm=False,
                            soil_type=soil_type,
                            init_rel_density=relative_density,
                            particle_config=particle_config,
                            FEE_compatible=FEE_compatible,
                            insert_soil_layer=insert_soil_layer)
                        target_commands = np.array([forward_velocity, cut_depth])
                        # TODO: Remove mode and put into options
                        record_run(N, env, options, em_params, controller, filename, mode, seed=rnd_seed, PLOT=PLOT, randomize_command=randomize_command, use_manual_control=use_manual_control, flat_a_priori=flat_a_priori, no_point_cloud=no_point_cloud)
                        # Print percentage completion and number of trials
                        i += 1
                        debug = 0

        env.close()

    debug = 0
        # Be nice to yourself. You are doing a good job. :)