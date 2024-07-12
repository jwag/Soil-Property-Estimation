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
import FEE

from elevation_mapping_cupy.parameter import Parameter
from elevation_mapping_cupy.elevation_mapping import ElevationMap
from elevation_mapping_cupy.plot_utils import surf_elev_map_plot_pretty, bar_elev_map_plot, surf_elev_map_plot

import cupy as cp

xp = cp
# Not sure if I need the below lines
# pool = cp.cuda.MemoryPool(cp.cuda.malloc_managed)
# cp.cuda.set_allocator(pool.malloc)

alpha_ = None
rho_ = None
depth_x_offset_ = None
depth_z_offset_ = None
d_prime_offset_ = None
def set_blade_depth_calc_params(alpha, rho, depth_x_offset, depth_z_offset, d_prime_offset):
    # Set the global variables for the blade depth calculation
    global alpha_, rho_, depth_x_offset_, depth_z_offset_, d_prime_offset_
    alpha_ = alpha
    rho_ = rho
    depth_x_offset_ = depth_x_offset
    depth_z_offset_ = depth_z_offset
    d_prime_offset_ = d_prime_offset

def project_blade_depth(pos_x, pos_z, em_FEE_max_projection_dist):
    # Obtain the blade depth wrt horizontal, d_prime, (for control purposes), and d,  using the last known surface fit parameters
    # TODO: modify this to handle varying blade angle (need to rework math as it assumes fixed rho)
    global alpha_, rho_, depth_x_offset_, depth_z_offset_, d_prime_offset_
    if alpha_ is None or rho_ is None or depth_x_offset_ is None or depth_z_offset_ is None or d_prime_offset_ is None:
        # warnings.warn("Blade depth parameters not set. Please call set_blade_depth_calc_params() before calling get_blade_depth()")
        return None, None
    else:
        dist = math.sqrt((pos_x - depth_x_offset_)**2 + (pos_z - (depth_z_offset_ + d_prime_offset_))**2)
        if dist > em_FEE_max_projection_dist:
            # If the distance is too far, don't project the depth
            return None, None
    # Return d_prime given the assumed surface and current position
    d_prime = np.tan(alpha_) * (pos_x - depth_x_offset_) + (d_prime_offset_ + depth_z_offset_ - pos_z)
    d = d_prime * math.sin(rho_)/math.sin(rho_-alpha_)
    return d_prime, d


if __name__== "__main__":
    # Configure the Recording. Either 'record', 'plot', or 'playback'
    RECORD_MODE = 'playback'
    DIR_NAME = 'data_mapping/EM_FEE_comparison'
    # TRIAL_NAME = 'debug_clay_newFEE_rd90_real_lidar'
    # TRIAL_NAME = 'SlopedX_Loam_50rd_run_0'
    # TRIAL_NAME = 'SlopedXY_Loam_50rd_run_0'
    # TRIAL_NAME = 'SlopedXY_Clay_50rd_run_0'
    # TRIAL_NAME = 'SlopedXY_RandomHM_Clay_50rd_run_0'
    # TRIAL_NAME = 'SlopedXY_RandomHM_Clay_50rd_run_1'
    # Seeds all 123 if not specified
    # TRIAL_NAME = 'SlopedX_Clay_50rd_run_0'
    # TRIAL_NAME = 'SlopedXY_Clay_50rd_run_0'
    # TRIAL_NAME = 'SlopedXY_Sand_10rd_run_0_seed_124'
    # TRIAL_NAME = 'SlopedXY_Sand_10rd_run_0_seed_125' # changed minz limit temporarily
    # TRIAL_NAME = 'SlopedXY_Gravel_60rd_run_0_seed_126'
    # TRIAL_NAME = 'SlopedXY_RndTerr_Gravel_60rd_run_0_seed_127'
    # TRIAL_NAME = 'SlopedXY_RndTerr_Loam_70rd_run_0_seed_128' # backwards issues with incorrect normals from env
    # TRIAL_NAME = 'SlopedXY_RndTerr_Loam_80rd_run_0_seed_130'
    # TRIAL_NAME = 'SlopedXY_RndTerr_Loam_40rd_run_0_seed_130' # changed minz to -.6 again
    # TRIAL_NAME = 'SlopedXY_RndTerr_yaw_10_Loam_40rd_run_0_seed_130'
    # TRIAL_NAME = 'SlopedXY_RndTerr_yaw_40_Loam_70rd_run_0_seed_130' # revealed error in angle calcs due to wrong blade plane origin
    ########################################
    # TRIAL_NAME = 'Flat_Loam_50rd_run_0_seed_123'
    # TRIAL_NAME = 'Flat_Clay_10rd_run_0_seed_123' 
    # TRIAL_NAME = 'SlopedX_Loam_50rd_run_0_seed_123' # angles are less good than when flat (1.4 deg error ish)
    TRIAL_NAME = 'SlopedX_Loam_50rd_run_0_seed_122' # 1.7 deg error on angles
    # TRIAL_NAME = 'Yaw-20_Loam_50rd_run_0_seed_122' # Also has roll issue
    # TRIAL_NAME = 'Yaw-20_Roll-3.6_Loam_50rd_run_0_seed_122' # Approximately fixed roll issue
    # TRIAL_NAME = 'SlopedXY-Yaw-20_Roll-3.6_Loam_50rd_run_0_seed_122'
    # TRIAL_NAME = 'Roll-30-Yaw-5.7_Loam_50rd_run_0_seed_122' # shows some issues with depth calc (due to poor averaging)
    # TRIAL_NAME = 'Flat_Yaw-30-Roll-5.7_Loam_50rd_run_0_seed_122' # testing out move_dir
    ########Added d_prime calculation########
    # TRIAL_NAME = 'test_d_prime_calc'
    # TRIAL_NAME = 'Flat_Loam_50rd_run_1_seed_122' # testing out w calc
    # TRIAL_NAME = 'Flat_Loam_50rd_run_3_seed_122' # test swell
    # TRIAL_NAME = 'Flat_Loam_50rd_run_4_seed_122' # test swell with NO particle merge
    if RECORD_MODE in ['plot', 'playback']:
        timestr = ''
        trial_num = 0
        # Load the data
        filename = DIR_NAME+"/"+TRIAL_NAME+"-"+timestr
        full_filename = filename + '_' + str(trial_num) + '.npz'
        data = np.load(full_filename, allow_pickle=True)
    # Configure the seeds
    rnd_seed = 122
    em_seed = rnd_seed
    env_seed = rnd_seed
    # Configure Elevation Mapping
    RUN_EM = True
    assert not (RECORD_MODE == 'playback' and RUN_EM == False), "Cannot playback without running Elevation Mapping"
    
    if RUN_EM and RECORD_MODE != 'plot':
        # Get the directory of the script
        # Which should be located at: ws_dir/test_mapping.py
        script_dir = os.path.dirname(os.path.realpath(__file__))
        config_dir = os.path.join(script_dir, 'elevation_mapping_cupy', 'elevation_mapping_cupy', 'config')
        # Navigate down to the core config directory
        # located here: ws_dir/elevation_mapping_cupy/elevation_mapping_cupy/config/core/plugin_config.yaml
        core_dir = os.path.join(config_dir, 'core')
        # Navigate down to the directory for the vortex_simple_blade platform
        vortex_simple_blade_dir = os.path.join(config_dir, 'setups', 'vortex_simple_blade')
        xp.random.seed(em_seed)
        param = Parameter(
            use_chainer=False, weight_file=os.path.join(core_dir, "weights.dat"), plugin_config_file=os.path.join(vortex_simple_blade_dir, "plugin_config.yaml"),
        )
        param.load_from_yaml(os.path.join(vortex_simple_blade_dir, "parameters.yaml"))
        param.load_from_yaml(os.path.join(vortex_simple_blade_dir, "sensor_parameters.yaml"))
        param.update()
        em_FEE_max_projection_dist = 0.5 # Maximum distance to extrapolate FEE params generation from last valid em data
        em_min_translation = param.resolution # we can safely say that param.resolution is fine because our grid is oriented with the movement of the blade
        if em_min_translation < param.resolution * np.sqrt(2.0) :
            warnings.warn("Minimum translation distance is less sqrt(2) times than the resolution of the map. This could cause FEE width and surcharge calculation issues.")
            # em_min_translation = param.resolution
        # Sigma_b_r_MB = xp.eye(3,3)*0.1
        # Sigma_Theta_MB = xp.eye(3,3)*0.1
        Sigma_b_r_MB = xp.zeros((3,3))
        Sigma_Theta_MB = xp.zeros((3,3))
        elevation = ElevationMap(param)
        flat_a_priori = False
        if flat_a_priori:
            # Initialize map to have a zero elevaiton everywere
            corner = param.true_map_length/2.0
            map_z_init = 0.0
            init_points = xp.array([[corner,-corner,map_z_init], [corner,corner,map_z_init], [-corner,corner,map_z_init], [-corner,-corner,map_z_init]])
            elevation.initialize_map(init_points, method="linear")
            # elevation.elevation_map[0,:,0:5] = 0.3
        channels = ["x", "y", "z"] + param.additional_layers
        print(channels)

    ##############

    # Configure the Simulation
    if RECORD_MODE == 'record':
        env = gym.make('simple-blade-v0')
        # mode = 'human_matplotlib'
        mode = 'human_vortex'
        # mode = None
        plt.ioff()
        # env.render(mode)
        no_timestamp = True
        randomize_hm = False
        randomize_slope = False
        # slope_range = {'low': [-0.25, 0], 'high':[0.25, 0]}
        slope_range = {'low': [-0.25, -0.25], 'high':[0.25, 0.25]}
        insert_obstacle = None
        obstacle_position = np.array([0.0,0.0]) # Make None to randomize position
        randomize_z_start = False
        plot_hm = False
        blade_x = None
        blade_vx = 0.0
        soil_type = 'Loam'
        init_rel_density = 50.0
        particle_config = 'Enable'
        FEE_compatible = True
        num_trials = 1
        H = 600
        # A single trial is composed of multiple episodes that get recorded seprately
        episodes_per_trial = 1
        N = H * episodes_per_trial
        if not os.path.exists(DIR_NAME):
            os.makedirs(DIR_NAME)
    elif RECORD_MODE == 'playback':
        # Only playing back 1 trial at a time
        num_trials = 1  
    

    if RECORD_MODE in ['record', 'playback']:
        # Perform multiple trials
        for i in range (num_trials):
            # plt.ion()
            if RECORD_MODE == 'record':
                if no_timestamp:
                    timestr = ''
                else:
                    timestr = time.strftime("%Y-%m-%d--%H%M.%S")
                filename = DIR_NAME+"/"+TRIAL_NAME+"-"+timestr
                options = dict(
                    randomize_hm=randomize_hm,
                    randomize_slope=randomize_slope,
                    slope_range=slope_range,
                    insert_obstacle=insert_obstacle, 
                    obstacle_position=obstacle_position,  
                    blade_x=blade_x, 
                    blade_vx=blade_vx,
                    randomize_z_start=randomize_z_start, 
                    plot_hm=plot_hm,
                    soil_type=soil_type,
                    init_rel_density=init_rel_density,
                    particle_config=particle_config,
                    FEE_compatible=FEE_compatible)
                obs = env.reset(seed=env_seed, options=options)
                env.render(mode)
                # Setup Recording variables
                a_last = env.start_cmd # Initialize with random command
                a_last[1] = a_last[1] + obs['position'][1] #Turn relative z command into absolute
                a_full = env.get_full_action(a_last)
                recording_pos = np.zeros((N,)+obs['position'].shape, dtype=np.float32)
                recording_vel = np.zeros((N,)+obs['velocity'].shape, dtype=np.float32)
                recording_force = np.zeros((N,)+obs['cuttingForce'].shape, dtype=np.float32)
                recording_surcharge = np.zeros((N,)+obs['surchargeForce'].shape, dtype=np.float32)
                recording_FEE_force = np.zeros((N,)+obs['FEEForce'].shape, dtype=np.float32)
                # recording_depth = np.zeros((N,)+obs['depthImage'].shape, dtype=np.float32)
                recording_lidar_f = np.zeros((N,)+obs['lidar_front'].shape, dtype=np.float32)
                recording_lidar_r = np.zeros((N,)+obs['lidar_rear'].shape, dtype=np.float32)
                recording_action = np.zeros((N,)+a_full.shape, dtype=np.float32)
                soil_metadata = env.soil_metadata
            elif RECORD_MODE == 'playback':
                N = data['position'].shape[0]
                soil_metadata = data['metadata'][()]

            if RUN_EM:
                # Initialize the EM metadata recording
                recording_FEE_em_params = {}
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
                var_h = 0.05 # Should come from uncertainty in the blade position in the z direction
                T_BG0 = soil_metadata['T_chassis_to_blade']
                blade_z_offset = soil_metadata['blade_z_offset']

            # Start the trial
            print("Starting Trial {}".format(i))
            if RECORD_MODE == 'record':
                time.sleep(1)
            start = time.time()
            # step_start = start
            s0 = 0
            d_prime = None
            d = None
            for s in range(N):
                # start = time.time()
                if RECORD_MODE == 'record':
                    recording_pos[s]  = obs['position']
                    recording_vel[s] = obs['velocity']
                    recording_force[s] = obs['cuttingForce']
                    # recording_depth[s] = obs['depthImage']
                    recording_surcharge[s] = obs['surchargeForce']
                    recording_FEE_force[s] = obs['FEEForce']
                    recording_lidar_f[s] = obs['lidar_front']
                    recording_lidar_r[s] = obs['lidar_rear']
                elif RECORD_MODE == 'playback':
                    obs = {'position': data['position'][s], 'velocity': data['velocity'][s], 'cuttingForce': data['cuttingForce'][s],
                    'surchargeForce': data['surchargeForce'][s], 'FEEForce': data['FEEForce'][s], 'lidar_front': data['lidar_front'][s],
                    'lidar_rear': data['lidar_rear'][s]}
                
                if RUN_EM:
                    # Extract the transformation matrix from the environment
                    T_MB = get_chassis_transform(obs['position'])
                    C_MB = T_MB[0:3,0:3]
                    b_r_MB = T_MB[0:3,3]
                    # Test transfomrs
                    # make homogenous coordinates for lidar obs
                    # lidar_front_hm = np.concatenate((obs['lidar_front'], np.ones((obs['lidar_front'].shape[0],1))), axis=1)
                    # lidar_rear_hm = np.concatenate((obs['lidar_rear'], np.ones((obs['lidar_rear'].shape[0],1))), axis=1)
                    # # Transform the lidar points to the map frame
                    # lidar_front_map = np.dot(T_MB@T_BF, lidar_front_hm.T).T
                    # lidar_rear_map = np.dot(T_MB@T_BR, lidar_rear_hm.T).T
                    elevation.input_pointcloud('lidar_front', obs['lidar_front'], channels, C_MB, b_r_MB, Sigma_b_r_MB, Sigma_Theta_MB)
                    elevation.input_pointcloud('lidar_rear', obs['lidar_rear'], channels, C_MB, b_r_MB, Sigma_b_r_MB, Sigma_Theta_MB)
                    T_MG1 = get_blade_transform(obs['position'],T_BG0, blade_z_offset)
                    if T_MG0 is None:
                        # Initialize the blade transform
                        T_MG0 = T_MG1.copy()
                    elif np.linalg.norm(T_MG1[:3,3] - T_MG0[:3,3]) > em_min_translation:
                        if s > 428:
                            debug=1
                        FEE_em_params = elevation.input_GET_movement('simple_flat_blade', T_MG0, T_MG1, var_h, roll=0.0)
                        # s_avg = s0
                        # x_avg = T_MG0[0,3]
                        # z_avg = T_MG0[2,3]
                        s_avg = round((s- s0)/2.0 + s0 + 0.001) # Round up to the nearest integer with the 0.001 as a hack to avoid rounding down at .5
                        # s to use for setting the fee step. We want it to be the avg for when the em returns valid params,
                        # otherwise we use the current step as we are using interpolation
                        s_record = s_avg 
                        x_avg = (T_MG1[0,3] - T_MG0[0,3])/2.0 + T_MG0[0,3]
                        z_avg = (T_MG1[2,3] - T_MG0[2,3])/2.0 + T_MG0[2,3]
                        # Use current position to project the blade depth
                        d_prime, d = project_blade_depth(T_MG1[0,3], T_MG1[2,3], em_FEE_max_projection_dist)
                        # d_prime, d = project_blade_depth(x_avg, z_avg, em_FEE_max_projection_dist)
                        # TODO: Set up max travel dist for using old surface to get depth of cut and alpha etc.
                        if FEE_em_params is None:
                            if not (recording_FEE_em_params == {} or d_prime is None):
                                # FEE_em_params =  {"alpha": np.array(0.0), "rho": np.array(80*np.pi/180), "d": np.array(0.0), "w":np.array(3.164), "Q": np.array(0.0), "d_prime": np.array(0.0)}
                                FEE_em_params = {}
                                for key in recording_FEE_em_params.keys():
                                    if key == 'step':
                                        continue
                                    FEE_em_params[key] = recording_FEE_em_params[key][-1:]
                                # Set the step to the current step as we are extrapolating the FEE params from the current xy pos
                                s_record = s
                                # Override depth of cut with calculated values from last known surface
                                FEE_em_params['d_prime'] = np.array([d_prime])
                                FEE_em_params['d'] = np.array([d])
                        else:
                            # Update the blade depth calculation parameters
                            # TODO: Make this work with the blade angle and with the current translational direction of the vehicle not just assumed to be in the x direction
                            set_blade_depth_calc_params(FEE_em_params['alpha'], FEE_em_params['rho'], x_avg, z_avg, FEE_em_params['d_prime'])
                        if FEE_em_params is not None:
                            if recording_FEE_em_params == {}:
                                for key in FEE_em_params:
                                    recording_FEE_em_params[key] = FEE_em_params[key][None]
                                recording_FEE_em_params['step'] = np.array([s_record])
                            else:
                                for key in FEE_em_params.keys():
                                    recording_FEE_em_params[key] = np.hstack((recording_FEE_em_params[key], FEE_em_params[key]))
                                recording_FEE_em_params['step'] = np.hstack((recording_FEE_em_params['step'], s_record))
    
                        # Update the blade transform
                        T_MG0 = T_MG1.copy()
                        s0 = s
                        # i0 = recording_FEE_em_params['step'].shape[0]
                    if recording_FEE_em_params != {} and recording_FEE_em_params['step'].shape != recording_FEE_em_params['d'].shape:
                        debug=1
                    # check to see if the recording_FEE_em_params['step'] is unique
                    if recording_FEE_em_params != {} and len(np.unique(recording_FEE_em_params['step'])) != recording_FEE_em_params['step'].shape[0]:
                        debug=1
                    # elif d_prime is not None:
                    #     for key in recording_FEE_em_params.keys():
                    #             recording_FEE_em_params[key] = np.hstack((recording_FEE_em_params[key], recording_FEE_em_params[key][-1]))
                    #     # Override step and depth of cut    
                    #     recording_FEE_em_params['step'][-1] = s
                    #     recording_FEE_em_params['d_prime'][-1] = d_prime
                    #     recording_FEE_em_params['d'][-1] = d

                if RECORD_MODE == 'record':
                    a = env.get_keyboard_action(a_last)
                    # a = env.action_space.sample() # override with random action
                    # a = [1.5,0.05] # override with constant vel
                    a_full = env.get_full_action(a)
                    # Debugging the swept volume
                    # WARNING: a_full[1] is not accurate and set to a large value to indicate that
                    # a_full = np.array([1.0,100,0.5])
                    # if s >100:
                    #     a_full = np.array([1.0,100,-0.1])
                    recording_action[s]  = a_full
                    # Note: it is important to use a copy here otherwise we end up shifting the control
                    # signal by 1 timestep backward essentially adding a delay in the system
                    a_last = a.copy()
                    #start = time.time()
                    obs, reward, done, info = env.step(a_full[[0,2]])
                    env.render(mode)
                    # end = time.time()
                    # print ("Freq for step: {}".format(1/(end-start)))
                    if s % 5 == 0:
                        # env.render(mode)
                        # metadata = env.soil_metadata
                        # phi = metadata['soil_internal_friction_angle']
                        # c = metadata['soil_cohesion']
                        # gamma = metadata['soil_moist_unit_weight']
                        # delta = metadata['soil_tool_friction_angle'] # TODO: Fix typo in metadata
                        # c_a = metadata['soil_tool_adhesion']
                        # alpha = 0.0
                        # rho = (90-metadata['blade_angle_deg'])*math.pi/180
                        # w = metadata['tool_width']
                        # soil_surface_height = metadata['cut_depth_offset']
                        # d = -(obs['position'][3] - soil_surface_height) * math.sin(rho)/math.sin(rho-alpha) # TODO: Fix the index here
                        # Only minimal movement. Update depth of cut
                        env.set_overlay_text('Cut Depths d: {}, d_prime: {}'.format(d, d_prime))

                # step_end = time.time()
                # print ("Freq for step: {}".format(1/(step_end-step_start)))
                # step_start = step_end

        end = time.time()
        print ("Freq for trial: {}".format(N/(end-start)))
        if RECORD_MODE == 'record':
            # Break trial into episodes and save them separately
            for i in range(episodes_per_trial):
                full_filename = filename + '_' + str(i) + '.npz'
                steps = np.arange(i*H,(i+1)*H)
                np.savez_compressed(full_filename, position=recording_pos[steps], velocity=recording_vel[steps], cuttingForce=recording_force[steps],
                                                surchargeForce=recording_surcharge[steps], FEEForce=recording_FEE_force[steps], #depth=recording_depth[steps],
                                                lidar_front=recording_lidar_f[steps], lidar_rear=recording_lidar_r[steps],
                                                action=recording_action[steps], em_metadata=recording_FEE_em_params, metadata=env.soil_metadata)
                # Get metadata dict using strange indexing data['metadata'][()] where data is the structure loaded using np.load()
            # plt.ioff()
            env.render(mode)

        # Elevation Mapping Plot
        if RUN_EM:
            coloration_modes = ["elevation", "variance", "elevation_loose"]
            nrows = ncols = elevation.cell_n - 2
            # Get coordinates of the map
            center = np.zeros((3,1), dtype=np.float32)
            elevation.get_position(center)
            z = np.zeros((nrows, ncols), dtype=np.float32)
            elevation.get_map_with_name_ref("elevation", z)
            if flat_a_priori:
                z[z == map_z_init] = np.nan # Don't plot the initial map value
            for coloration_mode in coloration_modes:
                if coloration_mode == "elevation":
                    layer = z
                else:
                    layer = np.zeros((nrows, ncols), dtype=np.float32)
                    elevation.get_map_with_name_ref(coloration_mode, layer)

                bar_elev_map_plot(z, layer, coloration_mode, nrows, elevation.resolution, center, scale_mode="equal")
                # surf_elev_map_plot(z, layer, nrows, elevation.resolution, center, scale_mode="equal")
                # surf_elev_map_plot_pretty(z, layer, coloration_mode, nrows, elevation.resolution, center, scale_mode="equal")
            # Set value of corners to 0.1 and -0.1 to make sure we can interpret the plot axes properly
            # map_data[0:10,0:2] = 0.1
            # map_data[0:2,0:10] = -0.1
            # plt.imshow(map_data)
            plt.show()
    
    if RECORD_MODE == 'record':
        env.close()
        # Load the log that we just recorded
        data = FEE.load_log_data(full_filename)
        em_metadata = data['em_metadata'][()]
    elif RECORD_MODE == 'playback':
        # Override the data with the FEE params from EM 
        data = dict(data)
        em_metadata=recording_FEE_em_params
    elif RECORD_MODE == 'plot':
        em_metadata = data['em_metadata'][()]
    
    # Plotting
    FEE.plot_FEE_param_comparison(data, em_metadata)
    # FEE.plot_FEE_vs_measured(data)
    # FEE.plot_FEE_vs_measured(data, use_EM=True, em_metadata=em_metadata)
    # FEE.plot_forces(data)
    # FEE.plot_positions(data)
    # FEE.plot_velocities(data)
    # FEE.plot_depth(data)
    plt.show()

    # env.hm_slope
    # (obs['surchargeForce'] - FEE_em_params['Q'])/obs['surchargeForce']*100
    # Be nice to yourself. You are doing a good job. :)