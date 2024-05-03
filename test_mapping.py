import gym
import gym_simple_blade
import matplotlib.pyplot as plt
import keyboard
import numpy as np
import math
import os
import time
import FEE

from elevation_mapping_cupy.parameter import Parameter
from elevation_mapping_cupy.elevation_mapping import ElevationMap

import cupy as cp

xp = cp
# Not sure if I need the below lines
# pool = cp.cuda.MemoryPool(cp.cuda.malloc_managed)
# cp.cuda.set_allocator(pool.malloc)


if __name__== "__main__":
    # Configure Elevation Mapping
    # Get the directory of the script
    # Which should be located at: ws_dir/test_mapping.py
    script_dir = os.path.dirname(os.path.realpath(__file__))
    config_dir = os.path.join(script_dir, 'elevation_mapping_cupy', 'elevation_mapping_cupy', 'config')
    # Navigate down to the core config directory
    # located here: ws_dir/elevation_mapping_cupy/elevation_mapping_cupy/config/core/plugin_config.yaml
    core_dir = os.path.join(config_dir, 'core')
    # Navigate down to the directory for the vortex_simple_blade platform
    vortex_simple_blade_dir = os.path.join(config_dir, 'setups', 'vortex_simple_blade')

    xp.random.seed(123)
    param = Parameter(
        use_chainer=False, weight_file=os.path.join(core_dir, "weights.dat"), plugin_config_file=os.path.join(vortex_simple_blade_dir, "plugin_config.yaml"),
    )
    # param.additional_layers = ["rgb", "grass", "tree", "people"]
    # param.fusion_algorithms = ["color", "class_bayesian", "class_bayesian", "class_bayesian"]
    param.additional_layers = []
    # param.fusion_algorithms = ["pointcloud_color"]
    param.initial_variance = 1000.0
    param.initialized_variance = 1000.0
    param.max_height_range = 100.0
    param.mahalanobis_thresh = 100.0
    param.sensor_noise_factor = 1e-10
    param.ramped_height_range_a = 100.0
    param.resolution = 0.1
    param.map_length = 15.0
    param.pointcloud_channel_fusions = {"rgb": "color"}#, "default": "average"}
    param.update()
    sensor_ID = list(param.subscriber_cfg.keys())[0]
    Sigma_b_r_MB = xp.eye(3,3)*0.1
    Sigma_Theta_MB = xp.eye(3,3)*0.1
    elevation = ElevationMap(param)
    layers = [
        "elevation",
        "variance",
        # "traversability",
        "min_filter",
        "smooth",
        # "inpaint",
        # "rgb",
    ]

    channels = ["x", "y", "z"] + param.additional_layers
    print(channels)

    ##############

    # Configure the Simulation
    env = gym.make('simple-blade-v0')
    # mode = 'human_matplotlib'
    mode = 'human_vortex'
    plt.ioff()
    # env.render(mode)
    DIR_NAME = 'data_mapping/debug0'
    TRIAL_NAME = 'debug_clay_newFEE_rd90_real_lidar'
    no_timestamp = True
    randomize_hm = False
    randomize_slope = False
    slope_range = {'low': [-0.25, 0], 'high':[0.25, 0]}
    insert_obstacle = None
    obstacle_position = np.array([0.0,0.0]) # Make None to randomize position
    randomize_z_start = False
    blade_x = None
    blade_vx = 0.0
    soil_type = 'Clay'
    init_rel_density = 90.0
    particle_config = 'Enable'
    FEE_compatible = True
    num_trials = 1
    H = 600
    # A single trial is composed of multiple episodes that get recorded seprately
    episodes_per_trial = 1
    if not os.path.exists(DIR_NAME):
        os.makedirs(DIR_NAME)
    for i in range (num_trials):
        # plt.ion()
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
            plot_hm=True,
            soil_type=soil_type,
            init_rel_density=init_rel_density,
            particle_config=particle_config,
            FEE_compatible=FEE_compatible)
        obs = env.reset(options=options)
        env.render(mode)
        a_last = env.start_cmd # Initialize with random command
        a_last[1] = a_last[1] + obs['position'][1] #Turn relative z command into absolute
        a_full = env.get_full_action(a_last)
        N = H * episodes_per_trial
        recording_pos = np.zeros((N,)+obs['position'].shape, dtype=np.float32)
        recording_vel = np.zeros((N,)+obs['velocity'].shape, dtype=np.float32)
        recording_force = np.zeros((N,)+obs['cuttingForce'].shape, dtype=np.float32)
        recording_surcharge = np.zeros((N,)+obs['surchargeForce'].shape, dtype=np.float32)
        recording_FEE_force = np.zeros((N,)+obs['FEEForce'].shape, dtype=np.float32)
        # recording_depth = np.zeros((N,)+obs['depthImage'].shape, dtype=np.float32)
        recording_lidar = np.zeros((N,)+obs['lidar'].shape, dtype=np.float32)
        recording_action = np.zeros((N,)+a_full.shape, dtype=np.float32)
        print("Starting Trial {}".format(i))
        time.sleep(1)
        for s in range(N):
            # start = time.time()
            # TODO: Preallocate list so that this is faster!!!
            recording_pos[s]  = obs['position']
            recording_vel[s] = obs['velocity']
            recording_force[s] = obs['cuttingForce']
            # recording_depth[s] = obs['depthImage']
            recording_surcharge[s] = obs['surchargeForce']
            recording_FEE_force[s] = obs['FEEForce']
            recording_lidar[s] = obs['lidar']
            C_MB = np.eye(3)
            b_r_MB = np.zeros(3)
            elevation.input_pointcloud(sensor_ID, obs['lidar'], channels, C_MB, b_r_MB, Sigma_b_r_MB, Sigma_Theta_MB)

            a = env.get_keyboard_action(a_last)
            a_full = env.get_full_action(a_last)
            # override with constant vel
            # a = [1.5,0.05]
            recording_action[s]  = a_full
            # Note: it is important to use a copy here otherwise we end up shifting the control
            # signal by 1 timestep backward essentially adding a delay in the system
            a_last = a.copy()
            #start = time.time()
            obs, reward, done, info = env.step(a_full[[0,2]])
            # end = time.time()
            # print ("Freq for step: {}".format(1/(end-start)))
            if s % 5 == 0:
                env.render(mode)
                metadata = env.soil_metadata
                phi = metadata['soil_internal_friction_angle']
                c = metadata['soil_cohesion']
                gamma = metadata['soil_moist_unit_weight']
                delta = metadata['soil_tool_friction_angle'] # TODO: Fix typo in metadata
                c_a = metadata['soil_tool_adhesion']
                alpha = 0.0
                rho = (90-metadata['blade_angle_deg'])*math.pi/180
                w = metadata['tool_width']
                soil_surface_height = metadata['cut_depth_offset']
                d = -(obs['position'][2] - soil_surface_height) * math.sin(rho)/math.sin(rho-alpha) # TODO: Fix the index here
                env.set_overlay_text('Cut Depth: {}'.format(d))
            # end = time.time()
            # print ("Freq for loop: {}".format(1/(end-start)))

        for i in range(episodes_per_trial):
            full_filename = filename + '_' + str(i) + '.npz'
            steps = np.arange(i*H,(i+1)*H)
            np.savez_compressed(full_filename, position=recording_pos[steps], velocity=recording_vel[steps], cuttingForce=recording_force[steps],
                                               surchargeForce=recording_surcharge[steps], FEEForce=recording_FEE_force[steps], #depth=recording_depth[steps],
                                               lidar=recording_lidar[steps], action=recording_action[steps], metadata=env.soil_metadata)
            # Get metadata dict using strange indexing data['metadata'][()] where data is the structure loaded using np.load()
        # plt.ioff()
        env.render(mode)

        # Elevation Mapping Plot
        map_data = np.zeros((elevation.cell_n - 2, elevation.cell_n - 2), dtype=np.float32)
        elevation.get_map_with_name_ref("elevation", map_data)
        # Set value of corners to 0.1 and -0.1 to make sure we can interpret the plot axes properly
        map_data[0:10,0:2] = 0.1
        map_data[0:2,0:10] = -0.1
        plt.imshow(map_data)
        plt.show()

        # Plotting
        FEE.plot_FEE_vs_measured(full_filename)
        data = np.load(full_filename, allow_pickle=True)

        FEE.plot_forces(data)
        FEE.plot_positions(data)
        FEE.plot_velocities(data)
        # FEE.plot_depth(data)
        plt.show()

        # Be nice to yourself. You are doing a good job. :)