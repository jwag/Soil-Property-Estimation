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
    RUN_EM = True
    em_seed = 123
    env_seed = em_seed
    if RUN_EM:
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
        # Sigma_b_r_MB = xp.eye(3,3)*0.1
        # Sigma_Theta_MB = xp.eye(3,3)*0.1
        Sigma_b_r_MB = xp.zeros((3,3))
        Sigma_Theta_MB = xp.zeros((3,3))
        elevation = ElevationMap(param)
        # Initialize map to have a zero elevaiton everywere
        corner = param.true_map_length/2.0
        map_z_init = 0.0
        init_points = xp.array([[corner,-corner,map_z_init], [corner,corner,map_z_init], [-corner,corner,map_z_init], [-corner,-corner,map_z_init]])
        # elevation.initialize_map(init_points, method="linear")
        # elevation.elevation_map[0,:,0:5] = 0.3
        channels = ["x", "y", "z"] + param.additional_layers
        print(channels)

    ##############

    # Configure the Simulation
    env = gym.make('simple-blade-v0')
    # mode = 'human_matplotlib'
    mode = 'human_vortex'
    # mode = None
    plt.ioff()
    # env.render(mode)
    DIR_NAME = 'data_mapping/debug0'
    TRIAL_NAME = 'debug_clay_newFEE_rd90_real_lidar'
    no_timestamp = True
    randomize_hm = True
    randomize_slope = True
    slope_range = {'low': [-0.25, 0], 'high':[0.25, 0]}
    insert_obstacle = None
    obstacle_position = np.array([0.0,0.0]) # Make None to randomize position
    em_min_translation = 0.1
    randomize_z_start = False
    plot_hm = False
    blade_x = None
    blade_vx = 0.0
    soil_type = 'Clay'
    init_rel_density = 20.0
    particle_config = 'Enable'
    FEE_compatible = True
    num_trials = 1
    H = 900
    # A single trial is composed of multiple episodes that get recorded seprately
    episodes_per_trial = 1
    if not os.path.exists(DIR_NAME):
        os.makedirs(DIR_NAME)
    
    # Perform multiple trials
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
        N = H * episodes_per_trial
        recording_pos = np.zeros((N,)+obs['position'].shape, dtype=np.float32)
        recording_vel = np.zeros((N,)+obs['velocity'].shape, dtype=np.float32)
        recording_force = np.zeros((N,)+obs['cuttingForce'].shape, dtype=np.float32)
        recording_surcharge = np.zeros((N,)+obs['surchargeForce'].shape, dtype=np.float32)
        recording_FEE_force = np.zeros((N,)+obs['FEEForce'].shape, dtype=np.float32)
        # recording_depth = np.zeros((N,)+obs['depthImage'].shape, dtype=np.float32)
        recording_lidar_f = np.zeros((N,)+obs['lidar_front'].shape, dtype=np.float32)
        recording_lidar_r = np.zeros((N,)+obs['lidar_rear'].shape, dtype=np.float32)
        recording_action = np.zeros((N,)+a_full.shape, dtype=np.float32)

        if RUN_EM:
            # Configure the sensor transforms
            T_BF = env.soil_metadata['T_chassis_to_flidar']
            C_BF = T_BF[0:3,0:3]
            B_r_BF = T_BF[0:3,3]
            elevation.sensor_processors['lidar_front'].set_BS_transform(C_BF, B_r_BF)
            T_BR = env.soil_metadata['T_chassis_to_rlidar']
            C_BR = T_BR[0:3,0:3]
            B_r_BR = T_BR[0:3,3]
            elevation.sensor_processors['lidar_rear'].set_BS_transform(C_BR, B_r_BR)
            T_MG0 = None
            var_h = 0.05 # Should come from uncertainty in the blade position in the z direction

        # Start the trial
        print("Starting Trial {}".format(i))
        time.sleep(1)
        start = time.time()
        # step_start = start
        for s in range(N):
            # start = time.time()
            # TODO: Preallocate list so that this is faster!!!
            recording_pos[s]  = obs['position']
            recording_vel[s] = obs['velocity']
            recording_force[s] = obs['cuttingForce']
            # recording_depth[s] = obs['depthImage']
            recording_surcharge[s] = obs['surchargeForce']
            recording_FEE_force[s] = obs['FEEForce']
            recording_lidar_f[s] = obs['lidar_front']
            recording_lidar_r[s] = obs['lidar_rear']
            
            if RUN_EM:
                # Extract the transformation matrix from the environment
                T_MB = env.get_chassis_transform(obs['position'])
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
                T_MG1 = env.get_blade_transform(obs['position'])
                if T_MG0 is None:
                    # Initialize the blade transform
                    T_MG0 = T_MG1.copy()
                elif xp.linalg.norm(T_MG1[:3,3] - T_MG0[:3,3]) > em_min_translation:
                    elevation.input_GET_movement('simple_flat_blade', T_MG0, T_MG1, var_h, roll=0.0)
                    # Update the blade transform
                    T_MG0 = T_MG1.copy()

            a = env.get_keyboard_action(a_last)
            # a = env.action_space.sample()
            # Debugging the swept volume
            # a = np.array([1.0,0.5])
            # if s >100:
            #     a = np.array([1.0,-0.1])
            # z_err_limit = 0.1
            # z_err = a[1] - obs['position'][1]
            # if abs(z_err) > z_err_limit:
            #     a[1] =  obs['position'][1] + z_err_limit * np.sign(z_err)
            a_full = env.get_full_action(a_last)
            # override with constant vel
            # a = [1.5,0.05]
            recording_action[s]  = a_full
            # Note: it is important to use a copy here otherwise we end up shifting the control
            # signal by 1 timestep backward essentially adding a delay in the system
            a_last = a.copy()
            #start = time.time()
            obs, reward, done, info = env.step(a_full[[0,2]])
            env.render(mode)
            # end = time.time()
            # print ("Freq for step: {}".format(1/(end-start)))
            # if s % 5 == 0:
            #     env.render(mode)
            #     metadata = env.soil_metadata
            #     phi = metadata['soil_internal_friction_angle']
            #     c = metadata['soil_cohesion']
            #     gamma = metadata['soil_moist_unit_weight']
            #     delta = metadata['soil_tool_friction_angle'] # TODO: Fix typo in metadata
            #     c_a = metadata['soil_tool_adhesion']
            #     alpha = 0.0
            #     rho = (90-metadata['blade_angle_deg'])*math.pi/180
            #     w = metadata['tool_width']
            #     soil_surface_height = metadata['cut_depth_offset']
            #     d = -(obs['position'][3] - soil_surface_height) * math.sin(rho)/math.sin(rho-alpha) # TODO: Fix the index here
            #     env.set_overlay_text('Cut Depth: {}'.format(d))

            # step_end = time.time()
            # print ("Freq for step: {}".format(1/(step_end-step_start)))
            # step_start = step_end

        end = time.time()
        print ("Freq for trial: {}".format(N/(end-start)))
        # Break trial into episodes and save them separately
        for i in range(episodes_per_trial):
            full_filename = filename + '_' + str(i) + '.npz'
            steps = np.arange(i*H,(i+1)*H)
            np.savez_compressed(full_filename, position=recording_pos[steps], velocity=recording_vel[steps], cuttingForce=recording_force[steps],
                                               surchargeForce=recording_surcharge[steps], FEEForce=recording_FEE_force[steps], #depth=recording_depth[steps],
                                               lidar_front=recording_lidar_f[steps], lidar_rear=recording_lidar_r[steps],
                                               action=recording_action[steps], metadata=env.soil_metadata)
            # Get metadata dict using strange indexing data['metadata'][()] where data is the structure loaded using np.load()
        # plt.ioff()
        env.render(mode)

        # Elevation Mapping Plot
        if RUN_EM:
            coloration_mode = "elevation_loose"
            from matplotlib import colors, cm
            nrows = ncols = elevation.cell_n - 2
            z = np.zeros((nrows, ncols), dtype=np.float32)
            elevation.get_map_with_name_ref("elevation", z)
            # TODO: Remove this line later
            z[z == map_z_init] = np.nan # Don't plot the initial map value
            valid = np.logical_not(np.isnan(z))
            # Get coordinates of the map
            center = np.zeros((3,1), dtype=np.float32)
            elevation.get_position(center)
            xmin = center[0] - elevation.resolution * nrows / 2
            xmax = center[0] + elevation.resolution * nrows / 2
            ymin = center[1] - elevation.resolution * ncols / 2
            ymax = center[1] + elevation.resolution * ncols / 2
            x = np.linspace(xmin, xmax, ncols)
            y = np.linspace(ymin,  ymax, nrows)
            x, y = np.meshgrid(x, y, indexing='ij')
            fig, ax = plt.subplots(subplot_kw=dict(projection='3d'))
            cmap = cm.get_cmap('Spectral')
            if coloration_mode == "elevation":
                z_max = np.nanmax(z[valid])
                z_min = np.nanmin(z[valid])
                norm = colors.Normalize(vmin=z_min, vmax=z_max)
                rgba = cmap(norm(z))
                layer = z
            else:
                layer = np.zeros((nrows, ncols), dtype=np.float32)
                elevation.get_map_with_name_ref(coloration_mode, layer)
                # var_max = np.minimum(np.nanmax(vars[valid]), elevation.param.max_variance)
                layer_max = np.nanmax(layer[valid])
                # TODO: Deal with min value
                norm = colors.Normalize(vmin=0.0, vmax=layer_max)
                rgba = cmap(norm(layer))
            surf = ax.plot_surface(x, y, z, rstride=1, cstride=1, facecolors=rgba,
                                    linewidth=0.5, antialiased=False, shade=True)
            # Add lines to the surface plot
            # ax.plot_wireframe(x, y, z, color='black', linewidth=0.5)
            # add color bar which maps variances to colors
            mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
            mappable.set_array(layer)
            fig.colorbar(mappable, ax=ax, shrink=0.5)
            ax.set_title('Elevation Map')
            ax.set_xlabel('x [m]')
            ax.set_ylabel('y [m]')
            ax.set_zlabel('z [m]')
            ax.set_zlim(-3.0, 3.0)
            plt.show()
            # Set value of corners to 0.1 and -0.1 to make sure we can interpret the plot axes properly
            # map_data[0:10,0:2] = 0.1
            # map_data[0:2,0:10] = -0.1
            # plt.imshow(map_data)
            # plt.show()

        # Plotting
        # FEE.plot_FEE_vs_measured(full_filename)
        # data = np.load(full_filename, allow_pickle=True)

        # FEE.plot_forces(data)
        # FEE.plot_positions(data)
        # FEE.plot_velocities(data)
        # # FEE.plot_depth(data)
        # plt.show()
        env.close()
        # Be nice to yourself. You are doing a good job. :)