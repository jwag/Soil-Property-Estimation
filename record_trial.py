import gym
import gym_simple_blade
import matplotlib.pyplot as plt
import keyboard
import numpy as np
import math
import os
import time
import FEE


if __name__== "__main__":
    # Testing The environment
    env = gym.make('simple-blade-v0')
    # mode = 'human_matplotlib'
    mode = 'human_vortex'
    plt.ioff()
    # env.render(mode)
    DIR_NAME = 'data/debug_vx_realisim24'
    TRIAL_NAME = 'debug_sand_FEE_rd10_with_part_nomerge_delta_15_test1_sq0.0'
    no_timestamp = True
    randomize_hm = False
    randomize_slope = False
    slope_range = {'low': [-0.25, 0], 'high':[0.25, 0]}
    insert_obstacle = None
    obstacle_position = np.array([0.0,0.0]) # Make None to randomize position
    randomize_z_start = False
    blade_x = None
    blade_vx = 0.0
    soil_type = 'Sand'
    init_rel_density = 10.0
    particle_config = 'Disable Merging'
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
        recording_depth = np.zeros((N,)+obs['depthImage'].shape, dtype=np.float32)
        recording_action = np.zeros((N,)+a_full.shape, dtype=np.float32)
        print("Starting Trial {}".format(i))
        time.sleep(1)
        for s in range(N):
            # start = time.time()
            # TODO: Preallocate list so that this is faster!!!
            recording_pos[s]  = obs['position']
            recording_vel[s] = obs['velocity']
            recording_force[s] = obs['cuttingForce']
            recording_depth[s] = obs['depthImage']
            recording_surcharge[s] = obs['surchargeForce']
            recording_FEE_force[s] = obs['FEEForce']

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
                d = -(obs['position'][2] - soil_surface_height) * math.sin(rho)/math.sin(rho-alpha)
                env.set_overlay_text('Cut Depth: {}'.format(d))
            # end = time.time()
            # print ("Freq for loop: {}".format(1/(end-start)))

        for i in range(episodes_per_trial):
            full_filename = filename + '_' + str(i) + '.npz'
            steps = np.arange(i*H,(i+1)*H)
            np.savez_compressed(full_filename, position=recording_pos[steps], velocity=recording_vel[steps], cuttingForce=recording_force[steps],
                                               surchargeForce=recording_surcharge[steps], FEEForce=recording_FEE_force[steps], depth=recording_depth[steps],
                                               action=recording_action[steps], metadata=env.soil_metadata)
            # Get metadata dict using strange indexing data['metadata'][()] where data is the structure loaded using np.load()
        # plt.ioff()
        env.render(mode)


        # Plotting
        FEE.plot_FEE_vs_measured(full_filename)
        data = np.load(full_filename, allow_pickle=True)

        FEE.plot_forces(data)
        FEE.plot_positions(data)
        FEE.plot_velocities(data)
        FEE.plot_depth(data)
        plt.show()

        # Be nice to yourself. You are doing a good job. :)