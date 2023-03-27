import gym
import gym_simple_blade
import matplotlib.pyplot as plt
import keyboard
import numpy as np
import os
import time


if __name__== "__main__":
    # Testing The environment
    env = gym.make('simple-blade-v0')
    # mode = 'human_matplotlib'
    mode = 'human_vortex'
    plt.ioff()
    # env.render(mode)
    DIR_NAME = 'data/record0'
    TRIAL_NAME = 'test_record_no_merge_w_surcharge_noxzlimit'
    randomize_hm = False
    randomize_slope = False
    slope_range = {'low': [-0.25, 0], 'high':[0.25, 0]}
    insert_obstacle = None
    obstacle_position = np.array([0.0,0.0]) # Make None to randomize position
    randomize_z_start = False
    blade_x = None
    blade_vx = 0.0
    soil_type = 'Loam'
    init_rel_density = 50.0
    particle_config = 'Disable Merging'
    num_trials = 1
    H = 600
    # A single trial is composed of multiple episodes that get recorded seprately
    episodes_per_trial = 1
    if not os.path.exists(DIR_NAME):
        os.makedirs(DIR_NAME)
    for i in range (num_trials):
        # plt.ion()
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
            particle_config=particle_config)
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
            # end = time.time()
            # print ("Freq for loop: {}".format(1/(end-start)))

        for i in range(episodes_per_trial):
            full_filename = filename + '_' + str(i) + '.npz'
            steps = np.arange(i*H,(i+1)*H)
            np.savez_compressed(full_filename, position=recording_pos[steps], velocity=recording_vel[steps], cuttingForce=recording_force[steps],
                                               surchargeForce=recording_surcharge[steps], depth=recording_depth[steps], action=recording_action[steps],
                                               metadata=env.soil_metadata)
            # Get metadata dict using strange indexing data['metadata'][()] where data is the structure loaded using np.load()
        # plt.ioff()
        env.render(mode)

        M = len(recording_force)
        f = recording_force
        s = recording_surcharge
        p = recording_pos
        v = recording_vel
        a = recording_action
        d = recording_depth
        # vtruth = np.zeros((2,M))
        # vctrl = np.zeros((2,M))
        # for i in np.arange(M):
        #     vtruth[:,i] = recording_vel[i]
        #     vctrl[:,i] = recording_action[i]

        f_fig = plt.figure()
        f_ax = f_fig.gca()
        f_ax.plot(f[:,0],'-r', label='X Force')
        f_ax.plot(f[:,1],'-b', label='Z Force')
        f_ax.legend()
        plt.title("Recorded Forces")

        p_fig = plt.figure()
        p_ax = p_fig.gca()
        # position: blade x position, chassis z position, blade z position
        # action: [blade X velocity command, blade Z absolute position command, blade Z relative position command]
        p_ax.plot(p[:,0],'-r', label='Blade X Position')
        p_ax.plot(p[:,2],'-b', label='Blade Z Position')
        p_ax.plot(a[:,1],'-.b', label='Blade Z Absolute Position Command')
        p_ax.plot(a[:,2],':b', label='Blade Z Relative Position Command')
        p_ax.plot(p[:,1],'--b', label='Chassis Z Position')
        p_ax.legend()
        plt.title("Recorded Positions")

        v_fig = plt.figure()
        v_ax = v_fig.gca()
        # velocity: chassis x velocity, chassis z velocity, blade z velocity
        # action: [blade X velocity command, blade Z absolute position command, blade Z relative position command]
        v_ax.plot(v[:,0],'-r', label='Chassis X Velocity')
        v_ax.plot(a[:,0],'-.r', label='Chassis X Velocity Command')
        v_ax.plot(v[:,2],'-b', label='Blade Z Velocity')
        v_ax.plot(v[:,1],'--b', label='Chassis Z Velocity')
        v_ax.legend()
        plt.title("Recorded Velocities")

        d_fig = plt.figure()
        d_ax = d_fig.gca()
        im = d_ax.imshow(d[M-1], cmap='inferno_r')
        plt.title("Final Depth Image")
        d_fig.colorbar(im, ax=d_ax)
        plt.show()

        

        # Be nice to yourself. You are doing a good job. :)