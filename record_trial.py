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
    TRIAL_NAME = 'test_record'
    insert_obstacle = False
    obstacle_position = np.array([0.0,0.0]) # Make None to randomize position
    num_trials = 2
    H = 135
    # A single trial is composed of multiple episodes that get recorded seprately
    episodes_per_trial = 3
    if not os.path.exists(DIR_NAME):
        os.makedirs(DIR_NAME)
    for i in range (num_trials):
        # plt.ion()
        timestr = time.strftime("%Y-%m-%d--%H%M.%S")
        filename = DIR_NAME+"/"+TRIAL_NAME+"-"+timestr
        options = dict(
            insert_obstacle=insert_obstacle, 
            obstacle_position=obstacle_position, 
            plot_hm=True)
        obs = env.reset(options=options)
        env.render(mode)
        a_last = env.start_vel # Initialize with random velocity
        N = H * episodes_per_trial
        recording_hm = np.zeros((N,)+obs['heightmap'].shape, dtype=np.float32)
        recording_pos = np.zeros((N,)+obs['position'].shape, dtype=np.float32)
        recording_vel = np.zeros((N,)+obs['velocity'].shape, dtype=np.float32)
        recording_action = np.zeros((N,)+a_last.shape, dtype=np.float32)
        print("Starting Trial {}".format(i))
        time.sleep(1)
        for s in range(N):
            # start = time.time()
            # TODO: Preallocate list so that this is faster!!!
            recording_hm[s] = obs['heightmap']
            recording_pos[s]  = obs['position']
            recording_vel[s] = obs['velocity']

            a = env.get_keyboard_action(a_last)
            # override with constant vel
            # a = [1.5,0.05]
            recording_action[s]  = a
            # Note: it is important to use a copy here otherwise we end up shifting the control
            # signal by 1 timestep backward essentially adding a delay in the system
            a_last = a.copy()
            #start = time.time()
            obs, reward, done, info = env.step(a)
            # end = time.time()
            # print ("Freq for step: {}".format(1/(end-start)))
            if s % 5 == 0:
                env.render(mode)
            # end = time.time()
            # print ("Freq for loop: {}".format(1/(end-start)))

        for i in range(episodes_per_trial):
            full_filename = filename + '_' + str(i) + '.npz'
            steps = np.arange(i*H,(i+1)*H)
            np.savez_compressed(full_filename, heightmap=recording_hm[steps], position=recording_pos[steps], velocity=recording_vel[steps], action=recording_action[steps],
                                                roi_goal_height=env.roi_goal_height, roi_position=env.box_c[0], roi_exists=env.roi_exists)
        # plt.ioff()
        env.render(mode)

        # M = len(recording_vel)
        # vtruth = np.zeros((2,M))
        # vctrl = np.zeros((2,M))
        # for i in np.arange(M):
        #     vtruth[:,i] = recording_vel[i]
        #     vctrl[:,i] = recording_action[i]

        # v_fig = plt.figure()
        # v_ax = v_fig.gca()
        # v_ax.plot(vtruth[0,:],'-r', label='Velocity 1 truth')
        # v_ax.plot(vctrl[0,:],'*r', label='Velocity 1 Control')
        # v_ax.plot(vtruth[1,:],'-b', label='Velocity 2 truth')
        # v_ax.plot(vctrl[1,:],'*b', label='Velocity 2 Control')
        # v_ax.legend()
        # plt.title("Directly from episode")
        # plt.show()

        # add python path stuff in readme
        # Record a small number of trials ~10
        # Read up on how to do DMD with control
        # Be nice to yourself. You are doing a good job. :)