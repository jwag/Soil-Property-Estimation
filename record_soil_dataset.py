import gym
import gym_simple_blade
import matplotlib.pyplot as plt
import keyboard
import numpy as np
import math
import os
import time
import FEE


# TODO: Clean this up
class BulldozerBladeController:
    def __init__(self, desired_velocity, desired_depth, max_velocity_error_percent = 30.0, max_violation_steps = 10,
                 depth_offset_step=0.005, max_depth_offset_reduction_steps = 1):
        self.desired_velocity = desired_velocity
        self.max_velocity_error_percent = max_velocity_error_percent
        self.max_violation_steps = max_violation_steps
        self.desired_depth = desired_depth
        self.max_depth_offset = desired_depth + 0.1 # Allow for raising blade up to 10 cm above surface
        self.depth_offset_step = depth_offset_step
        self.max_depth_offset_reduction_steps = max_depth_offset_reduction_steps
        self.depth_offset = 0
        self.violation_count = 0
        self.reduction_count = 0
        self.incr_count = 0
        self.vel_gain = 0.02

    def get_action(self, x_vel):
        # Get current velocity
        current_velocity = x_vel
        # Compute velocity error. Only count positive errors
        velocity_error = max(self.desired_velocity - current_velocity, 0)
        # Check if velocity error is within threshold
        if velocity_error > self.desired_velocity * self.max_velocity_error_percent /100.0:
            print("Violation of velocity error threshold")
            # Increment violation count
            self.violation_count += 1
            # Reduce reduction count
            self.reduction_count = max(self.reduction_count - 1, 0)
            # Check if violation count has exceeded threshold
            if self.violation_count >= self.max_violation_steps:
                print("Increasing depth offset")
                # Increase depth offset # TODO: Determine if we want to make this proportional to velocity error
                self.depth_offset = min(self.depth_offset + self.depth_offset_step * velocity_error,
                                        self.max_depth_offset)
        else:
            print("All Good")
            # Reduce violation count
            self.violation_count = max(self.violation_count - 1, 0)
            # Decrement reduction count
            self.reduction_count += 1
            # Check if reduction count has exceeded threshold
            if self.reduction_count >= self.max_depth_offset_reduction_steps:
                print("Reducing depth offset")
                # Cap reduction count at threshold
                self.reduction_count = self.max_depth_offset_reduction_steps
                # Reduce depth offset until it is 0
                if velocity_error >= self.desired_velocity * self.max_velocity_error_percent /100.0:
                    gain = 1/velocity_error/30
                else:
                    gain = 1
                doffset = self.depth_offset_step*gain
                self.depth_offset = max(self.depth_offset - doffset, 0)

        # Return action with modified depth offset
        return np.array([self.desired_velocity, -(self.desired_depth - self.depth_offset)],dtype=np.float32)
    
    def get_action_no_adjustment(self, x_vel):
        return np.array([self.desired_velocity, -self.desired_depth],dtype=np.float32)
    
    def get_action_velocity_controller(self,x_vel):
        self.randomize_desired()
        # Get current velocity
        current_velocity = x_vel
        # Compute velocity error. Only count positive errors
        max_allowable_vel_error = self.desired_velocity * self.max_velocity_error_percent /100.0
        # velocity_error = (self.desired_velocity - max_allowable_vel_error) - current_velocity
        velocity_error = self.desired_velocity - current_velocity
        gain = self.vel_gain / self.desired_velocity
        doffset  = gain * ( velocity_error-max_allowable_vel_error )
        self.depth_offset = max(min(self.depth_offset + doffset,
                                        self.max_depth_offset), 0)
        

        # Return action with modified depth offset
        return np.array([self.desired_velocity, -(self.desired_depth - self.depth_offset)],dtype=np.float32)
    
    # Randomize desired velocity and depth using a random walk
    def randomize_desired(self):
        self.desired_velocity += np.random.uniform(-0.01,0.01) 
        self.desired_depth += np.random.uniform(-0.01,0.01)
        self.desired_velocity = np.clip(self.desired_velocity,0.1, 1.0) # TODO: Fix this self.env.max_speed
        self.desired_depth = np.clip(self.desired_depth,0.05,0.3) # TODO: FIx this self.env.blade_min_rel_z_pos



def record_run(N, env, options, controller, filename, mode):
    obs = env.reset(options=options)
    env.render(mode)
    a_last = env.start_cmd # Initialize with random command
    a_last[1] = a_last[1] + obs['position'][1] #Turn relative z command into absolute
    a_full = env.get_full_action(a_last)
    recording_pos = np.zeros((N,)+obs['position'].shape, dtype=np.float32)
    recording_vel = np.zeros((N,)+obs['velocity'].shape, dtype=np.float32)
    recording_force = np.zeros((N,)+obs['cuttingForce'].shape, dtype=np.float32)
    recording_surcharge = np.zeros((N,)+obs['surchargeForce'].shape, dtype=np.float32)
    recording_FEE_force = np.zeros((N,)+obs['FEEForce'].shape, dtype=np.float32)
    recording_depth = np.zeros((N,)+obs['depthImage'].shape, dtype=np.float32)
    recording_action = np.zeros((N,)+a_full.shape, dtype=np.float32)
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

        # a = controller.get_action(obs['velocity'][0])
        if s < 30:
            a = controller.get_action_no_adjustment(obs['velocity'][0])
        else:
            a = controller.get_action_velocity_controller(obs['velocity'][0])
        a_full = env.get_full_action(a_last)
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

    full_filename = filename + '.npz'
    np.savez_compressed(full_filename, position=recording_pos, velocity=recording_vel, cuttingForce=recording_force,
                                        surchargeForce=recording_surcharge, FEEForce=recording_FEE_force, depth=recording_depth,
                                        action=recording_action, metadata=env.soil_metadata)
        # Get metadata dict using strange indexing data['metadata'][()] where data is the structure loaded using np.load()
    # plt.ioff()
    env.render(mode)

    # # Plotting
    # FEE.plot_FEE_vs_measured(full_filename)
    # data = np.load(full_filename, allow_pickle=True)

    # # FEE.plot_forces(data)
    # FEE.plot_positions(data)
    # FEE.plot_velocities(data)
    # # FEE.plot_depth(data)
    # FEE.plot_controller(data)
    # plt.show()

if __name__== "__main__":
    # Testing The environment
    env = gym.make('simple-blade-v0')
    mode = None
    # mode = 'human_vortex'
    plt.ioff()
    # env.render(mode)
    DIR_NAME = 'data/record_dataset1-Vortex-default-thin-blade'
    if not os.path.exists(DIR_NAME):
        os.makedirs(DIR_NAME)
    TRIAL_NAME = 'test'
    randomize_hm = False
    randomize_slope = False
    slope_range = {'low': [-0.25, 0], 'high':[0.25, 0]} # not used because randomize_slope is False
    insert_obstacle = None
    obstacle_position = np.array([0.0,0.0]) # Make None to randomize position
    randomize_z_start = False
    blade_x = None
    blade_vx = 0.0
    soil_type = 'Loam'
    init_rel_density = 50.0
    particle_config = 'Enable' # allowing merging!
    FEE_compatible = False
    N = 60 * 10 # 10 seconds

    # Define parameter ranges
    soil_types = ["Sand", "Clay", "Loam", "Gravel"]
    relative_densities = list(range(0, 101, 20))
    cut_depths = [round(x, 2) for x in np.arange(0.05, 0.31, 0.05)]
    forward_velocities = [round(x, 2) for x in np.arange(0.3, 1.0, 0.23)]

    # For resuming interrupted trials
    start_soil_type = "Loam"
    start_relative_density = 40
    start_cut_depth = 0.15
    start_forward_velocity = 0.7
    start = True

    # Loop through all parameter combinations
    for soil_type in soil_types:
        for relative_density in relative_densities:
            for cut_depth in cut_depths:
                for forward_velocity in forward_velocities:
                    # For resuming interrupted trials
                    if start == False and \
                       soil_type == start_soil_type and \
                       relative_density == start_relative_density and \
                       cut_depth == start_cut_depth and \
                       forward_velocity == start_forward_velocity:
                        start = True
                    elif start == False:
                        continue
                    # else: # start == True
                    controller = BulldozerBladeController(forward_velocity, cut_depth)
                    timestr = time.strftime("%Y-%m-%d--%H%M.%S")
                    filename = DIR_NAME+"/"+TRIAL_NAME+"-"+timestr
                    print("----------------------------------")
                    print("Starting Trial with Soil Type: {}, Relative Density: {}, Cut Depth: {}, Forward Velocity: {}".format(soil_type, relative_density, cut_depth, forward_velocity))
                    print("Filename: {}".format(filename))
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
                        plot_hm=False,
                        soil_type=soil_type,
                        init_rel_density=relative_density,
                        particle_config=particle_config,
                        FEE_compatible=FEE_compatible)
                    target_commands = np.array([forward_velocity, cut_depth])
                    # TODO: Remove mode and put into options
                    record_run(N, env, options, controller, filename, mode)
                    debug = 0

        # Be nice to yourself. You are doing a good job. :)