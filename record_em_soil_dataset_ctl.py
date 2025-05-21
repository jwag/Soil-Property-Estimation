import gymnasium as gym
import ctl_env
gym.register_envs(ctl_env)
import numpy as np
import os
import time
import warnings
from CTL_ctrl import CTLBladeController, BulldozerCutController
import keyboard # for manual control
import yaml # from pyyaml package # TODO: Move loading of config to CTLBladeController class
import re
# Plotting
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
import FEE # TODO: Need to decide where this package should live

# TODO: Make this a convenience funciton in the controller class
def make_action_dict(u1, u2, u3, u4, lt, rt):
    action = {}
    action['Lift'] = u1
    action['Pitch'] = u2
    action['Roll'] = u3
    action['Yaw'] = u4
    action['Left_Track'] = lt
    action['Right_Track'] = rt
    action['Speed_Setpoint'] = 1500.0
    action['High_Speed_Mode'] = 0
    return action

def get_action_array(action_dict):
    return np.array([np.squeeze(action_dict['Lift']), 
                     np.squeeze(action_dict['Pitch']), 
                     np.squeeze(action_dict['Roll']), 
                     np.squeeze(action_dict['Yaw']),
                     np.squeeze(action_dict['Left_Track']),
                     np.squeeze(action_dict['Right_Track'])],  dtype=np.float32)

def get_keyboard_action(track_x_vel, track_yaw):
    dx = 0.01
    dyaw = 0.01

    # Check for key presses
    up = keyboard.is_pressed('up')
    down = keyboard.is_pressed('down')
    left = keyboard.is_pressed('left')
    right = keyboard.is_pressed('right')

    # Increment or decrement track_x_vel
    if up:
        track_x_vel += dx
    elif down:
        track_x_vel -= dx

    # Increment or decrement track_yaw
    if right:
        track_yaw -= dyaw
    elif left:
        track_yaw += dyaw

    # Roll over the track_yaw angle at -pi or pi
    if track_yaw > np.pi + 0.01:
        track_yaw -= 2 * np.pi
    elif track_yaw < -np.pi - 0.01:
        track_yaw += 2 * np.pi

    # Clip track_x_vel to be between -1.0 and 1.0
    # backup faster than move forward for obtaining map with interpretable FEE index
    track_x_vel = np.clip(track_x_vel, -1.0, 0.5) # to avoid oscillations upon transitions

    raise_arm = keyboard.is_pressed('space')

    return track_x_vel, track_yaw, raise_arm


def record_run(N=None, env=None, seed=None, env_options={}, recording_filename='default_filename.npz', PLOT=False, forward_velocity=0.5, cut_depth=0.1, keyboard_control=False):
    is_playback = env_options.get('playback', False)
    record_raw = env_options.get('record_raw', False)
    # EST_SOIL_PROPS = False # TODO: Add back in, but do it as configuring the underlying env
    # Initialize the Recording Variables
    if env is None:
        # Add the seed to the env_options dict for reproducibility of vortex terrain generation
        env_options['seed'] = seed
        env = gym.make("ctl_env/CTLVxEMEnv-v0", **env_options)
        # Now remove the seed so that we only use it initially
        env_options.pop('seed', None)
        # quick_reset=True enables us to get the obs without a costly Vortex reset which just happened anyway
        env_options['quick_reset'] = True
        obs, _ = env.reset(seed=None, options=env_options)
    else:
        env_options['quick_reset'] = False # Ensure we don't do a quick reset if we have an env already
        obs, _ = env.reset(seed=None, options=env_options)

     # Setup controller
    # randomize_command = False # Set to false for debugging controller
    # Load config from file
    config_dir = env.unwrapped.config_dir
    ctrl_params_file = os.path.join(config_dir, 'blade_controller.yaml')
    with open(ctrl_params_file, 'r') as file:
        ctrl_config = yaml.safe_load(file)
    if keyboard_control:
        # override the min_cut_height to be 0.5 to enable lifting when pressing space
        ctrl_config['h_offset_config']['min_cut_height'] = 0.1
        ctrl_config['h_offset_config']['max_dist_above_surface'] = 0.1
        ctrl_config['j1_height_config']['x_des_limits'][1] = 0.1
        ctrl_config['track_x_vel_config']['x_des_limits'][0] = -1.0
    # blade_ctrl = CTLBladeController(config=ctrl_config)
    data_collection_controller = BulldozerCutController(config=ctrl_config,
                                                        sample_time=1/60.0,
                                                        current_time=-1/60.0, # offset by one step to get the first command
                                                        seed=seed)
    
    track_yaw_des = obs['chassis_orientation'][2]
    # Randomize the blade roll and blade yaw at the start of the run
    # Leave the blade q2 at 0.0 for now to avoid too high of of cut angle
    # Use the desired track_x_vel, current chassis orientation, desired depth of cut as the other setpoints (i.e. not randomized)
    if not keyboard_control:
        # Randomize the blade roll and yaw
        data_collection_controller.set_random_setpoints(track_x_vel_des=forward_velocity, track_yaw_des=track_yaw_des, h_des=-cut_depth, q2_des=0.0,)
    else:
        # Set the setpoints to the desired values
        data_collection_controller.set_setpoints(track_x_vel_des=forward_velocity, track_yaw_des=track_yaw_des, h_des=-cut_depth, q2_des=0.0, roll_des=0.0, q4_des=0.0)

    action_samp = env.action_space.sample()
    action_array = get_action_array(action_samp)

    if N is None:
        # Will only exist if this is a playback env
        N = env.unwrapped.ctl_vx.get_num_timesteps()
    M = N # TODO: Replace M with N?
    start_movement_delay_steps = 30 # TODO: Make this a parameter possibly


    # TODO: Specify what keys we want to log
    log_obs_keys = [key for key in obs.keys() if key != 'elevation']
    recording_dict = {key: np.zeros((M,)+obs[key].shape, dtype=np.float32) for key in log_obs_keys}
    recording_dict['action'] = np.zeros((M,)+action_array.shape, dtype=np.float32)
    recording_dict['metadata'] = env.unwrapped.get_soil_metadata()
    # Initialize the EM metadata recording - This is an array of dictionaries
    # with each dictionary containing the FEE parameters for a given sweep of the blade
    recording_dict['em_metadata'] = np.array([], dtype=object)

    # Log all of the desired obs values
    def log_step(s, obs, action, FEE_em_params):
        for key in log_obs_keys:
            recording_dict[key][s] = obs[key]
        recording_dict['action'][s] = action
        if FEE_em_params is not None:
            recording_dict['em_metadata'] = np.append(recording_dict['em_metadata'], [FEE_em_params], axis=0)
        

    # time.sleep(1)
    s0 = 0
    # Initialize commands
    u1, u2, u3, u4 = 0.0, 0.0, 0.0, 0.0 # TODO: put this in the controller class and have it track return the last command when one of the inputs is invalid
    lt, rt = 0.2, 0.2 
    start = time.time()
    for s in range(M):
        # Moved computing action to up here instead of after the EM update so that the action taken at timestep s
        # is available for the soil property estimation network. This is how the network was trained, but this could
        # be changed if needed.
        # TODO: Consider using the FEE depth of cut instead for the controller, but add this values as function/observation in env
        # dir_d = np.array([vx, 0.0], dtype=np.float32) # Direction of travel we want FEE params for
        # d_prime, d = elevation.get_GET_depth('simple_flat_blade', M_r_MG[-1], dir_d)

        if not is_playback:
            current_time = env.unwrapped.get_sim_time()
            # h_d = h_d_bias + 0.1*np.sin(2*np.pi*0.1*current_time)
            h_d = -0.05 # TODO: Update this to be the desired depth of cut and swap des and observed
            q2_d = 0.0
            # roll_d = roll_bias + 0.1*np.sin(2*np.pi*0.1*current_time)  # 0.0*np.pi/180 # roll is in radians, so 0 degrees
            roll_d = 0.0
            # Obtain position of bottom of the blade at the center of the blade in the map frame as the height
            h_rel = obs['blade_map_height'][0]
            # pitch_rel = obs['blade_map_pitch']
            roll_rel = obs['blade_map_roll'][0]
            # h_abs = obs['blade_height']
            # TODO: Log absolute height, roll, pitch, and other values to see how they change over time
            # Consider using those values as part of the input instead of the relative values alone
            q1 = obs['q1'][0]
            q1_dot = obs['q1_dot'][0]
            q2 = obs['q2'][0]
            q2_dot = obs['q2_dot'][0]
            q3 = obs['q3'][0]
            q3_dot = obs['q3_dot'][0]
            q4 = obs['q4'][0]
            q4_dot = obs['q4_dot'][0]
            RPM = obs['engine_speed'][0]
            track_x_vel = obs['chassis_relative_linear_velocity'][0]
            track_yaw = obs['chassis_orientation'][2]
            # F = obs['cutting_force']
            # surcharge = obs['soil_weight']
            if s > start_movement_delay_steps:
                use_h_offset = True
                randomize = True
                # randomize = False # override for testing fee index
            else:
                use_h_offset = False
                randomize = False # Don't randomize the command during the first few steps
            
            if keyboard_control:
                forward_velocity, track_yaw_des, raise_arm = get_keyboard_action(forward_velocity, track_yaw_des)
                if raise_arm:
                    h_des = 0.1
                    use_h_offset = False
                    max_dist_above_surface = 0.1 # Set the max distance above surface to 0.1 to allow raising the blade
                else:
                    h_des = -cut_depth
                    use_h_offset = True
                    max_dist_above_surface = -0.0 # Set the max distance above surface to -0.05 to enforce cutting
                data_collection_controller.max_dist_above_surface = max_dist_above_surface # This hacky, TODO: fix this
                data_collection_controller.set_setpoints(track_x_vel_des=forward_velocity, track_yaw_des=track_yaw_des, h_des=h_des)
                # Disable randomization when using keyboard control
                randomize = False


            u1, u2, u3, u4, lt, rt = data_collection_controller.update( track_x_vel=track_x_vel, track_yaw=track_yaw, h=h_rel, roll=roll_rel,
                                                                        q1=q1, q2=q2, q3=q3, q4=q4,
                                                                        q1_dot=q1_dot, q2_dot=q2_dot, q3_dot=q3_dot, q4_dot=q4_dot,
                                                                        RPM=RPM, current_time=current_time, use_h_offset=use_h_offset, randomize_command=randomize)
            #if h_rel[0] is not None:
                # u1, u2, u3, u4, terms = blade_ctrl.update(h_des=h_d, q2_des=q2_d, roll_des=roll_d,
                #                                         h=h_rel, roll=roll_rel,
                #                                         q1=q1, q2=q2, q3=q3, q4=q4,
                #                                         q1_dot=q1_dot, q2_dot=q2_dot, q3_dot=q3_dot, q4_dot=q4_dot,
                #                                         RPM=RPM, current_time=current_time, return_terms=True)
                # u1 = 0.0
                # u2 = 0.0
                # u3 = 0.0
                # u4 = 0.0
            # else:
            #     if use_manual_control:
            #         # Use manual control to increment the depth and velocity commands
            #         curr_des = controller.get_desired()
            #         curr_des[1] *= -1.0 # Invert the depth command for flipping keyboard control
            #         new_des = env.get_keyboard_action(curr_des.copy())
            #         new_des[1] *= -1.0 # Invert the depth command back
            #         controller.set_desired(new_des)
                
            # The action is applied at timestep s based on the state (obs) at timestep s, and will therefore affect the observation at timestep s+1
            action = make_action_dict(u1, u2, u3, u4, lt, rt)
        else:
            # Obtain the action that was actually taken at timestep s
            action = env.unwrapped.get_next_action()
        
        # Obtain the action array
        action_array = get_action_array(action)
        # Obtain the FEE sweep params
        FEE_em_params = env.unwrapped.get_FEE_em_params()
        log_step(s, obs, action_array, FEE_em_params)
        # Stop playback if we have reached the end of the recording (wont' be able to step because there is no obs recorded for the next step)
        if is_playback and s == M - 1:
            break
        # Step the environment
        obs, _, _, _, _ = env.step(action)
        # TODO: Add text display back for video
        # if s % 5 == 0:
        #     if d is not None and d_prime is not None:
        #         env.set_overlay_text('Cut Depth d_prime: {:.2f}, X Position: {:.2f}'.format(d_prime.item(), T_MG1[0,3].item()))
        #     else:
        #         env.set_overlay_text('Cut Depth d_prime: N/A, X Position: {:.2f}'.format(T_MG1[0,3].item()))

    end = time.time()
    print ("Average FPS: {}".format(M/(end-start)))
    # Record the raw data if requested
    if record_raw:
        env.unwrapped.save_raw_data()
    # Remove the old file if it exists
    if os.path.exists(recording_filename):
        os.remove(recording_filename)
    if recording_dict['em_metadata'].shape[0] == 0:
        warnings.warn("No FEE params were recorded. This is likely due to the soil being too hard or the blade not engaging the terrain.")
        return env
    # elif recording_FEE_em_params['d_prime'].max() < min_cut_depth_to_record:
    #     warnings.warn("The blade did not engage the terrain. The maximum depth recorded was {}".format(recording_FEE_em_params['d'].max()))
    #     return
    else:
        # TODO: Add initial and final elevaiton maps to the recording for later plotting 
        np.savez_compressed(recording_filename, **recording_dict)
    # Get metadata and em_metadata dicts using strange indexing data['metadata'][()] where data is the structure loaded using np.load()

    # Plot For debugging
    if PLOT:
        plot_recorded_data(recording_filename, env)
    
    return env # Return the env for playback or further processing


def plot_recorded_data(filename, env):
    # coloration_modes = ["elevation", "elevation", "std_dev", "elevation_loose", "c", "c_std", "phi", "phi_std",'gamma', 'gamma_std', 'delta', 'delta_std', 'c_a', 'c_a_std', 'time', "FEE_index", "FEE_index_std", 'd', 'MeanCuttingForceMag']
    # # make array of same length as coloration_modes to indicate if the layer is compact or not
    # compact_layers = [False for _ in range(len(coloration_modes))]
    # compact_layers[1] = True
    # # Update the FEE_index layer if it is in the coloration modes
    # if "FEE_index" in coloration_modes or "FEE_index_std" in coloration_modes:
    #     elevation.update_plugin(layer_name='FEE_index')
    # nrows = ncols = elevation.cell_n - 2
    # # Get coordinates of the map
    # center = np.zeros((3,1), dtype=np.float32)
    # elevation.get_position(center)
    # z = np.zeros((nrows, ncols), dtype=np.float32)
    # loose = np.zeros((nrows, ncols), dtype=np.float32)
    # elevation.get_map_with_name_ref("elevation", z)
    # elevation.get_map_with_name_ref("elevation_loose", loose)
    # compact = z - loose
    # if flat_a_priori:
    #     z[z == map_z_init] = np.nan # Don't plot the initial map value
    # for i, coloration_mode in enumerate(coloration_modes):
    #     take_sqrt = False
    #     if coloration_mode == "elevation":
    #         layer = z
    #     else:
    #         layer = np.zeros((nrows, ncols), dtype=np.float32)
    #         if coloration_mode == "std_dev":
    #             layer_name = "variance"
    #             take_sqrt = True
    #         else:
    #             layer_name = coloration_mode
    #             if "std" in coloration_mode:
    #                 layer_name = layer_name.replace("_std", "_var")
    #                 take_sqrt = True
    #         elevation.get_map_with_name_ref(layer_name, layer)
    #         if take_sqrt:
    #             layer = np.sqrt(layer)

    #     layer_color_rng = [None, None]
    #     layer_truth_str = None
    #     if coloration_mode == "c":
    #         layer_truth_str = "c= {:.0f} Pa".format(soil_metadata['soil_cohesion'])
    #     elif coloration_mode == "phi":
    #         layer_truth_str = "phi= {:.2f} rad.".format(soil_metadata['soil_internal_friction_angle'])
    #     elif coloration_mode == "FEE_index_std":
    #         # TODO: need to find a way to get ranges set in the neural network for plotting or just reproduce here
    #         layer_color_rng = [0.0, 40.0e3] # 36 kPa is the max FEE force magnitude of the machine
        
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
        # if compact_layers[i]:
        #     elev = compact
        #     elev_name = "Compact Elevation"
        # else:
        #     elev = z
        #     elev_name = "Elevation"
        # bar_elev_map_plot(elev, elev_name, layer, coloration_mode, nrows, elevation.resolution, center, scale_mode="equal", layer_truth_str=layer_truth_str, colormap='viridis', layer_color_rng=layer_color_rng)
        # surf_elev_map_plot(z, layer, nrows, elevation.resolution, center, scale_mode="equal")
        # surf_elev_map_plot_pretty(z, layer, coloration_mode, nrows, elevation.resolution, center, scale_mode="equal")
    # Set value of corners to 0.1 and -0.1 to make sure we can interpret the plot axes properly
    # map_data[0:10,0:2] = 0.1
    # map_data[0:2,0:10] = -0.1
    # plt.imshow(map_data)


    data = data = np.load(filename, allow_pickle=True)
    # TODO: Rethink this...
    if env is not None:
        # env.unwrapped.plot_test(show=False)
        env.unwrapped.plot_ISTVS(disable_FEE_index=True, show=False) # for hm errror plots
        # env.unwrapped.plot_ISTVS(disable_FEE_index=False, show=False) # For FEE index plots
    else:
        plt.figure()


    # Plotting FEE stuff
    # Disabling temporarily
    em_metadata = data['em_metadata'][()]
    FEE.plot_FEE_ctl(data, em_metadata,  c1=10, vel_scaling=True, window_len = 10, s_q=1.0, override_sq=True)

    # TODO: Add plot for estimated FEE params and forces
    # FEE.plot_FEE_param_comparison(data, em_metadata, window_len=vel_filter_window, override_sq=True, s_q=1.0) # vel_scaling=True, override_sq=True, s_q=0.5)
    # FEE.plot_FEE_vs_measured(data)
    # FEE.plot_FEE_vs_measured(data, use_EM=True, em_metadata=em_metadata)
    # FEE.plot_forces(data)
    # FEE.plot_positions(data)
    # FEE.plot_velocities(data)
    # FEE.plot_depth(data)
    plt.show()


def parse_filename(filename, is_raw=False):
    # Define the regex pattern
    pattern = r"_soil-(?P<soil_type>Clay|Sand|Loam|Gravel)_rd-(?P<relative_density>\d+(\.\d+)?)_depth-(?P<cut_depth>\d+\.\d+)_vel-(?P<forward_velocity>\d+\.\d+)_\d{4}-\d{2}-\d{2}--\d{4}\.\d{2}" + (r"\.pickle" if is_raw else r"\.npz")
    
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

if __name__ == "__main__":
    # Configure the Recording. Either 'record', 'record_one', 'reprocess', 'reprocess_one', 'playback_one'
    # Want ability to rercord a single run, multiple runs, recpocess a single run, reprocess multiple runs, or playback a single run
    # Playback would just be for plotting, using the recorded obs data not the raw data
    RECORD_MODE = 'reprocess_one' # 'record', 'record_one', 'reprocess', 'reprocess_one', 'playback_one'
    keyboard_control = True # Set to True to use keyboard control
    # TODO: Addd this capability later
    # use_manual_control = True
    # no_point_cloud = False
    PLOT = True # Plotting for Debugging
    # DIR_NAME = 'data_mapping_ctl1_sweep_fix_raw_fix/'
    DIR_NAME = 'test_FEE_index/'
    RAW_DIR_NAME = DIR_NAME + 'raw/'
    REPROCESSED_SUFFIX = '_reprocessed/'
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.76_2025-04-13--2111.40'

    # moved forward in x straight for a while, then turned to left to 90 deg in slow sweep, pushed forward for a bit, then backed up,
    # angled a bit further to the left then pushed forward (hit bump and blade ran into ground prettty deep then recovered) continued forward
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.76_2025-05-05--1429.56'
    # filename_prefix = 'debug_recording_obs_soil-Clay_rd-0_depth-0.2_vel-0.76_2025-05-09--0441.56'
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.76_2025-05-10--2040.11' # flat 15 sec test
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-50_depth-0.1_vel-0.76_2025-05-10--2127.22' # flat 15 sec test but with 50% density
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-70_depth-0.1_vel-0.76_2025-05-10--2142.17' # flat 15 sec test but with 70% density
    filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.76_2025-05-14--0328.38'
    filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.76_2025-05-14--0340.49'
    filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.76_2025-05-14--0401.20'#10 to 65 with correct position
    filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.76_2025-05-14--0412.58' # 10 to 90, best one, but need to slow down, change scale of plots
    filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--0432.34' # 10 to 90 new best, slowed to .5 too hard and still too fast
    filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--0442.38' # 10 to 70, slowed to 0.5... Not much difference between strip and rest...
    filename_prefix = 'debug_recording_obs_soil-Clay_rd-10_depth-0.1_vel-0.5_2025-05-14--0458.04' # BEST! Trying 10 to 100 but with clay and aiming for 0.5 but allowin backing up at -1, depth 0.1
    # filename_prefix = 'debug_recording_obs_soil-Clay_rd-10_depth-0.1_vel-0.5_2025-05-14--0510.46' # better 10-100, clay, longer
    # filename_prefix = 'debug_recording_obs_soil-Clay_rd-10_depth-0.1_vel-0.5_2025-05-14--1106.04' # 90 sec two seprate straight cuts 10-100 clay
    filename_prefix = 'debug_recording_obs_soil-Clay_rd-10_depth-0.1_vel-0.5_2025-05-14--1121.03' # 10-100 clay two seprate straight cuts but with lower -.05 max dist above surface during non-raise arm
    # filename_prefix = 'debug_recording_obs_soil-Clay_rd-10_depth-0.1_vel-0.5_2025-05-14--1133.29' # Now make it 2m wide instead of 3, 10-80 clay, max dist above surface 0.0
    # filename_prefix = 'debug_recording_obs_soil-Clay_rd-10_depth-0.1_vel-0.5_2025-05-14--1147.12' # still clay 2m, 10-90, max depth above surface -0.05 again, 
    # filename_prefix = 'debug_recording_obs_soil-Clay_rd-10_depth-0.3_vel-0.5_2025-05-14--1155.29' #try changing cut setpoint to .3
    # filename_prefix = 'debug_recording_obs_soil-Clay_rd-10_depth-0.2_vel-0.5_2025-05-14--1202.04' #trying .2 with min height 0.0
    # BELOW is the right combination for getting something meaningful with FEE index map
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--1210.36' # going back to loam with .1 depth, 10-80, 0.0 min height
    # Loam (appears to have most variation in the force with respect to relative density)
    # starting at 10% going to 80% - not too hard so the blade can still cut, but significant enough to cause a change in the force
    # max forward speed of 0.5 and make sure to have the vehicle reach this speed during the cut so that it doesn't stall out and oscillate the lift
    # A desired depth of cut of 0.1m and a max dist above surface of 0.0m to keep the blade engaged
    # perform multiple passes relatively perpendicular to the dense strip to get multiple estimates
    # run for 45*4 to get 4 sweeps and start the vehicle out on one side to enable just moving in one direction
    # Use version 8 of the trained model (with pitch correction and use of action in input)
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--1248.35' # Figure run hopefully (almost) - 2 reverse pass
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--1323.31' # try again but DON't turn around (normalization issue in model. poses not being transformed correctly  I think) all forward
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--1655.07' # single sweep at center of map (trying with q=0 now)
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--1904.16' # trying 2 passes again - much better with pitch fix
    
    #short testing runs
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.76_2025-05-14--0340.49'
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--1655.07' # single sweep at center of map (trying with q=0 now)
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-15--1132.16'  dont use for some reason...
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-15--1136.07'
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-15--1148.55' # screenshot end run .1 depth
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.0_vel-0.5_2025-05-15--1154.02' # zero depth screenshot
    # all recordings before had incorrect final heightmap without merging of particles
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.0_vel-0.5_2025-05-15--1208.19' # with 0 depth command and fixed merging 14 sec
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-15--1211.03' # with .1 depth command and fixed merging 7 sec
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-15--1247.20' # 14 sec with reverse .1 depth

    # Heightmap error plot run - REMEMBER TO DISABLE LIDAR - line 790 world: em_disable_lidar = True
    filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-15--1303.34'

    # FEE Index run - REMEMBER TO ENABLE LIDAR - line 790 world: em_disable_lidar = False
    # filename_prefix = 'debug_recording_obs_soil-Loam_rd-10_depth-0.1_vel-0.5_2025-05-14--1916.20' # trying again multiple passes # right one I think

    playback_one_filename = filename_prefix + '.npz'
    reprocess_one_filename = filename_prefix + '.pickle'

    # Not used during reprocessing or playback
    N_rec = 60* 14
    # N_rec = 60 * 45 * (4) # 4ish sweeps
    # N_rec = 60 *45 *2 # 1 sweep

    # Configure the seeds for reproducibility
    rnd_seed = 5
    # rnd_seed = None # TODO: SET TO None for dataset recording
    # WARNING: EM does not seem to be able to be made reproducible currently. IDK what the source of this is.
    # This affects the controller as well because it uses the EM to get the depth of cut.
    # For flat ground the blade z pos can be used in place of d_prime, (see action selection in record_run)

    # For resuming reprocessing
    file_start_number = 0
    if RECORD_MODE in ['reprocess', 'reprocess_one']:
        NEW_DIR_NAME = DIR_NAME.rstrip('/') + REPROCESSED_SUFFIX
        if not os.path.exists(NEW_DIR_NAME):
            os.makedirs(NEW_DIR_NAME)
        else:
            warnings.warn("Directory {} already exists. Files may be overwritten".format(NEW_DIR_NAME))

        if RECORD_MODE == 'reprocess_one':
            file_start_number = 0 # TODO: Set to the file number to start at
            files = [reprocess_one_filename]
        else: # RECORD_MODE == 'reprocess'
            # Get all the files in the directory
            files = os.listdir(RAW_DIR_NAME)
            # Get the files in order
            files.sort()
        I = len(files)
        i = file_start_number
        env = None
        for raw_filename in files[file_start_number:]:
            soil_type, relative_density, cut_depth, forward_velocity = parse_filename(raw_filename, is_raw=True)
            full_raw_filename = RAW_DIR_NAME + '/' + raw_filename
            env_options = dict( playback = True,
                            recorded_data_filename = full_raw_filename,
                            record_raw = False,)
                            #, no_point_cloud=no_point_cloud)
            print("----------------------------------")
            print("Reprocessing Trial with Soil Type: {}, Relative Density: {}, Cut Depth: {}, Forward Velocity: {}".format(soil_type, relative_density, cut_depth, forward_velocity))
            print("Reprocessing: {}".format(full_raw_filename))
            print("Trial {}/{} = {:.2f}%".format(i+1, I, (i+1)/I*100))
            recording_filename = NEW_DIR_NAME + '/' + raw_filename.replace('.pickle', '.npz')
            env = record_run(env=env, seed=rnd_seed, env_options=env_options, PLOT=PLOT, recording_filename=recording_filename)
            rnd_seed = None # Don't need to set the seed again
            print("Reprocessed: {}".format(recording_filename))
            print("----------------------------------")
            i += 1
    elif RECORD_MODE == 'playback_one': # Really just plotting
        playback_one_filename = DIR_NAME + '/' + playback_one_filename
        soil_type, relative_density, cut_depth, forward_velocity = parse_filename(playback_one_filename, is_raw=False)
        print("----------------------------------")
        print("Playback Trial with Soil Type: {}, Relative Density: {}, Cut Depth: {}, Forward Velocity: {}".format(soil_type, relative_density, cut_depth, forward_velocity))
        print("Playback: {}".format(playback_one_filename))
        plot_recorded_data(playback_one_filename, None)
        print("Played Back: {}".format(playback_one_filename))
        print("----------------------------------")
    elif RECORD_MODE == 'record' or RECORD_MODE == 'record_one':
        env = None
        # mode = 'human_follow' # set to None for no rendering
        mode = 'machine_follow'
        # mode = None
        record_raw = True
        # plt.ioff()
        if not os.path.exists(DIR_NAME):
            os.makedirs(DIR_NAME)
        TRIAL_NAME_PREFIX = 'debug_recording_obs'

        # Define parameter ranges
        # For real data collection
        # soil_types = ["Sand", "Clay", "Loam", "Gravel"]
        # relative_densities = list(range(0, 101, 10))
        # cut_depths = [round(x, 2) for x in np.arange(0.05, 0.31, 0.05)]
        # forward_velocities = [round(x, 2) for x in np.arange(0.3, 1.1, 0.23)]

        # For fast dataset collection
        soil_types = ["Sand", "Clay", "Loam", "Gravel"]
        relative_densities = list(range(0, 101, 20))
        cut_depths = [round(x, 2) for x in np.arange(0.1, 0.31, 0.1)]
        forward_velocities = [round(x, 2) for x in np.arange(0.3, 1.1, 0.23)]

        # For resuming interrupted trials
        start_soil_type = "Loam"
        start_relative_density = 10
        start_cut_depth = 0.1
        start_forward_velocity = 0.5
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
                        timestr = time.strftime("%Y-%m-%d--%H%M.%S")
                        configstr = "_soil-{}_rd-{}_depth-{}_vel-{}_".format(soil_type, relative_density, cut_depth, forward_velocity)
                        recording_filename = DIR_NAME+"/"+TRIAL_NAME_PREFIX + configstr + timestr + ".npz"
                        full_raw_filename = RAW_DIR_NAME+"/"+TRIAL_NAME_PREFIX + configstr + timestr + ".pickle"
                        # Parse filename to pull out soil_type, relative_density, cut_depth, forward_velocity

                        print("----------------------------------")
                        print("Starting Trial with Soil Type: {}, Relative Density: {}, Cut Depth: {}, Forward Velocity: {}".format(soil_type, relative_density, cut_depth, forward_velocity))
                        print("Filename: {}".format(recording_filename))
                        print("Trial {}/{} = {:.2f}%".format(i+1, I, (i+1)/I*100))
                        print("----------------------------------")
                        # TODO: Add options here as needed
                        env_options = dict(soil_type=soil_type,
                                           init_rel_density=relative_density,
                                           record_raw=record_raw,
                                           recorded_data_filename=full_raw_filename,
                                           render_mode=mode)
                        env = record_run(N=N_rec, env=env, seed=rnd_seed, env_options=env_options, PLOT=PLOT, recording_filename=recording_filename,
                                         forward_velocity=forward_velocity, cut_depth=cut_depth, keyboard_control=keyboard_control)
                        rnd_seed = None # Don't need to set the seed again
                        # Print percentage completion and number of trials
                        i += 1
                        debug = 0

    # env.close()

    debug = 0
    # Be nice to yourself. You are doing a good job. :)