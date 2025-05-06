# Python Script to model the Fundamental Equation of Earthmoving
import math
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.optimize import basinhopping
import matplotlib.pyplot as plt
import os
import warnings

def cot(r_angle):
    return 1/math.tan(r_angle)



def FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, s_q=0.5, vx=2.0, vz=0.0, Fx_dir = 1.0, c1=10, beta=None, min_force=True, minimizer='fast', print_ang_sum=True, print_components=False, clip_angsum=False, return_components=False):

    # ## Parameters
    # # Soil properties
    # phi = 30/180*math.pi    # soil internal friction angle
    # c = 52.5                # soil cohesion
    # gamma = 19.5            # specific weight of the soil

    # # Soil/Tool properties
    # delta = 17/180*math.pi  # tool/soil friction angle
    # c_a = c/2               # tool/soil adhesion

    # # Geometric parameters
    # d = 0.4                 # tool penetration depth
    # alpha = 0/180 * math.pi # soil slope inclination angle
    # rho = 10/180*math.pi    # tool/soil angle

    # # Outside Forces
    # Q = 10                   # surcharge force per tool width

    # vx and vz are for scaling
    # If not provided set to a larger value keep the scaling from having a significant effect

    # Change this if you change limits in importData.py
    angsum_buffer_deg = 2
    # angsum = delta + rho + phi + beta
    angsumClipBounds = [(0.0+angsum_buffer_deg)*math.pi/180, (180- angsum_buffer_deg)*math.pi/180]

    if Fx_dir < 0:
        # Flip the direction of the velocity along the x axis since we are cutting in the negative x direction
        vx = -vx

    def clip_angsum(angsum_no_limits):
        if clip_angsum:
            # Making these limits the same as those in importData.py 
            angsum = max(angsumClipBounds[0], min(angsum_no_limits, angsumClipBounds[1]))
        else:
            angsum = angsum_no_limits
        return angsum

    def N_gamma_fn(beta, print_ang_sum=False):

        # Model outputs
        # beta:                   soil failure angle
        # F:                      cutting force per tool width

        angsum_no_limits = delta + rho + phi + beta
        angsum = clip_angsum(angsum_no_limits)

        # Weight of soil wedge coeficient
        N_gamma = ( (cot(rho) + cot(beta)) * math.sin(alpha + phi + beta) ) / (2 *  math.sin(angsum) )

        # Hack to fix bug with basin hopping see https://github.com/scipy/scipy/issues/7799
        scale_N_gamma = 1000
        intercept_N_gamma = 5
        violation1 = 0
        violation2 = 0
        if ( angsum_no_limits <= 0):
            violation1 = abs(angsum_no_limits)
        elif(angsum_no_limits >= math.pi):
            violation1 = abs(angsum_no_limits - math.pi)
        if (beta <= 0):
            violation2 = abs(beta)
        elif(beta >= math.pi/2):
            violation2 = abs(beta - math.pi/2)
        if (violation1 > 0 or violation2 > 0):
            N_gamma = (violation1+violation2)*scale_N_gamma + intercept_N_gamma
            

        if ( print_ang_sum):
            print("ang_sum = delta + rho + phi + beta = " + str(angsum_no_limits*180/math.pi))

        return N_gamma

    def FEE_fn(beta, print_ang_sum=False, print_components=False, return_components=False):

        # Model outputs
        # beta:                   soil failure angle
        # F:                      cutting force per tool width

        angsum_no_limits = delta + rho + phi + beta
        angsum = clip_angsum(angsum_no_limits)
        D = math.sin(angsum)
        A = 1/D

        # Weight of soil wedge coeficient
        N_gamma = N_gamma_fn(beta,print_ang_sum)
        # Surcharge force coeficient
        N_Q = ( math.sin(alpha + phi + beta)) / D
        # Cohesive/Normal forces?
        N_c = ( math.cos(phi) ) / ( math.sin(beta) * D )
        # Adhesive force coeficient
        N_a = ( - math.cos(rho + phi + beta)) / ( math.sin(rho) * D )

        C_gamma = w * (gamma * pow(d,2) * N_gamma)
        C_c = w * (c * d * N_c)
        C_q = s_q*(Q * N_Q) # Since Q is surcharge force not surcharge force per unit width we don't want w here
        C_a = w * (c_a * d * N_a)
        F = C_gamma + C_q + C_c + C_a
        if print_components:
            print("C_gamma = {}, C_q = {}, C_c = {}, C_a = {}".format(C_gamma, C_q, C_c, C_a))

        # F = w * (gamma * pow(d,2) * N_gamma + c * d * N_c + Q * N_Q + c_a * d * N_a)
        if return_components:
            components = {"N_c": N_c, "N_gamma": N_gamma, "N_Q": N_Q, "N_a": N_a, "angsum": angsum, "D": D, "A": A, "F": F, "beta": beta}
        else:
            components = None
        return F, components

    class MyBounds(object):
        def __init__(self, delta, rho, phi, betamax=math.pi/2, betamin= 0 , angsummin=0, angsummax=math.pi, fmin=0.0):
            self.delta = delta
            self.rho = rho
            self.phi = phi
            self.xmax = np.array([betamax,betamax])
            self.xmin = np.array([betamin,betamin])
            self.angsummax = np.array([angsummax,angsummax])
            self.angsummin = np.array([angsummin,angsummin])
            self.fmin = fmin
        def __call__(self, **kwargs):
            beta = kwargs["x_new"]
            f_new = kwargs["f_new"]
            # print("beta = " + str(beta))
            # print("xmax = " + str(self.xmax))
            # print("xmin = " + str(self.xmin))
            tmax = bool(np.all(beta <= self.xmax))
            tmin = bool(np.all(beta >= self.xmin))
            # print("tmin = " + str(tmin))
            # print("tmax = " + str(tmax))
            fvalid = f_new > self.fmin
            ang_sum = delta + rho + phi + beta
            asmax = bool(np.all(ang_sum <= self.angsummax))
            asmin = bool(np.all(ang_sum >= self.angsummin))
            # if not asmax or not asmin:
            #     print("ang_sum = delta + rho + phi + beta = " + str(ang_sum*180/math.pi))
            #     # print("beta = " + str(beta*180/math.pi))
            #     print("beta = " + str(beta))
            # if not (tmax and tmin and fvalid and asmax and asmin):
            #     print("beta = " + str(beta))
            #     print("ang_sum = " + str(ang_sum*180/math.pi))
            #     print("tmin = " + str(tmin))
            #     print("tmax = " + str(tmax))
            #     print("fvalid = " + str(fvalid))
            #     print("asmax = " + str(asmax))
            #     print("asmin = " + str(asmin))
            return tmax and tmin and fvalid and asmax and asmin

    def debug(x, f, accepted):
        return
        beta = x[0]
        ang_sum = delta + rho + phi + beta
        print("----------------------------------")
        print("beta = " + str(beta))
        print("f(beta={})={}, \tIs accepted: {}".format(round(beta*180/math.pi,3),round(f, 3), int(accepted)))
        print("ang_sum = delta + rho + phi + beta = " + str(ang_sum*180/math.pi))
        print("----------------------------------")

    # Scale delta and c with velocity
    ib = np.array([-math.cos(rho-alpha), math.sin(rho-alpha)])
    v = np.array([vx,vz])
    if v.shape == (2,1):
        v = v[:,0]
    vbw = v.dot(ib)
    scale = math.tanh(-c1*vbw)
    delta = scale*delta
    c_a = scale*c_a
    
    if d <= 0: # or abs(vx) < 0.1: # If we're not cutting, the model is invalid. Return 0
        F = 0
    elif min_force:
        if minimizer=='fast':
            res = minimize_scalar(N_gamma_fn, bounds=[5/180 * math.pi, 60/180 * math.pi ], method='bounded')
            beta = res.x
        elif minimizer=='accurate':
            minimizer_kwargs = {"method": "BFGS"}
            mybounds = MyBounds(delta, rho, phi)
            beta_init = np.pi/4 - 0.5*phi
            res = basinhopping(N_gamma_fn, beta_init, minimizer_kwargs=minimizer_kwargs, niter=50, T=0.1, stepsize=0.1, accept_test=mybounds, callback=debug)
            beta = res.x[0]
        elif minimizer== 'beta_from_phi':
            # Compute beta from phi with some assumptions about the other soil properties
            # see: https://eng.libretexts.org/Bookshelves/Civil_Engineering/Book%3A_The_Delft_Sand_Clay_and_Rock_Cutting_Model_(Miedema)/02%3A_Basic_Soil_Mechanics/2.10%3A_Passive_Soil_Failure
            beta = np.pi/4 - 0.5*phi
        elif minimizer == "beta_from_phi_fast":
            # Boud it around the beta from phi value
            beta_init = np.pi/4 - 0.5*phi
            beta_buffer = 0.1
            bounds = [beta_init - beta_buffer, beta_init + beta_buffer]
            res = minimize_scalar(N_gamma_fn, bounds=bounds, method='bounded')
            beta = res.x
        if print_ang_sum:
            print("beta = " + str(beta*180/math.pi))

        F, components = FEE_fn(beta, print_ang_sum=print_ang_sum, return_components=return_components)
    elif beta is not None:
        F, components = FEE_fn(beta, print_ang_sum = print_ang_sum, print_components=print_components, return_components=return_components)
    else:
        beta = np.arange(1/180 * math.pi, 89/180 * math.pi , 1/180 * math.pi)
        F_list = []
        assert return_components == False, "Cannot return components when computing multiple beta values"
        for b in beta:
            F, _ = FEE_fn(b)
        components = None
        F = np.array(F_list)

    # Break into X and Z components using numpy
    ang = np.pi/2 - rho - delta + alpha
    fxz_ = np.stack((np.cos(ang), np.sin(ang)))
    Fx = F * fxz_[0]
    Fz = F * fxz_[1]

    # Flip the direction of the force if we are cutting in the negative x direction
    if Fx_dir < 0:
        Fx = -Fx
    
    if return_components:
        # Add fxz_, delta_prime, c_a_prime, s, to components
        components["fxz_"] = fxz_
        components["delta_prime"] = delta
        components["c_a_prime"] = c_a
        components["s"] = scale
        components["C1"] = c1
    if return_components:
        return F, beta, Fx, Fz, components
    else:
        return F, beta, Fx, Fz

# Hack to get kwargs to work with FEE() without breaking other things
def FEE_kwargs(phi=None, c=None, gamma=None, delta=None, c_a=None, d=None, alpha=None, rho=None, w=None, Q=None, s_q=0.5, vx=2.0, vz=0.0, Fx_dir = 1.0, c1=10, beta=None, min_force=True, minimizer='fast', print_ang_sum=True, print_components=False, clip_angsum=False):
    return FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, s_q=s_q, vx=vx, vz=vz, Fx_dir = Fx_dir, c1=c1, beta=beta, min_force=min_force, minimizer=minimizer, print_ang_sum=print_ang_sum, print_components=print_components, clip_angsum=clip_angsum)

def plot_FEE_F_v_beta_for_phi(phi=0.5, c=52.5, gamma=19.5, delta=0.3, c_a_mult=0.1, d=0.4, alpha=0.0, rho=1.3, w=3.164, Q=10.0):
    c_a = c * c_a_mult
    F, beta = FEE(phi, c, gamma, delta, c_a, d, alpha, rho, Q, min_force=False)
    F_min, beta_min = FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, min_force=True, minimizer='accurate')
    plt.plot(beta * 180 / math.pi, F)
    min_coords = [beta_min * 180 / math.pi, F_min]
    plt.plot(min_coords[0], min_coords[1], marker="o", markersize=20, markeredgecolor="red", markerfacecolor="red")
    plt.xlabel('beta (deg)')
    plt.ylabel('F')
    plt.title("Failure Force vs. Failure Angle")
    plt.text(min_coords[0], min_coords[1]+(max(F)-min(F))*0.1, "beta = {:.1f}".format(min_coords[0]) + ', F = {:.1f}'.format(min_coords[1]), fontsize=12 )


def plot_FEE_F_v_beta(phi=0.75, c=1105, gamma=14635, delta=0.17, c_a=200, d=0.1, alpha=0.0, rho=1.39, w=3.164, Q=0.0):
    F, beta = FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, min_force=False)
    F_min, beta_min = FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, min_force=True, minimizer='accurate')
    fig = plt.figure(1)
    fig.clf()
    ax = fig.gca()
    ax.plot(beta * 180 / math.pi, F)
    min_coords = [beta_min * 180 / math.pi, F_min]
    ax.plot(min_coords[0], min_coords[1], marker="o", markersize=20, markeredgecolor="red", markerfacecolor="red")
    ax.set_xlabel('beta (deg)')
    ax.set_ylabel('F')
    plt.title("Failure Force vs. Failure Angle")
    ax.text(min_coords[0], min_coords[1]+(max(F)-min(F))*0.1, "beta = {:.1f}".format(min_coords[0]) + ', F = {:.1f}'.format(min_coords[1]), fontsize=12 )


def plot_FEE_F_v_d(phi=0.5, c=52.5, gamma=19.5, delta=0.3, c_a_mult=0.5, alpha=0.0, rho=1.3, w=3.164, Q=10.0):
    c_a = c * c_a_mult
    d_range = np.arange(0,1,0.01)
    d_len = len(d_range)
    F = np.zeros(d_len)
    beta = np.zeros(d_len)
    for ind, d in enumerate(d_range):
        f, b = FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, min_force=True, minimizer='accurate',print_ang_sum=False)
        F[ind] = f
        beta[ind] = b
    fig = plt.figure(1)
    fig.clf()
    ax = fig.gca()
    ax.plot(d_range, F)
    ax.set_xlabel('d (m)')
    ax.set_ylabel('F')
    plt.title("Failure Force vs. Depth of Cut")
    ind = int(d_len/2)
    ax.plot(d_range[ind], F[ind], marker="o", markersize=20, markeredgecolor="red", markerfacecolor="red")
    ax.text(d_range[ind], F[ind]+(max(F)-min(F))*0.1, 'd = {:.1f}'.format(d_range[ind]) + ', F = {:.1f}'.format(F[ind]) + ', beta = {:.1f}'.format(beta[ind]*180/math.pi), fontsize=12 )

# TODO: Resume here modifying these to support multiple transforms...
def R_z(theta):
    """Rotation matrices about the z axis for a vector of thetas"""
    theta = np.asarray(theta)
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    zeros = np.zeros_like(theta)
    ones = np.ones_like(theta)
    return np.stack([
        np.stack([cos_theta, -sin_theta, zeros], axis=-1),
        np.stack([sin_theta, cos_theta, zeros], axis=-1),
        np.stack([zeros, zeros, ones], axis=-1)
    ], axis=-2)

def get_FEE_transform(blade_position, blade_orientation):
    """Obtain the transform from the world to FEE frame (will convert world/map frame data into FEE frame data)
    
    The FEE frame z axis is aligned with the world frame z axis, and the frame is yawed such that the FEE x axis is equal to the 
    projection of the blade x axis onto the world frame x-y plane. The FEE frame is located at the center point of the blade for now."""
    
    # Ensure blade_position is either (n, 3) or (3,)
    if blade_position.ndim == 1 and blade_position.shape[0] == 3:
        blade_position = blade_position.reshape(1, 3)
    elif blade_position.ndim != 2 or blade_position.shape[1] != 3:
        raise ValueError("blade_position must be of shape (n, 3) or (3,)")

    # Ensure blade_orientation is either (n, 3) or (3,)
    if blade_orientation.ndim == 1 and blade_orientation.shape[0] == 3:
        blade_orientation = blade_orientation.reshape(1, 3)
    elif blade_orientation.ndim != 2 or blade_orientation.shape[1] != 3:
        raise ValueError("blade_orientation must be of shape (n, 3) or (3,)")
    
    n = blade_position.shape[0]
    assert blade_orientation.shape[0] == n, "blade_position and blade_orientation must have the same number of rows"

    yaw = blade_orientation[:,2]
    R_FM = R_z(-yaw)
    # This is the orientation of the blade in the world frame expressed as extrinsic euler angles
    # We want just the yaw of the blade in the world frame
    # TODO: Could make the FEE point the bottom of the blade instead of the center of the blade which may help with network training
    T_FM = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
    T_FM[:,0:3, 0:3] = R_FM
    T_FM[:,0:3, 3] = -blade_position[:, 0:3]
    return T_FM

# TODO: add function to transform all of the data into the FEE frame
# def transform_FEE_data(data, T_FM):

def extract_FEE_params(data, em_metadata, s_q, use_EM, use_atan, vel_scaling, window_len, override_sq):
    window_len = max(window_len, 1)
    N = data['action'].shape[0]
    metadata = data['metadata'][()]
    phi = metadata['soil_internal_friction_angle']
    delta = metadata['soil_tool_friction_angle']
    if use_atan: # This is to compensate for improper encoding of the friciton angles in the metadata
        phi = math.atan(phi)
        delta = math.atan(delta)
    c = metadata['soil_cohesion']
    gamma = metadata['soil_moist_unit_weight']
    c_a = metadata['soil_tool_adhesion']
    # Read s_q from metadata for new datasets
    if not override_sq:
        if 'surcharge_contribution_factor' in metadata:
            s_q = metadata['surcharge_contribution_factor']
        else:
            warnings.warn("s_q not found in metadata, using override value {}".format(s_q))

    # blade velocity is in m/s in world coordinates
    vel_M = data['blade_linear_velocity']
    vx = np.zeros((N))
    vz = np.zeros((N))
    if not vel_scaling:
        vx = vx*0.0 + 2.0
        vz = vz*0.0
    else:
        # We need to transform this blade velocity into a coordinate frame with the z axis aligned with the world z axis
        # and the x axis aligned with the projection of the blade x axis onto the world xy plane. Let us refer to this new frame
        # as the FEE frame F.
        T_FM = get_FEE_transform(data['blade_position'], data['blade_orientation'])
        # Transform the velocity into the FEE frame
        vel_F = np.einsum('ijk,ik->ij', T_FM[:, 0:3, 0:3], vel_M)
        for i in range(N):
            b = max(0, i-window_len+1)
            e = i+1 # end is inclusive
            vx[i] = np.mean(vel_F[b:e,0])
            # z 
            vz[i] = np.mean(vel_F[b:e,2])
    
    if use_EM:
        def expand_em_metadata(sweep_param, n_steps):
            if sweep_param.shape == ():
                # Also use np.broadcast_to to save data
                # sweep_param = np.repeat(sweep_param, n_steps)
                sweep_param = np.broadcast_to(sweep_param, n_steps)
            return sweep_param

        # em_metadata = data['em_metadata'][()]
        step = None
        for s, sweep in enumerate(em_metadata):
            step_sweep = sweep['step']
            n_steps = len(step_sweep)
            d_sweep = expand_em_metadata(sweep['d'], n_steps)
            rho_sweep = expand_em_metadata(sweep['rho'], n_steps)
            alpha_sweep = expand_em_metadata(sweep['alpha'], n_steps)
            w_sweep = expand_em_metadata(sweep['w'], n_steps)
            Q_sweep = expand_em_metadata(sweep['Q'], n_steps)
            # Support having forces in the reverse direction (-x)
            # Transform the translation direction into the FEE frame using the starting position of the blade
            T_FM_sweep_start = T_FM[sweep['step'][0], :, :]
            t_dir = T_FM_sweep_start[0:2,0:2] @ sweep['t_dir']
            F_xdir_sweep = expand_em_metadata(t_dir[0], n_steps)
            if abs(t_dir[0]) < 0.8:
                # Not sure this is an issue, but throwing this in for now
                warnings.warn("Sweep {} has a t_dir of {} which may be a problem? Throwing out".format(s, t_dir))
                continue
            if step is None:
                step = step_sweep
                d = d_sweep
                rho = rho_sweep
                alpha = alpha_sweep
                w = w_sweep
                Q = Q_sweep
                F_xdir = F_xdir_sweep
            else:
                step = np.concatenate((step, step_sweep))
                d = np.concatenate((d, d_sweep))
                rho = np.concatenate((rho, rho_sweep))
                alpha = np.concatenate((alpha, alpha_sweep))
                w = np.concatenate((w, w_sweep))
                Q = np.concatenate((Q, Q_sweep))
                F_xdir = np.concatenate((F_xdir, F_xdir_sweep))

    else:
        # TODO: if we want to not use the EM data, then we need to rework this for the CTL using the raw data and assuming a flat surface perhaps
        # Disabling for now
        raise NotImplementedError("EM data not implemented yet")
        # old_pos is a flag to use the old position data format:
        #     position: [blade x position, chassis z position, blade z position (bottom of blade)]
        # instead of the new format:
        #     position: [blade x position, blade z position (bottom of blade), chassis x position, chassis z position]
        if data['position'].shape[1] == 3 and not old_pos:
            warnings.warn("Old position data format detected but not specified. Set old_pos=True")
            old_pos = True
        if 'soil_surface_inclination_angle' in metadata:
            alpha = metadata['soil_surface_inclination_angle']
        else:
            alpha = 0.0

        if 'projected_blade_angle_to_horizontal' in metadata:
            rho_prime = metadata['projected_blade_angle_to_horizontal']
        else:
            rho_prime = (90-metadata['blade_angle_deg'])*math.pi/180
        
        # Assume forces are in the direction of x velocity
        F_xdir = np.sign(vx)*1.0
        # Correct rho_prime for moving in the opposite direction
        rho_prime = np.repeat(rho_prime, N)
        rho_prime[F_xdir == -1.0] = np.pi - rho_prime[F_xdir == -1.0]

        rho = alpha + rho_prime
        w = metadata['tool_width']
        Q = data['surchargeForce'][:,0]
        soil_surface_height = metadata['cut_depth_offset']
        # TODO: Revisit this for sloped surfaces. This is assuming the measured position is 
        if old_pos:
            d_prime = -(data['position'][:,2] - soil_surface_height)
        else:
            soil_height = np.tan(alpha)*(data['position'][:,0]+metadata['blade_x_offset']) + metadata['soil_slope_z_offset']
            d_prime = soil_height -(data['position'][:,1] - soil_surface_height)
        d = d_prime * np.sin(rho)/np.sin(rho-alpha)
        N = data['position'].shape[0]
        step = np.arange(N)

    # Return as a dictionary
    params =  {
        'phi': phi,
        'c': c,
        'gamma': gamma,
        'delta': delta,
        'c_a': c_a,
        'alpha': alpha,
        'rho': rho,
        'w': w,
        'Q': Q,
        's_q': s_q,
        'd': d,
        'vx': vx,
        'vz': vz,
        'vx_M': vel_M[:,0],
        'vz_M': vel_M[:,1],
        'Fx_dir': F_xdir
    }
    # Make sure they are all numpy arrays with a shape of at least 1
    for key in params:
        if not isinstance(params[key], np.ndarray):
            params[key] = np.array([params[key]], dtype=np.float32)
    
    all_param_names = ["phi", "c", "gamma", "delta", "c_a", "alpha", "rho", "w", "Q", "s_q", "d", "vx", "vz", "Fx_dir"]
    # Determine which parameters are changing
    em_params = []
    variable_params = []
    for param_name in all_param_names:
        if params[param_name].shape[0] == 1:
            continue
        elif params[param_name].shape[0] == N:
            variable_params.append(param_name)
        elif params[param_name].shape[0] == len(step):
            em_params.append(param_name)
        else:
            raise ValueError("Parameter {} has an invalid shape".format(param_name))
    return params, all_param_names, variable_params, em_params, step

def load_log_data(fpath):
    data = np.load(fpath, allow_pickle=True)
    return data

def compute_FEE_forces(params, step, all_param_names, variable_params, em_params, c1, dbeta=0.0):
    # Set args for FEE to determine beta for the run
    # test_args = {}
    # for param in all_param_names:
    #     test_args[param] = params[param][0]
    # # Override args 
    # test_args['d'] = 0.1 # Not used in computing beta.
    # test_args['Q'] = 0.0
    # # Note that with velocity scaling, beta will not be optimal for the entire run.
    # test_args['vx'] = 2.0 # * test_args['Fx_dir']
    # test_args['vz'] = 0.0
    # # TODO: Clean this up so we can just get beta from a funciton call
    # _, beta_, _, _ = FEE_kwargs(**test_args, c1=c1, min_force=True, minimizer='accurate',)
    # # beta = 23.0 * math.pi/180
    # beta += dbeta
    # print("beta + dbeta = {}".format((beta + dbeta)*180/math.pi))

    N_FEE = len(step)
    F_FEE = np.zeros((N_FEE,2))
    F_mag_FEE = np.zeros((N_FEE))
    for i, s in enumerate(step):
        params_s = {}
        for param in all_param_names:
            if param in variable_params:
                params_s[param] = params[param][s]
            elif param in em_params:
                params_s[param] = params[param][i]
            else:
                params_s[param] = params[param]

        if params_s['d'] > 0:
            F_mag_FEE[i], _, F_FEE[i,0], F_FEE[i,1] = FEE_kwargs(**params_s, c1=c1, min_force=True, print_ang_sum=False, print_components=False, minimizer='beta_from_phi_fast',clip_angsum=True)
            # print("Sum of angles = {}".format(180/math.pi *(alpha+beta[i]+delta+rho+phi)))
        else:
            F_mag_FEE[i] = 0
            F_FEE[i] = 0

        # if vx < min_vel:
        #     if i > 0:
        #         F_FEE[i,0] = F_FEE[i-1,0]
        #         F_FEE[i,1] = 0 # this part isn't quite right, but is close
        #     else:
        #         F_FEE[i,:] = 0
    return F_FEE, F_mag_FEE

def plot_FEE_vs_measured_log(fpath, use_EM=False, em_metadata=None, use_atan=False, remove_gravity=False, vel_scaling=True, dphi=0.0, dc=0.0, dgamma=0.0, ddelta=0.0, dc_a=0.0, dd=0.0, dalpha=0.0, drho=0.0, dw=0.0, dQ=0.0, s_q=0.5, dbeta=0.0, c1=10, window_len = 1, override_sq=False, old_pos=False):
    # old_pos is a flag to use the old position data format:
    #     position: [blade x position, chassis z position, blade z position (bottom of blade)]
    # instead of the new format:
    #     position: [blade x position, blade z position (bottom of blade), chassis x position, chassis z position]
    data = load_log_data(fpath)
    plot_FEE_vs_measured(data, use_EM=use_EM, em_metadata=em_metadata, use_atan=use_atan, remove_gravity=remove_gravity, vel_scaling=vel_scaling, dphi=dphi, dc=dc, dgamma=dgamma, ddelta=ddelta, dc_a=dc_a, dd=dd, dalpha=dalpha, drho=drho, dw=dw, dQ=dQ, s_q=s_q, dbeta=dbeta, c1=c1, window_len=window_len, override_sq=override_sq, old_pos=old_pos)

def plot_FEE_vs_measured(data, use_EM=False, em_metadata=None, use_atan=False, remove_gravity=False, vel_scaling=True, dphi=0.0, dc=0.0, dgamma=0.0, ddelta=0.0, dc_a=0.0, dd=0.0, dalpha=0.0, drho=0.0, dw=0.0, dQ=0.0, s_q=0.5, dbeta=0.0, c1=10, window_len = 1, override_sq=False, old_pos=False):
    params, all_param_names, variable_params, em_params, step = extract_FEE_params(data, em_metadata, s_q, use_EM=use_EM, use_atan=use_atan, vel_scaling=vel_scaling, window_len=window_len, override_sq=override_sq, old_pos=old_pos)

    # print("Original Parameters:")
    # print("phi={}, c={}, gamma={}, delta={}, c_a={}, alpha={}, rho={}, w={}, Q={}".format(phi, c, gamma, delta, c_a, alpha, rho, w, Q))

    # Increment parameters using provided deltas
    params['phi'] += dphi
    params['c'] += dc
    params['gamma'] += dgamma
    params['delta'] += ddelta
    params['c_a'] += dc_a
    params['alpha'] += dalpha
    params['rho'] += drho
    params['w'] += dw
    params['d'] += dd
    params['Q'] += dQ

    F_FEE, F_mag_FEE = compute_FEE_forces(params, step, all_param_names, variable_params, em_params, c1, dbeta=dbeta)

    F = data['cuttingForce']
    if remove_gravity:
        F[:,1] -= 400 * 9.81
    F_react = params['d'] * 287000.0
    simFEE = data['FEEForce'] #* w # Testing if vortex reports force/unit tool width
    f_fig = plt.figure()
    f_fig.clf()
    f_ax = f_fig.gca()
    d_ax = f_ax.twinx()
    f_ax.plot(F[:,0],'-r', label='X Force')
    f_ax.plot(F[:,1],'-b', label='Z Force') # Figure out where we want to account for gravity
    if use_EM:
        marker = 'o'
    else:
        marker = ''
    f_ax.plot(step, params['Q'],'-m', label='Surcharge Z Force', marker=marker, markersize=5)
    f_ax.plot(simFEE[:,0],'.r', label='Vortex FEE X Force')
    # f_ax.plot(simFEE[:,1],'.c', label='Vortex FEE Y Force')
    f_ax.plot(simFEE[:,2],'.b', label='Vortex FEE Z Force')
    if use_EM:
        marker = 'x'
    else:
        marker = ''
    f_ax.plot(step, F_FEE[:,0],'--r', label='FEE X Force', marker=marker, markersize=5, )
    # f_ax.plot(F_react[:],'-g', label='Linear Reaction Force')
    f_ax.plot(step, F_FEE[:,1],'--b', label='FEE Z Force', marker=marker, markersize=5, ) # TODO: Figure out where to flip sign
    f_ax.set_ylabel('Force (N)')
    if use_EM:
        marker = 'v'
    else:
        marker = ''
    d_ax.plot(step, params['d'],'-c', label='Cut Depth', marker=marker, markersize=5)
    # set y axis range for d_ax
    d_ax.set_ylim(-0.3, 0.3)
    d_ax.set_ylabel('Cut Depth (m)')
    h1, l1 = f_ax.get_legend_handles_labels()
    h2, l2 = d_ax.get_legend_handles_labels()
    f_ax.legend(h1+h2, l1+l2, loc=2)
    # Set fixed y limits
    f_ax.set_ylim(-40000, 40000)
    if use_EM:
        title_str = "Recorded Forces vs. FEE Forces with EM Derived Parameters"
    else:
        title_str = "Recorded Forces vs. FEE Forces with Vortex Psuedo-Ground Truth Parameters"

    plt.title(title_str)
    # Change size of figure
    f_fig.set_size_inches(8, 6)

    # plt.show()

    # plt.plot(d, F, marker="o", markersize=10, markeredgecolor="red", markerfacecolor="red")
    # plt.plot(d, FEE, marker="o", markersize=10, markeredgecolor="blue", markerfacecolor="blue")

def plot_FEE_ctl(data, em_metadata, c1=10, vel_scaling=True, window_len = 1, s_q=0.5, override_sq=False):
    params_em, all_param_names, variable_params_em, em_params_em, step_em = extract_FEE_params(data, use_EM=True, em_metadata=em_metadata, s_q=s_q, use_atan=False, vel_scaling=vel_scaling, window_len=window_len, override_sq=override_sq)
    F_FEE_em, F_mag_FEE_em = compute_FEE_forces(params_em, step_em, all_param_names, variable_params_em, em_params_em, c1)

    # Start with forces comparison (and depth and surcharge)
    F_M = data['cutting_force']
    # We need to transform this cutting force into a coordinate frame with the z axis aligned with the world z axis
    # and the x axis aligned with the projection of the blade x axis onto the world xy plane. Let us refer to this new frame
    # as the FEE frame F.
    T_FM = get_FEE_transform(data['blade_position'], data['blade_orientation'])
    # Transform the cutting force into the FEE frame
    F_F = np.einsum('ijk,ik->ij', T_FM[:, 0:3, 0:3], F_M)
    Q = data['soil_weight']
    f_fig = plt.figure()
    f_fig.clf()
    f_ax = f_fig.gca()
    d_ax = f_ax.twinx()
    f_ax.plot(F_F[:,0],'-r', label='X Force')
    f_ax.plot(F_F[:,1], '-g', label='Y Force') # Should be close to zero most of the time unless turning with the blade in the ground
    f_ax.plot(F_F[:,2],'-b', label='Z Force') # Figure out where we want to account for gravity
    f_ax.plot(Q[:,0],'-m', label='Sensed Surcharge Z Force') # From soil weight sensor
    f_ax.plot(step_em, params_em['Q'],'-m', label='EM Surcharge Z Force', marker='o', markersize=5)
    f_ax.plot(step_em, F_FEE_em[:,0],'--r', label='EM FEE X Force', marker='o', markersize=5)
    f_ax.plot(step_em, F_FEE_em[:,1],'--b', label='EM FEE Z Force', marker='o', markersize=5)
    f_ax.set_ylabel('Force (N)')

    # Second axis for cut depth
    d_ax.plot(step_em, params_em['d'],'-c', label='Cut Depth', marker='o', markersize=5)
    # set y axis range for d_ax
    d_ax.set_ylim(-0.3, 0.3)
    d_ax.set_ylabel('Cut Depth (m)')
    h1, l1 = f_ax.get_legend_handles_labels()
    h2, l2 = d_ax.get_legend_handles_labels()
    f_ax.legend(h1+h2, l1+l2, loc=2)
    # Set fixed y limits
    f_ax.set_ylim(-40000, 40000)
    plt.title("Comparison of Measured and EM-PGT Derived FEE Forces")
    # Change size of figure
    f_fig.set_size_inches(8, 6)

    # Now lets plot some more of the geometric parameters
    ang_fig = plt.figure()
    ang_ax = ang_fig.gca()
    ang_ax.plot(step_em, params_em['alpha']*180/np.pi, '-r', label='EM Alpha', marker='o', markersize=5)
    ang_ax.plot(step_em, params_em['rho']*180/np.pi, '-b', label='EM Rho', marker='o', markersize=5)
    ang_ax.set_ylabel('Angle (deg)')
    ang_ax.set_xlabel('Step')
    ang_ax.legend()
    plt.title("EM Derived FEE Angular Parameters")

    # Make a horizontal line for w pgt since it is constant
    w_fig = plt.figure()
    w_ax = w_fig.gca()
    w_ax.plot(step_em, params_em['w'], '-g', label='EM w', marker='o', markersize=5)
    w_ax.set_ylabel('Width (m)')
    w_ax.set_xlabel('Step')
    w_ax.legend()
    plt.title("EM Derived FEE Width Parameter")
    # Change size of figure
    ang_fig.set_size_inches(8, 6)
    w_fig.set_size_inches(8, 6)

    # Create plot for FEE velocity
    vel_fig = plt.figure()
    vel_ax = vel_fig.gca()
    vel_ax.plot(params_em['vx'], '-r', label='Filtered vx', marker='o', markersize=5)
    vel_ax.plot(params_em['vz'], '-g', label='Filtered vz', marker='o', markersize=5)
    vel_ax.plot(params_em['vx_M'], '-.r', label='vx_M', marker='o', markersize=5)
    vel_ax.plot(params_em['vz_M'], '-.g', label='vz_M', marker='o', markersize=5)
    vel_ax.plot(step_em, params_em['Fx_dir'], '-b', label='F_xdir', marker='o', markersize=5)
    vel_ax.legend()
    plt.title("Filtered Velocity and Force Direction")
    # Change size of figure
    vel_fig.set_size_inches(8, 6)

    debug = 1
def plot_FEE_param_comparison(data, em_metadata, c1=10, use_atan=False, vel_scaling=True, window_len = 1, s_q=0.5, override_sq=False, old_pos=False):
    # Make multiple plots to help compare FEE params from EM vs vortex pseudo-ground truth (PGT)
    # c_mult = 3.0
    # mu = 0.75
    # enable_a = 1.0
    params_pgt, all_param_names, variable_params_pgt, em_params_pgt, step_pgt = extract_FEE_params(data, use_EM=False, em_metadata=None, s_q=s_q, use_atan=use_atan, vel_scaling=vel_scaling, window_len=window_len, override_sq=override_sq, old_pos=old_pos)
    F_FEE_pgt, F_mag_FEE_pgt = compute_FEE_forces(params_pgt, step_pgt, all_param_names, variable_params_pgt, em_params_pgt, c1)
    params_em, all_param_names, variable_params_em, em_params_em, step_em = extract_FEE_params(data, use_EM=True, em_metadata=em_metadata, s_q=s_q, use_atan=use_atan, vel_scaling=vel_scaling, window_len=window_len, override_sq=override_sq, old_pos=old_pos)
    # params_em['c'] = params_em['c']*c_mult
    F_FEE_em, F_mag_FEE_em = compute_FEE_forces(params_em, step_em, all_param_names, variable_params_em, em_params_em, c1)

    # Start with forces comparison (and depth and surcharge)
    plot_vx_FEE = True
    F = data['cuttingForce']
    simFEE = data['FEEForce'] #* w # Testing if vortex reports force/unit tool width
    f_fig = plt.figure()
    f_fig.clf()
    f_ax = f_fig.gca()
    d_ax = f_ax.twinx()
    f_ax.plot(F[:,0],'-r', label='X Force')
    f_ax.plot(F[:,1],'-b', label='Z Force') # Figure out where we want to account for gravity
    f_ax.plot(step_pgt, params_pgt['Q'],'-m', label='PGT Surcharge Z Force')
    f_ax.plot(step_em, params_em['Q'],'-m', label='EM Surcharge Z Force', marker='o', markersize=5)
    if plot_vx_FEE:
        f_ax.plot(simFEE[:,0],'.r', label='Vortex FEE X Force')
        # f_ax.plot(simFEE[:,1],'.c', label='Vortex FEE Y Force')
        f_ax.plot(simFEE[:,2],'.b', label='Vortex FEE Z Force')

    f_ax.plot(step_pgt, F_FEE_pgt[:,0],'--r', label='PGT FEE X Force')
    # g = 9.81
    # m_q = (params_pgt['Q'] / g)
    # dt = (step_pgt[1:] - step_pgt[:-1])*(1/60.0)
    # a = (params_pgt['vx'][1:] - params_pgt['vx'][:-1])/dt
    # a = np.concatenate(([0.0],a))
    # a = np.clip(a, -0.25, 0.25)
    # a = a*enable_a
    # F_acell_q_comp_pgt = F_FEE_pgt[:,0] +  m_q * (g * mu + a) 
    # f_ax.plot(step_pgt, F_acell_q_comp_pgt,'--k', label='PGT FEE +friction X Force')
    f_ax.plot(step_em, F_FEE_em[:,0],'--r', label='EM FEE X Force', marker='o', markersize=5)
    # g = 9.81
    # m_q = (params_em['Q'][:] / g)
    # dt = (step_em[1:] - step_em[:-1])*(1/60.0)
    # vx = params_em['vx'][step_em][:]
    # a = (vx[1:] - vx[:-1])/dt
    # a = np.concatenate(([[0.0]],a))
    # a = np.clip(a, -0.25, 0.25)
    # a = a*enable_a
    # F_acell_q_comp_em = F_FEE_em[:,0] +  (m_q * (g * mu + a))[:,0]
    # f_ax.plot(step_em, F_acell_q_comp_em,'--k', label='EM FEE +friction X Force', marker='o', markersize=5)
    # f_ax.plot(F_react[:],'-g', label='Linear Reaction Force')
    f_ax.plot(step_pgt, F_FEE_pgt[:,1],'--b', label='PGT FEE Z Force')
    f_ax.plot(step_em, F_FEE_em[:,1],'--b', label='EM FEE Z Force', marker='o', markersize=5)
    f_ax.set_ylabel('Force (N)')
    # Second axis for cut depth
    d_ax.plot(step_pgt, params_pgt['d'],'-c', label='Cut Depth')
    d_ax.plot(step_em, params_em['d'],'-c', label='Cut Depth', marker='o', markersize=5)
    # set y axis range for d_ax
    d_ax.set_ylim(-0.3, 0.3)
    d_ax.set_ylabel('Cut Depth (m)')
    h1, l1 = f_ax.get_legend_handles_labels()
    h2, l2 = d_ax.get_legend_handles_labels()
    f_ax.legend(h1+h2, l1+l2, loc=2)
    # Set fixed y limits
    f_ax.set_ylim(-40000, 40000)
    plt.title("Comparison of PGT and EM Derived FEE Forces")
    # Change size of figure
    f_fig.set_size_inches(8, 6)

    # Now lets do a comparison of alpha, rho, and w
    ang_fig = plt.figure()
    ang_ax = ang_fig.gca()
    # Make a horizontal line for alpha pgt since it is constant
    assert len(params_pgt['alpha']) == 1
    ang_ax.axhline(y=params_pgt['alpha'][0], color='r', linestyle='--', label='PGT Alpha')
    ang_ax.plot(step_em, params_em['alpha'], '-r', label='EM Alpha', marker='o', markersize=5)
    ang_ax.plot(step_pgt, params_pgt['rho'], '--b', label='PGT Rho')
    ang_ax.plot(step_em, params_em['rho'], '-b', label='EM Rho', marker='o', markersize=5)
    ang_ax.legend()
    plt.title("Comparison of PGT and EM Derived FEE Angular Parameters")
    # Make a horizontal line for w pgt since it is constant
    w_fig = plt.figure()
    w_ax = w_fig.gca()
    assert len(params_pgt['w']) == 1
    w_ax.axhline(y=params_pgt['w'][0], color='g', linestyle='--', label='PGT w')
    w_ax.plot(step_em, params_em['w'], '-g', label='EM w', marker='o', markersize=5)
    w_ax.legend()
    w_ax.set_ylim(-.1, params_pgt['w'][0]*1.1)
    plt.title("Comparison of PGT and EM Derived FEE Width Parameter")
    # Change size of figure
    ang_fig.set_size_inches(8, 6)
    w_fig.set_size_inches(8, 6)

    # Create plot for FEE velocity
    vel_fig = plt.figure()
    vel_ax = vel_fig.gca()
    vel_ax.plot(step_pgt, params_em['vx'], '-r', label='Filtered vx', marker='o', markersize=5)
    vel_ax.plot(step_em, params_em['Fx_dir'], '-b', label='F_xdir', marker='o', markersize=5)
    vel_ax.legend()
    plt.title("Filtered Velocity")
    # Change size of figure
    vel_fig.set_size_inches(8, 6)
    


def plot_Forces_and_Depth(fpath, use_atan=False, remove_gravity=False, save_fig=False, fig_dir='C:/Users/RDCERWJW/Documents/REO/ISTVS2023Paper'):
    data = np.load(fpath, allow_pickle=True)
    metadata = data['metadata'][()]
    phi = metadata['soil_internal_friction_angle']
    delta = metadata['soil_tool_friction_angle']
    if use_atan: # This is to compensate for improper encoding of the friciton angles in the metadata
        phi = math.atan(phi)
        delta = math.atan(delta)
    c = metadata['soil_cohesion']
    gamma = metadata['soil_moist_unit_weight']
    c_a = metadata['soil_tool_adhesion']
    alpha = 0.0
    rho = (90-metadata['blade_angle_deg'])*math.pi/180
    w = metadata['tool_width']
    soil_surface_height = metadata['cut_depth_offset']

    N = data['position'].shape[0]
    T = np.array(range(N))/60.0
    # TODO: Revisit this for sloped surfaces. This is assuming the measured position is 
    cut_depths = -(data['position'][:,2] - soil_surface_height) * math.sin(rho)/math.sin(rho-alpha)
    F = data['cuttingForce']
    if remove_gravity:
        F[:,1] -= 400 * 9.81
    s = data['surchargeForce']
    f_fig = plt.figure(1)
    f_fig.clf()
    f_ax = f_fig.gca()
    d_ax = f_ax.twinx()
    fontsize = 14
    f_ax.plot(T, F[:,0]/1000,'-r', label='$F_x$')
    f_ax.plot(T, F[:,1]/1000,'-b', label='$F_z$') # Figure out where we want to account for gravity
    f_ax.plot(T, s[:,0]/1000,'-m', label='$Q$')
    f_ax.set_xlabel('Time (s)', fontsize=fontsize)
    f_ax.set_ylabel('Force (kN)', fontsize=fontsize)
    d_ax.plot(T, cut_depths,'-c', label='$d$')
    d_ax.set_ylabel('Cut Depth (m)', fontsize=fontsize)
    h1, l1 = f_ax.get_legend_handles_labels()
    h2, l2 = d_ax.get_legend_handles_labels()
    f_ax.legend(h1+h2, l1+l2, loc='lower right', fontsize=fontsize)
    f_ax.tick_params(axis='both', which='major', labelsize=fontsize-2)
    d_ax.tick_params(axis='both', which='major', labelsize=fontsize-2)
    # plt.title("Measured Forces and Cut Depth", fontsize=fontsize+4)
    # Change size of figure
    f_fig.set_size_inches(8, 6)
    f_fig.tight_layout()
    if save_fig:
        episode_file = os.path.basename(fpath)
        filepath = os.path.join(fig_dir, episode_file+"_forces_and_depth")
        f_fig.savefig(filepath+'.svg')
    # plt.show()

    # plt.plot(d, F, marker="o", markersize=10, markeredgecolor="red", markerfacecolor="red")
    # plt.plot(d, FEE, marker="o", markersize=10, markeredgecolor="blue", markerfacecolor="blue")

def plot_forces(data):
    f = data['cuttingForce']
    s = data['surchargeForce']
    simFEE = data['FEEForce']
    f_fig = plt.figure()
    f_ax = f_fig.gca()
    f_ax.plot(f[:,0],'-r', label='X Force')
    f_ax.plot(f[:,1],'-b', label='Z Force')
    f_ax.plot(simFEE[:,0],'.r', label='Vortex FEE X Force')
    f_ax.plot(simFEE[:,2],'.b', label='Vortex FEE Z Force')
    f_ax.plot(s[:,0],'-m', label='Surcharge Z Force')
    f_ax.legend()
    plt.title("Recorded Forces")
    f_fig.set_size_inches(8, 6)

def plot_positions(data, old_pos=False):
    # old_pos is a flag to use the old position data format:
    #     position: [blade x position, chassis z position, blade z position (bottom of blade)]
    # instead of the new format:
    #     position: [blade x position, blade z position (bottom of blade), chassis x position, chassis z position]
    if data['position'].shape[1] == 3 and not old_pos:
        warnings.warn("Old position data format detected but not specified. Set old_pos=True")
        old_pos = True
    if old_pos:
        p = data['position']
    else:
        swap_inds = [0,3,1]
        p = data['position'][:,swap_inds]
    
    a = data['action']
    p_fig = plt.figure()
    px_ax = p_fig.gca()
    pz_ax = px_ax.twinx()
    # position: blade x position, chassis z position, blade z position
    # action: [blade X velocity command, blade Z absolute position command, blade Z relative position command]
    px_ax.plot(p[:,0],'-r', label='Blade X Position')
    px_ax.set_ylabel('X Position (m)')
    pz_ax.plot(p[:,2],'-b', label='Blade Z Position')
    pz_ax.plot(a[:,1],'-.b', label='Blade Z Absolute Position Command')
    pz_ax.plot(a[:,2],':b', label='Blade Z Relative Position Command')
    pz_ax.plot(p[:,1],'--b', label='Chassis Z Position')
    pz_ax.set_ylabel('Z Position (m)')
    h1, l1 = px_ax.get_legend_handles_labels()
    h2, l2 = pz_ax.get_legend_handles_labels()
    px_ax.legend(h1+h2, l1+l2, loc=2)
    plt.title("Recorded Positions")
    p_fig.set_size_inches(8, 6)

def plot_velocities(data, old_pos=False):
    # old_pos is a flag to use the old position data format:
    #     position: [blade x position, chassis z position, blade z position (bottom of blade)]
    # instead of the new format:
    #     position: [blade x position, blade z position (bottom of blade), chassis x position, chassis z position]
    if data['position'].shape[1] == 3 and not old_pos:
        warnings.warn("Old position data format detected but not specified. Set old_pos=True")
        old_pos = True
    if old_pos:
        p = data['position']
    else:
        swap_inds = [0,3,1]
        p = data['position'][:,swap_inds]
    v = data['velocity']
    a = data['action']
    v_fig = plt.figure()
    vx_ax = v_fig.gca()
    pz_ax = vx_ax.twinx()
    # velocity: chassis x velocity, chassis z velocity, blade z velocity
    # action: [blade X velocity command, blade Z absolute position command, blade Z relative position command]
    vx_ax.plot(v[:,0],'-r', label='Chassis X Velocity')
    vx_ax.plot(a[:,0],'-.r', label='Chassis X Velocity Command')
    vx_ax.plot(v[:,2],'-b', label='Blade Z Velocity')
    vx_ax.set_ylabel('X Velocity (m/s)')

    pz_ax.plot(p[:,2],'-g', label='Blade Z Position')
    pz_ax.plot(a[:,1],'-.g', label='Blade Z Absolute Position Command')
    pz_ax.plot(a[:,2],':g', label='Blade Z Relative Position Command')
    pz_ax.set_ylabel('Z Posiiton (m)')
    h1, l1 = vx_ax.get_legend_handles_labels()
    h2, l2 = pz_ax.get_legend_handles_labels()
    vx_ax.legend(h1+h2, l1+l2, loc=2)
    plt.title("Controller Tuning Plot")
    v_fig.set_size_inches(8, 6)

def plot_controller(data):
    v = data['velocity']
    a = data['action']
    v_fig = plt.figure()
    vx_ax = v_fig.gca()
    vz_ax = vx_ax.twinx()
    # velocity: chassis x velocity, chassis z velocity, blade z velocity
    # action: [blade X velocity command, blade Z absolute position command, blade Z relative position command]
    vx_ax.plot(v[:,0],'-r', label='Chassis X Velocity')
    vx_ax.plot(a[:,0],'-.r', label='Chassis X Velocity Command')
    vx_ax.set_ylabel('X Velocity (m/s)')
    vz_ax.plot(v[:,2],'-b', label='Blade Z Velocity')
    vz_ax.plot(v[:,1],'--b', label='Chassis Z Velocity')
    vz_ax.set_ylabel('Z Velocity (m/s)')
    h1, l1 = vx_ax.get_legend_handles_labels()
    h2, l2 = vz_ax.get_legend_handles_labels()
    vx_ax.legend(h1+h2, l1+l2, loc=2)
    plt.title("Recorded Velocities")
    v_fig.set_size_inches(8, 6)

def plot_depth(data):
    d = data['depth']
    N = data['position'].shape[0]
    d_fig = plt.figure()
    d_ax = d_fig.gca()
    im = d_ax.imshow(d[N-1], cmap='inferno_r')
    plt.title("Final Depth Image")
    d_fig.colorbar(im, ax=d_ax)
    d_fig.set_size_inches(8, 6)


if __name__== "__main__":

    # ## Parameters
    # # Soil properties
    # phi = 30/180*math.pi    # soil internal friction angle
    # c = 52.5                # soil cohesion
    # gamma = 19.5            # specific weight of the soil

    # # Soil/Tool properties
    # delta = 17/180*math.pi  # tool/soil friction angle
    # c_a = c/2               # tool/soil adhesion

    # # Geometric parameters
    # d = 0.4                 # tool penetration depth
    # alpha = 0/180 * math.pi # soil slope inclination angle
    # rho = 10/180*math.pi    # tool/soil angle
    # w = 3.164               # tool width

    # # Outside Forces
    # Q = 10                   # surcharge force per tool width

    # F, beta = FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q)
    # print('Resulting Force per tool width F = ' + str(F))
    # print('Resulting Soil Failure Angle beta (deg) = ' + str(beta * 180 / math.pi))

    fpath1 = 'data/record0/test_record_no_particles-2023-03-24--0914.07_0.npz'
    data = np.load(fpath, allow_pickle=True)
    plot_forces(data)
    fpath2 = 'data/record0/test_record_no_particles-2023-03-24--0914.07_1.npz'
    fpath3 = 'data/record0/test_record_no_particles-2023-03-24--0914.07_2.npz'
    plot_FEE_vs_measured(fpath1)
    plot_FEE_vs_measured(fpath2)
    plot_FEE_vs_measured(fpath3)
    plt.show()
