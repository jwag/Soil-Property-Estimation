# Python Script to model the Fundamental Equation of Earthmoving
import math
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.optimize import basinhopping
import matplotlib.pyplot as plt

def cot(r_angle):
    return 1/math.tan(r_angle)



def FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, beta=None, min_force=True, minimizer='fast', print_ang_sum=True):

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

    # Model warning params
    warn_factor_rad = .1/180 * math.pi

    def N_gamma_fn(beta, print_ang_sum=False):

        # Model outputs
        # beta:                   soil failure angle
        # F:                      cutting force per tool width

        # Weight of soil wedge coeficient
        N_gamma = ( (cot(rho) + cot(beta)) * math.sin(alpha + phi + beta) ) / (2 *  math.sin(delta + rho + phi + beta) )

        ang_sum = delta + rho + phi + beta
        # if ( ang_sum >= math.pi - warn_factor_rad):
        #     print("WARNING: Approaching singular configuration of model with ang_sum = " + str(ang_sum*180/math.pi))

        if ( print_ang_sum):
            print("ang_sum = delta + rho + phi + beta = " + str(ang_sum*180/math.pi))

        return N_gamma

    def FEE_fn(beta, print_ang_sum=False):

        # Model outputs
        # beta:                   soil failure angle
        # F:                      cutting force per tool width

        # Weight of soil wedge coeficient
        N_gamma = N_gamma_fn(beta,print_ang_sum)
        # Surcharge force coeficient
        N_Q = ( math.sin(alpha + phi + beta)) / ( math.sin(delta + rho + phi + beta) )
        # Cohesive/Normal forces?
        N_c = ( math.cos(phi) ) / ( math.sin(beta) * math.sin(delta + rho + phi + beta) )
        # Adhesive force coeficient
        N_a = ( - math.cos(rho + phi + beta)) / ( math.sin(rho) * math.sin(delta + rho + phi + beta) )

        F = w * (gamma * pow(d,2) * N_gamma + c * d * N_c + Q * N_Q + c_a * d * N_a)

        return F

    class MyBounds(object):
        def __init__(self, xmax=60/180 * math.pi, xmin=5/180 * math.pi , fmin=0.0):
            self.xmax = np.array([xmax,xmax])
            self.xmin = np.array([xmin,xmin])
            self.fmin = fmin
        def __call__(self, **kwargs):
            x = kwargs["x_new"]
            f_new = kwargs["f_new"]
            tmax = bool(np.all(x <= self.xmax))
            tmin = bool(np.all(x >= self.xmin))
            fvalid = f_new > self.fmin
            return tmax and tmin and fvalid

    def debug(x, f, accepted):
        return
        print("f({})={}, \tIs accepted: {}".format(round(x[0]*180/math.pi,3),round(f, 3), int(accepted)))

    if min_force:
        if minimizer=='fast':
            res = minimize_scalar(N_gamma_fn, bounds=[5/180 * math.pi, 60/180 * math.pi ], method='bounded')
            beta = res.x
        elif minimizer=='accurate':
            minimizer_kwargs = {"method": "BFGS"}
            mybounds = MyBounds()
            res = basinhopping(N_gamma_fn, 0.35, minimizer_kwargs=minimizer_kwargs, niter=50, stepsize=0.4, accept_test=mybounds, callback=debug)
            beta = res.x[0]

        F = FEE_fn(beta, print_ang_sum=print_ang_sum)
    elif beta is not None:
        F = FEE_fn(beta)
    else:
        beta = np.arange(5/180 * math.pi, 60/180 * math.pi , 1/180 * math.pi)
        F = np.array([FEE_fn(b) for b in beta])

    return F, beta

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
    plt.plot(beta * 180 / math.pi, F)
    min_coords = [beta_min * 180 / math.pi, F_min]
    plt.plot(min_coords[0], min_coords[1], marker="o", markersize=20, markeredgecolor="red", markerfacecolor="red")
    plt.xlabel('beta (deg)')
    plt.ylabel('F')
    plt.title("Failure Force vs. Failure Angle")
    plt.text(min_coords[0], min_coords[1]+(max(F)-min(F))*0.1, "beta = {:.1f}".format(min_coords[0]) + ', F = {:.1f}'.format(min_coords[1]), fontsize=12 )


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
    plt.plot(d_range, F)
    plt.xlabel('d (m)')
    plt.ylabel('F')
    plt.title("Failure Force vs. Depth of Cut")
    ind = int(d_len/2)
    plt.plot(d_range[ind], F[ind], marker="o", markersize=20, markeredgecolor="red", markerfacecolor="red")
    plt.text(d_range[ind], F[ind]+(max(F)-min(F))*0.1, 'd = {:.1f}'.format(d_range[ind]) + ', F = {:.1f}'.format(F[ind]) + ', beta = {:.1f}'.format(beta[ind]*180/math.pi), fontsize=12 )

def plot_FEE_vs_measured(fpath, dphi=0.0, dc=0.0, dgamma=0.0, ddelta=0.0, dc_a=0.0, dd=0.0, dalpha=0.0, drho=0.0, dw=0.0, dQ=0.0):
    data = np.load(fpath, allow_pickle=True)
    metadata = data['metadata'][()]
    phi = metadata['soil_internal_friction_angle']
    c = metadata['soil_cohesion']
    gamma = metadata['soil_moist_unit_weight']
    delta = metadata['soil_tool_friction_angle'] # TODO: Fix typo in metadata
    c_a = metadata['soil_tool_adhesion']
    alpha = 0.0
    rho = (90-metadata['blade_angle_deg'])*math.pi/180
    w = metadata['tool_width']

    # print("Original Parameters:")
    # print("phi={}, c={}, gamma={}, delta={}, c_a={}, alpha={}, rho={}, w={}, Q={}".format(phi, c, gamma, delta, c_a, alpha, rho, w, Q))

    # Increment parameters using provided deltas
    phi += dphi
    c += dc
    gamma += dgamma
    delta += ddelta
    c_a += dc_a
    alpha += dalpha
    rho += drho
    w += dw

    soil_surface_height = metadata['cut_depth_offset']

    d_test = 0.1 # Not used in computing beta. TODO: Clean this up so we can just get beta from a funciton call
    Q_test = 0.0
    _, beta = FEE(phi, c, gamma, delta, c_a, d_test, alpha, rho, w, Q_test, min_force=True, minimizer='accurate')

    N = data['position'].shape[0]
    F_FEE = np.zeros((N,2))
    cut_depths = np.zeros((N))
    F_mag_FEE = np.zeros((N))
    for i in range(N):
        # TODO: Revisit this for sloped surfaces. This is assuming the measured position is 
        d = -(data['position'][i,2] - soil_surface_height) * math.sin(rho)/math.sin(rho-alpha)
        cut_depths[i] = d
        d += dd
        Q = data['surchargeForce'][i]
        Q += dQ
        if d > 0:
            F_mag_FEE[i], _ = FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, beta=beta, print_ang_sum=False)
            # print("Sum of angles = {}".format(180/math.pi *(alpha+beta[i]+delta+rho+phi)))
        else:
            F_mag_FEE[i] = 0
        F_FEE[i,0] = math.cos(math.pi/2-rho-delta+alpha)*F_mag_FEE[i]
        F_FEE[i,1] = math.sin(math.pi/2-rho-delta+alpha)*F_mag_FEE[i]

    F = data['cuttingForce']
    s = data['surchargeForce']
    f_fig = plt.figure(1)
    f_fig.clf()
    f_ax = f_fig.gca()
    d_ax = f_ax.twinx()
    f_ax.plot(F[:,0],'-r', label='X Force')
    f_ax.plot(F[:,1],'-b', label='Z Force')
    f_ax.plot(s[:,0],'-m', label='Surcharge Z Force')
    f_ax.plot(F_FEE[:,0],'--r', label='FEE X Force')
    f_ax.plot(F_FEE[:,1],'--b', label='FEE Z Force')
    f_ax.set_ylabel('Force (N)')
    d_ax.plot(cut_depths,'-g', label='Cut Depth')
    d_ax.set_ylabel('Cut Depth (m)')
    h1, l1 = f_ax.get_legend_handles_labels()
    h2, l2 = d_ax.get_legend_handles_labels()
    f_ax.legend(h1+h2, l1+l2, loc=2)
    plt.title("Recorded Forces vs. FEE Forces")
    # Change size of figure
    f_fig.set_size_inches(12, 8)
    # plt.show()

    # plt.plot(d, F, marker="o", markersize=10, markeredgecolor="red", markerfacecolor="red")
    # plt.plot(d, FEE, marker="o", markersize=10, markeredgecolor="blue", markerfacecolor="blue")

def plot_forces(data):
    f = data['cuttingForce']
    s = data['surchargeForce']
    f_fig = plt.figure()
    f_ax = f_fig.gca()
    f_ax.plot(f[:,0],'-r', label='X Force')
    f_ax.plot(f[:,1],'-b', label='Z Force')
    f_ax.plot(s[:,0],'-m', label='Surcharge Z Force')
    f_ax.legend()
    plt.title("Recorded Forces")

def plot_positions(data):
    p = data['position']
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

def plot_velocities(data):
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

def plot_depth(data):
    d = data['depth']
    N = data['position'].shape[0]
    d_fig = plt.figure()
    d_ax = d_fig.gca()
    im = d_ax.imshow(d[N-1], cmap='inferno_r')
    plt.title("Final Depth Image")
    d_fig.colorbar(im, ax=d_ax)
    plt.show()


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
