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

def plot_FEE_vs_measured(fpath):
    data = np.load(fpath, allow_pickle=True)
    metadata = data['metadata'][()]
    phi = metadata['soil_internal_friction_angle']
    c = metadata['soil_cohesion']
    c = 10000 # Override
    gamma = metadata['soil_moist_unit_weight']
    delta = metadata['soil_tool_friction_angle'] # TODO: Fix typo in metadata
    c_a = metadata['soil_tool_adhesion']
    c_a = 5000 # Override
    alpha = 0.0
    rho = (90-metadata['blade_angle_deg'])*math.pi/180
    w = metadata['tool_width']
    Q = 0.0

    print("phi={}".format(phi))
    print("c={}".format(c))
    print("gamma={}".format(gamma))
    print("delta={}".format(delta))
    print("c_a={}".format(c_a))
    print("alpha={}".format(alpha))
    print("rho={}".format(rho))
    print("w={}".format(w))
    print("Q={}".format(Q))

    soil_surface_height = metadata['cut_depth_offset']

    d_test = 0.1
    _, beta = FEE(phi, c, gamma, delta, c_a, d_test, alpha, rho, w, Q, min_force=True, minimizer='accurate')

    N = data['position'].shape[0]
    F_FEE = np.zeros((N,2))
    F_mag_FEE = np.zeros((N))
    for i in range(N):
        # TODO: Revisit this for sloped surfaces. This is assuming the measured position is 
        d = -(data['position'][i,2] - soil_surface_height) * math.sin(rho)/math.sin(rho-alpha)
        if d > 0:
            F_mag_FEE[i], _ = FEE(phi, c, gamma, delta, c_a, d, alpha, rho, w, Q, beta=beta)
            # print("Sum of angles = {}".format(180/math.pi *(alpha+beta[i]+delta+rho+phi)))
        else:
            F_mag_FEE[i] = 0
        F_FEE[i,0] = math.cos(math.pi/2-rho-delta+alpha)*F_mag_FEE[i]
        F_FEE[i,1] = math.sin(math.pi/2-rho-delta+alpha)*F_mag_FEE[i]
        if F_FEE[i,1] > 10:
            print(F_FEE[i])

    F = data['cuttingForce']
    f_fig = plt.figure()
    f_ax = f_fig.gca()
    f_ax.plot(F[:,0],'-r', label='X Force')
    f_ax.plot(F[:,1],'-b', label='Z Force')
    f_ax.plot(F_FEE[:,0],'--r', label='FEE X Force')
    f_ax.plot(F_FEE[:,1],'--b', label='FEE Z Force')
    f_ax.legend()
    plt.title("Recorded Forces")
    # plt.show()

    # plt.plot(d, F, marker="o", markersize=10, markeredgecolor="red", markerfacecolor="red")
    # plt.plot(d, FEE, marker="o", markersize=10, markeredgecolor="blue", markerfacecolor="blue")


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
    fpath2 = 'data/record0/test_record_no_particles-2023-03-24--0914.07_1.npz'
    fpath3 = 'data/record0/test_record_no_particles-2023-03-24--0914.07_2.npz'
    plot_FEE_vs_measured(fpath1)
    plot_FEE_vs_measured(fpath2)
    plot_FEE_vs_measured(fpath3)
    plt.show()
