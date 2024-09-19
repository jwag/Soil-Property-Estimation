import cupy as cp
xp = cp


# This file was partially automatically generated using SymPy with the file: c:\Users\RDCERWJW\Documents\REO\code\soil-property-estimation
# on 2024-09-19 17:01:52
# at commit: a7431cff248ffafa90e9283a4c1066bb5609dd61


########################### Jacobians ###########################
def FEE_jacobian(phi, c, gamma, delta, c_a, d, alpha, rho, beta, w, Q, s_q, vx, vz, C1, N_gamma, N_c, N_Q, N_a, fxz_, delta_prime, c_a_prime, s, angsum, D, A, F):
	# Jacobian of the FEE as a dictionary J[FEE Param Name] = J_param
	J = {}


	########################### J_c ###########################
	dF_dc = (N_c*d.T).T*w
	J['c'] = dF_dc


	########################### J_phi ###########################
	dN_gamma_dphi = (1/2)*(1/xp.tan(beta) + 1/xp.tan(rho))*xp.sin(-alpha + delta_prime + rho)/D**2
	J['phi'] = dN_gamma_dphi
	dN_c_dphi = -xp.cos(beta + delta_prime + rho)/(D**2*xp.sin(beta))
	dN_q_dphi = xp.sin(-alpha + delta_prime + rho)/D**2
	dN_a_dphi = xp.cos(delta_prime)/(D**2*xp.sin(rho))
	dF_dphi = (Q*dN_q_dphi.T).T*s_q + (c*d.T).T*(dN_c_dphi*w.T).T + (c_a_prime*d.T).T*(dN_a_dphi*w.T).T + d**(2*dN_gamma_dphi.T).T*(gamma*w.T).T
	J['phi'] = dF_dphi


	########################### J_gamma ###########################
	dF_dgamma = (N_gamma*d.T).T**(2*w.T).T
	J['gamma'] = dF_dgamma


	########################### J_delta ###########################
	dA_ddelta = -s*xp.cos(angsum)/D**2
	dN_gamma_ddelta = (1/2)*dA_ddelta*(1/xp.tan(beta) + 1/xp.tan(rho))*xp.sin(alpha + beta + phi)
	dN_c_ddelta = dA_ddelta*xp.cos(phi)/xp.sin(beta)
	dN_Q_ddelta = dA_ddelta*xp.sin(alpha + beta + phi)
	dN_a_ddelta = -dA_ddelta*xp.cos(beta + phi + rho)/xp.sin(rho)
	dF_ddelta = (Q*dN_Q_ddelta.T).T*s_q + (c*d.T).T*(dN_c_ddelta*w.T).T + (c_a_prime*d.T).T*(dN_a_ddelta*w.T).T + d**(2*dN_gamma_ddelta.T).T*(gamma*w.T).T
	J['delta'] = dF_ddelta


	########################### J_a ###########################
	dF_dc_a = (N_a*d.T).T*(s*w.T).T
	J['c_a'] = dF_dc_a


	########################### J_Q ###########################
	dF_dQ = (N_Q*s_q.T).T
	J['Q'] = dF_dQ


	########################### J_d ###########################
	dF_d_d = (N_a*c_a_prime.T).T*w + (N_c*c.T).T*w + (2*N_gamma.T).T*(d*gamma.T).T*w
	J['d'] = dF_d_d


	########################### J_rho ###########################
	ds_d_rho = -C1*(1 - s**2)*(-vx*xp.sin(alpha - rho) + vz*xp.cos(alpha - rho))
	dN_gamma_d_rho = (1/2)*(-D*1/xp.sin(rho)**2 - (delta*ds_d_rho + 1)*(1/xp.tan(beta) + 1/xp.tan(rho))*xp.cos(angsum))*xp.sin(alpha + beta + phi)/D**2
	dN_c_d_rho = -(delta*ds_d_rho + 1)*xp.cos(phi)*xp.cos(angsum)/(D**2*xp.sin(beta))
	dN_Q_d_rho = -(delta*ds_d_rho + 1)*xp.sin(alpha + beta + phi)*xp.cos(angsum)/D**2
	dN_a_den_d_rho = D*xp.cos(rho) + (delta*ds_d_rho + 1)*xp.sin(rho)*xp.cos(angsum)
	dN_a_d_rho = (D*xp.sin(rho)*xp.sin(beta + phi + rho) + dN_a_den_d_rho*xp.cos(beta + phi + rho))/(D**2*xp.sin(rho)**2)
	dF_d_rho = (N_a*c_a.T).T*(d*ds_d_rho.T).T*w + (Q*dN_Q_d_rho.T).T*s_q + (c*d.T).T*(dN_c_d_rho*w.T).T + (c_a_prime*d.T).T*(dN_a_d_rho*w.T).T + d**(2*dN_gamma_d_rho.T).T*(gamma*w.T).T
	J['rho'] = dF_d_rho


	########################### J_alpha ###########################
	ds_d_alpha = -C1*(1 - s**2)*(vx*xp.sin(alpha - rho) - vz*xp.cos(alpha - rho))
	dN_gamma_d_alpha = (1/2)*(D*xp.cos(alpha + beta + phi) - delta*ds_d_alpha*xp.sin(alpha + beta + phi)*xp.cos(angsum))*(1/xp.tan(beta) + 1/xp.tan(rho))/D**2
	dN_c_d_alpha = -delta*ds_d_alpha*xp.cos(phi)*xp.cos(angsum)/(D**2*xp.sin(beta))
	dN_Q_d_alpha = (D*xp.cos(alpha + beta + phi) - delta*ds_d_alpha*xp.sin(alpha + beta + phi)*xp.cos(angsum))/D**2
	dN_a_d_alpha = delta*ds_d_alpha*xp.cos(beta + phi + rho)*xp.cos(angsum)/(D**2*xp.sin(rho))
	dF_d_alpha = (N_a*c_a.T).T*(d*ds_d_alpha.T).T*w + (Q*dN_Q_d_alpha.T).T*s_q + (c*d.T).T*(dN_c_d_alpha*w.T).T + (c_a_prime*d.T).T*(dN_a_d_alpha*w.T).T + d**(2*dN_gamma_d_alpha.T).T*(gamma*w.T).T
	J['alpha'] = dF_d_alpha


	########################### J_beta ###########################
	dN_gamma_num_d_beta = (1/xp.tan(beta) + 1/xp.tan(rho))*xp.cos(alpha + beta + phi) - xp.sin(alpha + beta + phi)*1/xp.sin(beta)**2
	dN_gamma_d_beta = (1/2)*(D*dN_gamma_num_d_beta - (1/xp.tan(beta) + 1/xp.tan(rho))*xp.sin(alpha + beta + phi)*xp.cos(angsum))/D**2
	dN_c_d_beta = -xp.sin(2*beta + delta_prime + phi + rho)*xp.cos(phi)/(D**2*xp.sin(beta)**2)
	dN_Q_d_beta = xp.sin(-alpha + delta_prime + rho)/D**2
	dN_a_d_beta = xp.cos(delta_prime)/(D**2*xp.sin(rho))
	dF_d_beta = (Q*dN_Q_d_beta.T).T*s_q + (c*d.T).T*(dN_c_d_beta*w.T).T + (c_a_prime*d.T).T*(dN_a_d_beta*w.T).T + d**(2*dN_gamma_d_beta.T).T*(gamma*w.T).T
	J['beta'] = dF_d_beta


	########################### J_v_x ###########################
	ds_d_v_x = C1*(1 - s**2)*xp.cos(alpha - rho)
	dA_d_v_x = -delta*ds_d_v_x*1/xp.tan(angsum)*1/D
	dN_gamma_d_v_x = N_gamma*dA_d_v_x/A
	dN_Q_d_v_x = N_Q*dA_d_v_x/A
	dN_c_d_v_x = N_c*dA_d_v_x/A
	dN_a_d_v_x = N_a*dA_d_v_x/A
	dF_d_v_x = (N_a*c_a.T).T*(d*ds_d_v_x.T).T*w + (Q*dN_Q_d_v_x.T).T*s_q + (c*d.T).T*(dN_c_d_v_x*w.T).T + (c_a_prime*d.T).T*(dN_a_d_v_x*w.T).T + d**(2*dN_gamma_d_v_x.T).T*(gamma*w.T).T
	J['vx'] = dF_d_v_x


	########################### J_v_z ###########################
	ds_d_v_z = C1*(1 - s**2)*xp.sin(alpha - rho)
	dA_d_v_z = -delta*ds_d_v_z*1/xp.tan(angsum)*1/D
	dN_gamma_d_v_z = N_gamma*dA_d_v_z/A
	dN_Q_d_v_z = N_Q*dA_d_v_z/A
	dN_c_d_v_z = N_c*dA_d_v_z/A
	dN_a_d_v_z = N_a*dA_d_v_z/A
	dF_d_v_z = (N_a*c_a.T).T*(d*ds_d_v_z.T).T*w + (Q*dN_Q_d_v_z.T).T*s_q + (c*d.T).T*(dN_c_d_v_z*w.T).T + (c_a_prime*d.T).T*(dN_a_d_v_z*w.T).T + d**(2*dN_gamma_d_v_z.T).T*(gamma*w.T).T
	J['vz'] = dF_d_v_z


	########################### J_w ###########################
	dF_dw = (N_a*c_a_prime.T).T*d + (N_c*c.T).T*d + (N_gamma*d.T).T**(2*gamma.T).T
	J['w'] = dF_dw


	return J


########################### Jacobian Keys ###########################
# List of keys for the Jacobian dictionary
# J_keys = ['Q', 'alpha', 'beta', 'c', 'c_a', 'd', 'delta', 'gamma', 'phi', 'phi', 'rho', 'vx', 'vz', 'w']
