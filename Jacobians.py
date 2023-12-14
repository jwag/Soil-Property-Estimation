import torch


# This file was partially automatically generated using SymPy with the file: c:\Users\RDCERWJW\Documents\REO\code\soil-property-estimation
# on 2023-12-14 14:33:11
# at commit: 8465f63d44d13678465c042bb1f0eeee8cb31b1b


########################### Jacobians ###########################
def FEE_jacobian(phi, c, gamma, delta, c_a, d, alpha, rho, beta, w, Q, q, s_q, v_x, v_z, C1, N_gamma, N_c, N_Q, N_a, fxz_, delta_prime, c_a_prime, s, D, F):


########################### J_c ###########################
	dF_dc = N_c*d*w
	dF_vec_dc = dF_dc*fxz_


########################### J_phi ###########################
	dN_gamma_dphi = (1/2)*(1/torch.tan(beta) + 1/torch.tan(rho))*torch.sin(-alpha + delta_prime + rho)/D.pow(2)
	dN_c_dphi = -torch.cos(beta + delta_prime + rho)/(D.pow(2)*torch.sin(beta))
	dN_q_dphi = torch.sin(-alpha + delta_prime + rho)/D.pow(2)
	dN_a_dphi = torch.cos(delta_prime)/(D.pow(2)*torch.sin(rho))
	dF_dphi = Q*dN_q_dphi*s_q + c*d*dN_c_dphi*w + c_a_prime*d*dN_a_dphi*w + d.pow(2)*dN_gamma_dphi*gamma*w
	J_phi = dF_dphi*fxz_


########################### J_gamma ###########################
	dF_dgamma = N_gamma*d.pow(2)*w
	J_gamma = dF_dgamma*fxz_
	dA_ddelta = -s*torch.cos(beta + delta_prime + phi + rho)/D.pow(2)
	dN_gamma_ddelta = (1/2)*dA_ddelta*(1/torch.tan(beta) + 1/torch.tan(rho))*torch.sin(alpha + beta + phi)
	dN_c_ddelta = dA_ddelta*torch.cos(phi)/torch.sin(beta)
	dN_Q_ddelta = dA_ddelta*torch.sin(alpha + beta + phi)
	dN_a_ddelta = -dA_ddelta*torch.cos(beta + phi + rho)/torch.sin(rho)
	dF_ddelta = Q*dN_Q_ddelta*s_q + c*d*dN_c_ddelta*w + c_a_prime*d*dN_a_ddelta*w + d.pow(2)*dN_gamma_ddelta*gamma*w
	df_xz_ddelta = torch.vstack(s*torch.cos(-alpha + delta_prime + rho), -s*torch.sin(-alpha + delta_prime + rho))
	J_delta = F*df_xz_ddelta + dF_ddelta*fxz_
