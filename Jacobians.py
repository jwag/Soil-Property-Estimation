import torch


# This file was partially automatically generated using SymPy with the file: c:\Users\RDCERWJW\Documents\REO\code\soil-property-estimation
# on 2023-12-16 16:58:11
# at commit: 5901adbbfd9a233a49203ede11ad8651de7996e5


########################### Jacobians ###########################
def FEE_jacobian(phi, c, gamma, delta, c_a, d, alpha, rho, beta, w, Q, q, s_q, v_x, v_z, C1, N_gamma, N_c, N_Q, N_a, fxz_, delta_prime, c_a_prime, s, D, A, F):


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


	########################### J_a ###########################
	dF_dc_a = N_a*d*s*w
	J_a = dF_dc_a*fxz_


	########################### J_Q ###########################
	dF_dQ = N_Q*s_q
	J_Q = dF_dQ*fxz_


	########################### J_d ###########################
	dF_d_d = N_a*c_a_prime*w + N_c*c*w + 2*N_gamma*d*gamma*w
	J_d = dF_d_d*fxz_


	########################### J_rho ###########################
	ds_d_rho = -C1*(1 - s.pow(2))*(-v_x*torch.sin(alpha - rho) + v_z*torch.cos(alpha - rho))
	dN_gamma_d_rho = (1/2)*(-(delta*ds_d_rho + 1)*(1/torch.tan(beta) + 1/torch.tan(rho))*torch.cos(beta + delta_prime + phi + rho) - torch.sin(beta + delta_prime + phi + rho)*1/torch.sin(rho).pow(2))*torch.sin(alpha + beta + phi)/torch.sin(beta + delta_prime + phi + rho).pow(2)
	dN_c_d_rho = -(delta*ds_d_rho + 1)*torch.cos(phi)*torch.cos(beta + delta_prime + phi + rho)/(torch.sin(beta)*torch.sin(beta + delta_prime + phi + rho).pow(2))
	dN_Q_d_rho = -(delta*ds_d_rho + 1)*torch.sin(alpha + beta + phi)*torch.cos(beta + delta_prime + phi + rho)/torch.sin(beta + delta_prime + phi + rho).pow(2)
	dN_a_den_d_rho = (delta*ds_d_rho + 1)*torch.sin(rho)*torch.cos(beta + delta_prime + phi + rho) + torch.sin(beta + delta_prime + phi + rho)*torch.cos(rho)
	dN_a_d_rho = (dN_a_den_d_rho*torch.cos(beta + phi + rho) + torch.sin(rho)*torch.sin(beta + phi + rho)*torch.sin(beta + delta_prime + phi + rho))/(torch.sin(rho).pow(2)*torch.sin(beta + delta_prime + phi + rho).pow(2))
	dF_d_rho = N_a*c_a*d*ds_d_rho*w + Q*dN_Q_d_rho*s_q + c*d*dN_c_d_rho*w + c_a*d*dN_a_d_rho*s*w + d.pow(2)*dN_gamma_d_rho*gamma*w
	d_fxz_d_rho = torch.vstack((delta*ds_d_rho + 1)*torch.cos(-alpha + delta_prime + rho), (-delta*ds_d_rho - 1)*torch.sin(-alpha + delta_prime + rho))
	J_rho = F*d_fxz_d_rho + dF_d_rho*fxz_


	########################### J_alpha ###########################
	ds_d_alpha = -C1*(1 - s.pow(2))*(v_x*torch.sin(alpha - rho) - v_z*torch.cos(alpha - rho))
	dN_gamma_d_alpha = (1/2)*(-delta*ds_d_alpha*torch.sin(alpha + beta + phi)*torch.cos(beta + delta_prime + phi + rho) + torch.sin(beta + delta_prime + phi + rho)*torch.cos(alpha + beta + phi))*(1/torch.tan(beta) + 1/torch.tan(rho))/torch.sin(beta + delta_prime + phi + rho).pow(2)
	dN_c_d_alpha = -delta*ds_d_alpha*torch.cos(phi)*torch.cos(beta + delta_prime + phi + rho)/(torch.sin(beta)*torch.sin(beta + delta_prime + phi + rho).pow(2))
	dN_Q_d_alpha = (-delta*ds_d_alpha*torch.sin(alpha + beta + phi)*torch.cos(beta + delta_prime + phi + rho) + torch.sin(beta + delta_prime + phi + rho)*torch.cos(alpha + beta + phi))/torch.sin(beta + delta_prime + phi + rho).pow(2)
	dN_a_d_alpha = delta*ds_d_alpha*torch.cos(beta + phi + rho)*torch.cos(beta + delta_prime + phi + rho)/(torch.sin(rho)*torch.sin(beta + delta_prime + phi + rho).pow(2))
	dF_d_alpha = N_a*c_a*d*ds_d_alpha*w + Q*dN_Q_d_alpha*s_q + c*d*dN_c_d_alpha*w + c_a_prime*d*dN_a_d_alpha*w + d.pow(2)*dN_gamma_d_alpha*gamma*w
	d_fxz_d_alpha = torch.vstack((delta*ds_d_alpha - 1)*torch.cos(-alpha + delta_prime + rho), (-delta*ds_d_alpha + 1)*torch.sin(-alpha + delta_prime + rho))
	J_alpha = F*d_fxz_d_alpha + dF_d_alpha*fxz_


	########################### J_beta ###########################
	dN_gamma_num_d_beta = (1/torch.tan(beta) + 1/torch.tan(rho))*torch.cos(alpha + beta + phi) - torch.sin(alpha + beta + phi)*1/torch.sin(beta).pow(2)
	dN_gamma_d_beta = (1/2)*(dN_gamma_num_d_beta*torch.sin(beta + delta_prime + phi + rho) - (1/torch.tan(beta) + 1/torch.tan(rho))*torch.sin(alpha + beta + phi)*torch.cos(beta + delta_prime + phi + rho))/torch.sin(beta + delta_prime + phi + rho).pow(2)
	dN_c_d_beta = -torch.sin(2*beta + delta_prime + phi + rho)*torch.cos(phi)/(torch.sin(beta).pow(2)*torch.sin(beta + delta_prime + phi + rho).pow(2))
	dN_Q_d_beta = torch.sin(-alpha + delta_prime + rho)/torch.sin(beta + delta_prime + phi + rho).pow(2)
	dN_a_d_beta = torch.cos(delta_prime)/(torch.sin(rho)*torch.sin(beta + delta_prime + phi + rho).pow(2))
	dF_d_beta = Q*dN_Q_d_beta*s_q + c*d*dN_c_d_beta*w + c_a_prime*d*dN_a_d_beta*w + d.pow(2)*dN_gamma_d_beta*gamma*w
	J_beta = dF_d_beta*fxz_


	########################### J_v_x ###########################
	ds_d_v_x = C1*(1 - s.pow(2))*torch.cos(alpha - rho)
	dA_d_v_x = -delta*ds_d_v_x*1/torch.tan(beta + delta_prime + phi + rho)*1/torch.sin(beta + delta_prime + phi + rho)
	dN_gamma_d_v_x = N_gamma*dA_d_v_x/A
	dN_Q_d_v_x = N_Q*dA_d_v_x/A
	dN_c_d_v_x = N_c*dA_d_v_x/A
	dN_a_d_v_x = N_a*dA_d_v_x/A
	dF_d_v_x = N_a*c_a*d*ds_d_v_x*w + Q*dN_Q_d_v_x*s_q + c*d*dN_c_d_v_x*w + c_a_prime*d*dN_a_d_v_x*w + d.pow(2)*dN_gamma_d_v_x*gamma*w
	d_fxz_d_v_x = torch.vstack(delta*ds_d_v_x*torch.cos(-alpha + delta_prime + rho), -delta*ds_d_v_x*torch.sin(-alpha + delta_prime + rho))
	J_v_x = F*d_fxz_d_v_x + dF_d_v_x*fxz_


	########################### J_v_z ###########################
	ds_d_v_z = C1*(1 - s.pow(2))*torch.sin(alpha - rho)
	dA_d_v_z = -delta*ds_d_v_z*1/torch.tan(beta + delta_prime + phi + rho)*1/torch.sin(beta + delta_prime + phi + rho)
	dN_gamma_d_v_z = N_gamma*dA_d_v_z/A
	dN_Q_d_v_z = N_Q*dA_d_v_z/A
	dN_c_d_v_z = N_c*dA_d_v_z/A
	dN_a_d_v_z = N_a*dA_d_v_z/A
	dF_d_v_z = N_a*c_a*d*ds_d_v_z*w + Q*dN_Q_d_v_z*s_q + c*d*dN_c_d_v_z*w + c_a_prime*d*dN_a_d_v_z*w + d.pow(2)*dN_gamma_d_v_z*gamma*w
	d_fxz_d_v_z = torch.vstack(delta*ds_d_v_z*torch.cos(-alpha + delta_prime + rho), -delta*ds_d_v_z*torch.sin(-alpha + delta_prime + rho))
	J_v_z = F*d_fxz_d_v_z + dF_d_v_z*fxz_


	########################### J_w ###########################
	dF_dw = N_a*c_a_prime*d + N_c*c*d + N_gamma*d.pow(2)*gamma
	J_w = dF_dw*fxz_
	return dF_vec_dc, J_phi, J_gamma, J_delta, J_a, J_Q, J_d, J_rho, J_alpha, J_beta, J_v_x, J_v_z, J_w
