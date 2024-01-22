import os
import random
from torch import optim, nn, Tensor, torch
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor, transforms
import lightning.pytorch as pl
from lightning.pytorch import loggers as pl_loggers
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
import numpy as np
from import_dataset import create_splits, unchunk_data, extract_FEE_vs_rd, logvar_to_std,  batch_std_mean, build_FEELimits, \
                                        build_FEE_Metadata_std, build_end2end_norms, build_force_covar_ranges, build_same_norm_keys_dict, \
                                        get_metadata_FEE_param_names, \
                                        DozerSoilDataset, \
                                        NormalizeDozerSoil, InverseNormalize,\
                                        MakePositionRelative, MakePositionAbsolute, \
                                        TransformMetadata, TransformMetadataWithVariances, CorrectDataset
from DozerSoilPropEstNet import DozerSoilPropEstNet, CuttingForceLoss, extract_FEE_params
import warnings
from FEE import FEE
import math

# Configure matplotlib to use latex
# plt.rcParams.update({
#     "text.usetex": True,
#     "font.family": "Helvetica"
# })

f_x_max = 30000.0
f_z_max = 20000.0
f_mag_max = math.sqrt(f_x_max**2+f_z_max**2)
latex_FEE_params = {"phi": '$\phi$', "gamma": '$\gamma$', "delta": '$\delta$', "beta": '$\\beta$', "rho": '$\rho$', "alpha": '$\alpha$', "w": '$w$', "diff_d": "$\Delta d$", "d": '$d$', "c": '$c$', "c_a": '$c_a$', "Q": '$Q$', "vx": '$v_x$', "vz": '$v_z$', 'end2endx': '$F_{x}^r$', 'end2endz': '$F_{z}^r$'}
# Function x**(1/2)
def sqrt_forward(x):
    return x**(1/2)

def sqrt_inverse(x):
    return x**2


def plot_prediction(input, output, seq):
    use_full_covar = True
    plot_fee = False
    use_fee_covar = False
    use_end2end_covar = True
    f = input['cuttingForce'].detach().cpu()
    f_pred = output['cuttingForce'].detach().cpu()
    if 'cuttingForce_covar' in output.keys():
        f_pred_covar = output['cuttingForce_covar'].detach().cpu()
    if 'end2end' in output.keys():
        f_end2end_pred = output['end2end'].detach().cpu()
        if 'end2end_covar' in output.keys():
            f_end2end_pred_covar = output['end2end_covar'].detach().cpu()
    f_pred_fee = output['cuttingForce_FEE'].detach().cpu()
    if 'cuttingForce_FEE_covar' in output.keys():
        f_pred_fee_covar = output['cuttingForce_FEE_covar'].detach().cpu()
    f_pred_step = output['step'].detach().cpu()
    # s = input['surchargeForce']
    # simFEE = input['FEEForce']
    f_fig = plt.figure()
    f_ax = f_fig.gca()
    ## Actual Force
    f_ax.plot(f[:,0]/f_x_max*100,'-r', label='$F_x$')
    f_ax.plot(f[:,1]/f_z_max*100,'-b', label='$F_z$')
    ## Predicted Force
    # Full Force
    f_ax.plot(f_pred_step, f_pred[:,0]/f_x_max*100, '.-r', label='$\hat{F}_x$')
    f_ax.plot(f_pred_step, f_pred[:,1]/f_z_max*100, '.-b', label='$\hat{F}_z$')
    if 'cuttingForce_covar' in output.keys() and use_full_covar:
        # 1 sigma confidence interval
        # Note only plotting the x and z components of the covariance matrix
        x_std = torch.sqrt(f_pred_covar[:,0,0])
        z_std = torch.sqrt(f_pred_covar[:,1,1])
        f_ax.fill_between(f_pred_step, (f_pred[:,0]-x_std)/f_x_max*100, (f_pred[:,0]+x_std)/f_x_max*100, alpha=0.5, color='r')
        f_ax.fill_between(f_pred_step, (f_pred[:,1]-z_std)/f_z_max*100, (f_pred[:,1]+z_std)/f_z_max*100, alpha=0.5, color='b')

    if plot_fee:
        # FEE Force
        # loosely_dashdotdotted
        # linestyle = (0, (3, 10, 1, 10, 1, 10))
        linestyle = '--'
        f_ax.plot(f_pred_step, f_pred_fee[:,0]/f_x_max*100, linestyle=linestyle, color='r', label='$\hat{F}_x^\mathrm{FEE}$')
        f_ax.plot(f_pred_step, f_pred_fee[:,1]/f_z_max*100, linestyle=linestyle, color='b', label='$\hat{F}_z^\mathrm{FEE}$')

        if 'cuttingForce_FEE_covar' in output.keys() and use_fee_covar:
            # 1 sigma confidence interval
            # Note only plotting the x and z components of the covariance matrix
            x_std = torch.sqrt(f_pred_fee_covar[:,0,0])
            z_std = torch.sqrt(f_pred_fee_covar[:,1,1])
            f_ax.fill_between(f_pred_step, (f_pred_fee[:,0]-x_std)/f_x_max*100, (f_pred_fee[:,0]+x_std)/f_x_max*100, alpha=0.5, color='r')
            f_ax.fill_between(f_pred_step, (f_pred_fee[:,1]-z_std)/f_z_max*100, (f_pred_fee[:,1]+z_std)/f_z_max*100, alpha=0.5, color='b')

    # Residual Force
    if 'end2end' in output.keys():
        f_ax.plot(f_pred_step, f_end2end_pred[:,0]/f_x_max*100, ':r', label='$F_x^r$')
        f_ax.plot(f_pred_step, f_end2end_pred[:,1]/f_z_max*100, ':b', label='$F_z^r$')
        if 'end2end_covar' in output.keys() and use_end2end_covar:
            # 1 sigma confidence interval
            # Note only plotting the x and z components of the covariance matrix
            x_std = torch.sqrt(f_end2end_pred_covar[:,0,0])
            z_std = torch.sqrt(f_end2end_pred_covar[:,1,1])
            f_ax.fill_between(f_pred_step, (f_end2end_pred[:,0]-x_std)/f_x_max*100, (f_end2end_pred[:,0]+x_std)/f_x_max*100, alpha=0.5, color='r')
            f_ax.fill_between(f_pred_step, (f_end2end_pred[:,1]-z_std)/f_z_max*100, (f_end2end_pred[:,1]+z_std)/f_z_max*100, alpha=0.5, color='b')
    # f_ax.plot(simFEE[:,2],'.b', label='Vortex FEE Z Force')
    # f_ax.plot(s[:,0],'-m', label='Surcharge Z Force')
    f_ax.legend()
    f_ax.set_ylabel('Estimated Forces (% of $F_{max}$)')
    plt.suptitle("Actual vs Predicted Forces - Sequence: {}, Soil: {}, $I_d$={:0.2f}".format(seq, input['metadata']['soil_type'], input['metadata']['relative_density']))
    f_fig.set_size_inches(8, 6)
    return f_fig

def plot_FEE_params(input, output, seq, metadata_FEE_param_names, unknown_FEE_params, add_uncertainty=False):
    # params = input['metadata']['FEE_params'].detach().cpu() # Already renormalized
    # est_params = output['metadata']['FEE_params'].detach().cpu()
    params, params_unc = extract_FEE_params(input['metadata'], metadata_FEE_param_names)
    est_params, est_params_unc = extract_FEE_params(output['metadata'], metadata_FEE_param_names)
    pred_step = output['step'].detach().cpu()

    # Create figure with subplot for each parameter
    fig, axs = plt.subplots(len(unknown_FEE_params), 1, sharex=True)
    fig.suptitle('$\hat{\Theta}_u$'+':  Sequence: {}, Soil: {}, $I_d$={:0.2f}'.format(seq, input['metadata']['soil_type'], input['metadata']['relative_density']))
    for i, param_name in enumerate(est_params.keys()):
        if param_name != 'beta': # We don't have an actual ground truth beta
            if param_name == 'diff_d':
                param = params['d']
            else:
                param = params[param_name]
            param = param.detach().cpu()
            axs[i].plot(pred_step, param, label='Psuedo-Truth', color='g')
        if param_name == 'diff_d':
            est_val = est_params[param_name] + params['d']
            ylabel = 'd'
        else:
            est_val = est_params[param_name]
            ylabel = param_name
        est_val = est_val.detach().cpu()
        axs[i].plot(pred_step, est_val, label='Estimated', color='b')
        if add_uncertainty:
            # Let d_logvar be used for variance if diff_d uncertainty isn't being estimated
            if param_name == 'diff_d' and not('diff_d_logvar' in est_params_unc.keys()):
                unc_param_name = 'd_logvar'
            else:
                unc_param_name = param_name+'_logvar'
            if unc_param_name in est_params_unc.keys():
                val_std = logvar_to_std(est_params_unc[unc_param_name])
                color = 'b' # use same color if we are estimating uncertainty
            else:
                val_std = logvar_to_std(params_unc[unc_param_name])
                # use purple if we are not estimating uncertainty
                color = 'tab:purple'
            val_std = val_std.detach().cpu()
            # 1 sigma confidence interval
            axs[i].fill_between(pred_step, est_val-val_std, est_val+val_std, alpha=0.5, color=color)

        axs[i].set_ylabel(latex_FEE_params[ylabel])
        axs[-1].set_xlabel('Step')
    fig.set_size_inches(8, 6)
    return fig


def compute_FEE_param_stats(FEE_params_dict, soil_key, param_name):
    # est_vals = torch.tensor([])
    param_stats = {}
    rd_stats = torch.tensor([])
    if param_name not in FEE_params_dict[soil_key].keys():
        warnings.warn("Parameter {} not found in FEE_params_dict[{}]".format(param_name, soil_key))
        return param_stats, rd_stats
    for rd in FEE_params_dict[soil_key]['relative_density']:
        rd_key = 'relative_density_{:0.2f}'.format(rd.item())
        param_vals = FEE_params_dict[soil_key][param_name][rd_key]
        rd_stats = torch.cat((rd_stats, rd.unsqueeze(0)), dim=0)
        rd = rd.repeat(param_vals.shape[0])
        est_vals_std, est_vals_mean = torch.std_mean(param_vals)
        est_vals_std = est_vals_std.unsqueeze(0)
        est_vals_mean = est_vals_mean.unsqueeze(0)
        if 'mean' not in param_stats:
            param_stats['mean'] = est_vals_mean
            param_stats['std'] = est_vals_std
        else:
            param_stats['mean'] = torch.cat((param_stats['mean'], est_vals_mean), dim=0)
            param_stats['std'] = torch.cat((param_stats['std'], est_vals_std), dim=0)
        # est_vals = torch.cat((est_vals, est_val), dim=0)
    
    return param_stats, rd_stats


def plot_FEE_param_preds(est_FEE_params_dict, vx_FEE_params_dict):
    # Make some plot showing the each of the FEE Params vs the relative density
    figs = {}
    for soil_key in est_FEE_params_dict.keys():
        param_names = list(est_FEE_params_dict[soil_key].keys())
        del param_names[param_names.index('relative_density')]
        fig, axs = plt.subplots(len(param_names), 1)
        for i, param_name in enumerate(param_names):
            est_vals_stats, rd_stats = compute_FEE_param_stats(est_FEE_params_dict, soil_key, param_name)

            ylabel = latex_FEE_params[param_name]
            if param_name == 'end2endx':
                est_vals_stats['mean'] = est_vals_stats['mean']/ f_x_max * 100
                est_vals_stats['std'] = est_vals_stats['std']/ f_x_max * 100
                ylabel += ' (%)'
            elif param_name == 'end2endz':
                est_vals_stats['mean'] = est_vals_stats['mean']/ f_z_max * 100
                est_vals_stats['std'] = est_vals_stats['std']/ f_z_max * 100
                ylabel += ' (%)'
            else:
                vx_vals_stats, _ = compute_FEE_param_stats(vx_FEE_params_dict, soil_key, param_name)
            # est_pl = axs[i].scatter(rds, est_vals, c='b', label='Estimated')
            axs[i].errorbar(rd_stats, est_vals_stats['mean'], yerr=est_vals_stats['std'], fmt='o', c='b', label='$\hat{\Theta}_u$')
            axs[i]
            # est_pl_handles.append(est_pl)
            # We don't have an actual ground truth beta or end2end
            if param_name not in  ['beta', 'end2endx', 'end2endz']:
                axs[i].errorbar(rd_stats, vx_vals_stats['mean'], yerr=vx_vals_stats['std'], fmt='o', c='g', label='$\Theta_u$')
                # vx_pl = axs[i].scatter(rds, vx_vals, c='g', label='Vortex')
                # vx_pl_handles.append(vx_pl)
                pass
            fontsize = 10
            axs[i].set_ylabel(ylabel, fontsize=fontsize)
            # axs[i].tick_params(axis='both', which='major', labelsize=fontsize)
            if param_name == 'end2endx' or param_name == 'end2endz' or param_name == 'c':
                axs[i].set_yscale('linear')
                # axs[i].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
        fig.suptitle("$\Theta_u$ vs. $\hat{\Theta}_u$ " +"for {}".format(soil_key))
        # axs[0].legend()
        axs[-1].set_xlabel('$I_d$ (%)', fontsize=fontsize)
            # l = ax1.legend([(est_pl_handles), (vx_pl_handles)], ['Estimated', 'Vortex'],handler_map={tuple: HandlerTuple(ndivide=None)})
        figs[soil_key] = fig
    
    return figs

def plot_FEE_force_vs_rd(est_FEE_params_dict, vx_FEE_params_dict, d=0.1, Q=0.0, vx=1, vz=0):
    # Make some plot showing the predicted force vs the relative density for a fixed cut depth, and surcharge force
    fig, axs = plt.subplots(2, 1)
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
    for s, soil_key in enumerate(est_FEE_params_dict.keys()):
        est_param_names = list(est_FEE_params_dict[soil_key].keys())
        vx_param_names = list(vx_FEE_params_dict[soil_key].keys())
        del est_param_names[est_param_names.index('relative_density')]
        del vx_param_names[vx_param_names.index('relative_density')]
        # Remove beta from the list of params as we want the FEE to find it using optimization of N_gamma
        del est_param_names[est_param_names.index('beta')]
        del vx_param_names[vx_param_names.index('beta')]

        est_stats = {}
        vx_stats = {}
        for param_name in est_param_names:
            est_vals_stats, rd_stats = compute_FEE_param_stats(est_FEE_params_dict, soil_key, param_name)
            est_stats[param_name] = est_vals_stats
            if 'relative_density' not in est_stats:
                est_stats['relative_density'] = rd_stats
        for param_name in vx_param_names:
            vx_vals_stats, rd_stats = compute_FEE_param_stats(vx_FEE_params_dict, soil_key, param_name)
            vx_stats[param_name] = vx_vals_stats
            if 'relative_density' not in vx_stats:
                vx_stats['relative_density'] = rd_stats

        # Now compute FEE for both est and vx at each rd
        est_F = np.zeros(est_stats['relative_density'].shape)
        est_F_comp = np.zeros((est_stats['relative_density'].shape[0],2))
        vx_F = np.zeros(vx_stats['relative_density'].shape)
        vx_F_comp = np.zeros((vx_stats['relative_density'].shape[0],2))
        for i, rd in enumerate(vx_stats['relative_density']):
            est_params = {}
            vx_params = {}
            # Initialize est_params with the vx_params and then overwite the remaining params with est_stats
            for param_name in vx_param_names:
                vx_params[param_name] = vx_stats[param_name]['mean'][i].item()
                est_params[param_name] = vx_stats[param_name]['mean'][i].item()
            for param_name in est_param_names:
                est_params[param_name] = est_stats[param_name]['mean'][i].item()
            # Now set Q and d to the fixed values
            est_params['Q'] = Q
            est_params['d'] = d
            est_params['vx'] = vx
            est_params['vz'] = vz
            vx_params['Q'] = Q
            vx_params['d'] = d
            vx_params['vx'] = vx
            vx_params['vz'] = vz
            # Remove params for end2end. TODO: possibly graph this with the forces as well?
            if 'end2endx' in est_params.keys():
                del est_params['end2endx']
                del est_params['end2endz']
            # del vx_params['end2end']
            est_F[i], est_beta, est_F_comp[i,0], est_F_comp[i,1] = FEE(**est_params, minimizer='accurate')
            vx_F[i], vx_beta, vx_F_comp[i,0], vx_F_comp[i,1] = FEE(**vx_params, minimizer='accurate')
            print("debug")
        
        # Sort the results by relative density to nice line plot
        rds, inds = vx_stats['relative_density'].sort()
        vx_F = vx_F[inds]
        est_F = est_F[inds]
        # Now plot the results
        # est_pl = axs[0].plot(rds, est_F/f_mag_max*100, marker='o', c=colors[s], label='{}'.format(soil_key)+'-$\hat{F}^\mathrm{FEE}$')
        # vx_pl = axs[0].plot(rds, vx_F/f_mag_max*100, marker='s', linestyle='--', c=colors[s], label='{}'.format(soil_key)+'-$F^\mathrm{FEE}$')
        # # Plot x component of force
        # est_pl = axs[1].plot(rds, abs(est_F_comp[:,0])/f_x_max*100, marker='o', c=colors[s], label='{}'.format(soil_key)+'-$\hat{F}^\mathrm{FEE}$')
        # vx_pl = axs[1].plot(rds, abs(vx_F_comp[:,0])/f_x_max*100, marker='s', linestyle='--', c=colors[s], label='{}'.format(soil_key)+'-$F^\mathrm{FEE}$')
        # # Plot z component of force
        # est_pl = axs[2].plot(rds, abs(est_F_comp)[:,1]/f_z_max*100, marker='o', c=colors[s], label='{}'.format(soil_key)+'-$\hat{F}^\mathrm{FEE}$')
        # vx_pl = axs[2].plot(rds, abs(vx_F_comp[:,1])/f_z_max*100, marker='s', linestyle='--', c=colors[s], label='{}'.format(soil_key)+'-$F^\mathrm{FEE}$')
        # est_pl = axs[0].plot(rds, abs(est_F)/f_mag_max*100, marker='o', c=colors[s], label=soil_key)
        # vx_pl = axs[0].plot(rds, abs(vx_F)/f_mag_max*100, marker='s', linestyle='--', c=colors[s]) #, label=soil_key)
        # axs[0].hlines(y=100, color='k', xmin=0, xmax=100, linewidth=2, linestyle='-')
        # Plot x component of force
        est_pl = axs[0].plot(rds, abs(est_F_comp[:,0])/f_x_max*100, marker='o', c=colors[s], label=soil_key) #, label='{}'.format(soil_key)+'-$\hat{F}^\mathrm{FEE}$')
        vx_pl = axs[0].plot(rds, abs(vx_F_comp[:,0])/f_x_max*100, marker='s', linestyle='--', c=colors[s])#, label='{}'.format(soil_key)+'-$F^\mathrm{FEE}$')
        axs[0].hlines(y=100, color='k', xmin=0, xmax=100, linewidth=2, linestyle='-')
        # Plot z component of force
        est_pl = axs[1].plot(rds, abs(est_F_comp)[:,1]/f_z_max*100, marker='o', c=colors[s]) #, label='{}'.format(soil_key)+'-$\hat{F}^\mathrm{FEE}$')
        vx_pl = axs[1].plot(rds, abs(vx_F_comp[:,1])/f_z_max*100, marker='s', linestyle='--', c=colors[s])#, label='{}'.format(soil_key)+'-$F^\mathrm{FEE}$')
        axs[1].hlines(y=100, color='k', xmin=0, xmax=100, linewidth=2, linestyle='-')
    # set figure size
    fontsize = 16
    fig.set_size_inches(16, 9)
    axs[1].set_xlabel('$I_d$ (%)',fontsize = fontsize)
    # axs[0].set_ylabel('$\left|\hat{F}^\mathrm{FEE}\\right|$ (% of max)', fontsize=fontsize)
    # axs[0].set_yscale('function', functions=(sqrt_forward, sqrt_inverse))
    axs[0].set_ylabel('$\left|\hat{F}_x^\mathrm{FEE}\\right|$ (% of max)', fontsize=fontsize)
    axs[0].set_yscale('function', functions=(sqrt_forward, sqrt_inverse))
    axs[1].set_ylabel('$\left|\hat{F}_z^\mathrm{FEE}\\right|$ (% of max)', fontsize=fontsize)
    axs[1].set_yscale('function', functions=(sqrt_forward, sqrt_inverse))
    fig.suptitle('$F^\mathrm{FEE}$ & $\hat{F}^\mathrm{FEE}$ vs. $I_d$ for $d$='+'{:0.2f}m & '.format(d)+'$Q$='+'{:0.1f}N'.format(Q), fontsize=fontsize+6)
    axs[0].tick_params(axis='both', which='major', labelsize=fontsize)
    axs[1].tick_params(axis='both', which='major', labelsize=fontsize)
    # axs[2].tick_params(axis='both', which='major', labelsize=fontsize)
    axs[0].legend(handletextpad=0,loc='upper left',fontsize=fontsize-4)

    return fig

        # fig, ax1 = plt.subplots(1, 1)
        # # est_pl = axs[i].scatter(rds, est_vals, c='b', label='Estimated')
        # ax1.plot()
        # # est_pl_handles.append(est_pl)
        # if param_name != 'beta':
        #     axs[i].errorbar(rd_stats, vx_vals_stats['mean'], yerr=vx_vals_stats['std'], fmt='o', c='g', label='Vortex')
        #     # vx_pl = axs[i].scatter(rds, vx_vals, c='g', label='Vortex')
        #     # vx_pl_handles.append(vx_pl)
        #     pass
        # axs[i].set_ylabel(param_name)
        # fig.suptitle(soil_key)
        # axs[0].legend()
        # axs[-1].set_xlabel('Relative Density')
            # l = ax1.legend([(est_pl_handles), (vx_pl_handles)], ['Estimated', 'Vortex'],handler_map={tuple: HandlerTuple(ndivide=None)})

def generate_plots(pl_module, log_data, seqs):
    force_figs = {}
    fee_figs = {} # Will be empty of fee is not enabled
    for seq in seqs:
        # renormalize the data
        if log_data['input'][seq]['metadata']['normalized']:
            input = pl_module.inverse_data_transform(log_data['input'][seq])
        else:
            input = log_data['input'][seq]
        if log_data['output'][seq]['metadata']['normalized']:
            output = pl_module.inverse_normalize_transform(log_data['output'][seq])
        else:
            output = log_data['output'][seq]
        
        fig = plot_prediction(input, output, seq)
        force_figs[seq] = fig
        # ...log a Matplotlib Figure showing the model's predictions on a
        # random mini-batch
        if pl_module.hparams['physics_infused']:
            fig = plot_FEE_params(input, output, seq, pl_module.model.metadata_FEE_param_names, pl_module.hparams['unknown_FEE_params'], pl_module.hparams['add_uncertainty'])
            fee_figs[seq] = fig
    return force_figs, fee_figs

# Callback for producing graphs of the predicted models 
class FigureCallback(pl.Callback):

    def __init__(self):
        super().__init__()
        self.state = {'val_vis_seq': [], 'val_epoch': 0, 'val_batch': 0,
                    'train_vis_seq': [], 'train_epoch': 0, 'train_batch': 0}
    
    def on_validation_epoch_end(self, trainer, pl_module):
        # log the plots
        dataset_type='Validation'
        dataloader = pl_module.val_vis_dataloader(shuffle=False)
        preds = []
        # Performing the prediction loop this way is necessary because calling the predict function
        # directly causes errors with the weights being on the different devices
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                # this will move the batch to device using the LM or LDM
                batch = pl_module._apply_batch_transfer_handler(batch)
                # manually run the predict step
                out = pl_module.predict_step(batch, i)
                preds.append(out)
        self.log_plots(trainer, pl_module, preds, dataset_type)

        # free up the memory
        # pl_module.validation_log_data.clear()
        self.state['val_epoch'] += 1

    def log_plots(self, trainer, pl_module, log_data, dataset_type):
        if dataset_type == 'Validation':
            prefix = 'val'
        elif dataset_type == 'Train':
            prefix = 'train'
        elif dataset_type == 'Test':
            prefix = 'test'
        elif dataset_type == 'Predict':
            prefix = 'predict'
        
        log_data = unchunk_data(log_data)
        max_seq = 10

        if len(self.state[prefix+'_vis_seq']) == 0:
            n_seq = len(log_data['input'])
            # Assume a small dataset of < max_seq. If larger then want to warn user that this is being used differently than intended
            if n_seq > max_seq:
                warnings.warn("More than {} sequences in {} dataset. Only plotting {} random sequences".format(max_seq, dataset_type, max_seq))
                n_seq = max_seq
            # select sequences from the set to visualize the predictions
            self.state[prefix+'_vis_seq'] = pl_module.rnd_vis_seq_gen.sample(range(len(log_data['input'])), n_seq)
        force_figs, fee_figs = generate_plots(pl_module, log_data, self.state[prefix+'_vis_seq'])

        for seq in self.state[prefix+'_vis_seq']:
            trainer.logger.experiment.add_figure(dataset_type+"/ForceFigs/Actual vs Predicted Forces: Sequence {}".format(seq),
                force_figs[seq],
                global_step=self.state[prefix+'_epoch'] ) #* len(pl_module.train_dataloader())
            if pl_module.hparams['physics_infused']:
                trainer.logger.experiment.add_figure(dataset_type+"/FEEFigs/Predicted FEE Parameters: Sequence {}".format(seq),
                                fee_figs[seq],
                                global_step=self.state[prefix+'_epoch'] )
    
    def on_train_epoch_end(self, trainer, pl_module):
        dataset_type='Train'
        dataloader = pl_module.train_vis_dataloader(shuffle=False)
        preds = []
        # Performing the prediction loop this way is necessary because calling the predict function
        # directly causes errors with the weights being on the different devices
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                # this will move the batch to device using the LM or LDM
                batch = pl_module._apply_batch_transfer_handler(batch)
                # manually run the predict step
                out = pl_module.predict_step(batch, i)
                preds.append(out)
            self.log_plots(trainer, pl_module, preds, dataset_type)
        self.state['train_epoch'] += 1
    
    def on_val_batch_end(self, trainer, pl_module):
        self.state['val_batch'] += 1
    
    def on_val_batch_end(self, trainer, pl_module):
        self.state['train_batch'] += 1
    
    def load_state_dict(self, state_dict):
        self.state.update(state_dict)

    def state_dict(self):
        return self.state.copy()


# define the LightningModule
class DozerSoilPropEstModel(pl.LightningModule):
    def __init__(self, hparams, **kwargs):
        for override_hparam in kwargs.keys():
            hparams[override_hparam] = kwargs[override_hparam]
        for data_key in ["data_dir", "feat_keys"]:
            if data_key not in hparams.keys():
                raise KeyError(f"{data_key} is a required hparam in this model" )
        
        super(DozerSoilPropEstModel,self).__init__()
        self.save_hyperparameters(hparams)
        # Create random number generator for selecting the sequences to visualize
        self.rnd_vis_seq_gen = random.Random()
        self.rnd_vis_seq_gen.seed(self.hparams.get("random_vis_state", 42))
        # Set seed for reproducibility if desired
        if self.hparams.get("random_state", None) is not None:
            self._set_seed(self.hparams["random_state"])
        train, val, test, full = create_splits(data_dir=
                                    self.hparams.get("data_dir",'./data/debug_dataset_loader'),
                                    test_fraction = self.hparams.get("test_fraction", 0.3),
                                    val_fraction_of_train = self.hparams.get("val_fraction_of_train", 0.1),
                                    soil_type_test_holdout=hparams['soil_type_test_holdout'])
        
        # Annoying long number of return args. IDK if this is the best way to make this clean
        transforms = self._build_transforms(train)
        self.metadata_transform = transforms[0]
        self.metadata_FEE_param_names = transforms[1]
        self.data_transform = transforms[2]
        self.inverse_data_transform = transforms[3]
        self.normalize_transform = transforms[4]
        self.inverse_normalize_transform = transforms[5]
        self.FEEClipBounds = transforms[6]
        self.FEERegBounds = transforms[7]

        self.n_vis_seq = self.hparams.get("n_vis_seq", 8)
        self.train_data, self.val_data, self.test_data, self.full_data, self.train_vis_data, self.val_vis_data, self.test_vis_data = self._build_datasets(train, val, test, full, self.n_vis_seq)
        self.model = self._build_model()
        self.loss = self._build_loss()
        self.example_input, feat_dim = self.model.get_example_input() # should be example_input_array to make graph work, but doesn't work with dicts
        self.hparams["feat_dim"] = feat_dim
        self.save_hyperparameters(hparams) # Save again to include feat_dim
        
        self.train_log_data = []
        self.validation_log_data = []
        self.test_log_data = []
    
    def forward(self, input):
        return self.model.forward(input)

    def train_dataloader(self, shuffle=True):
        return DataLoader(self.train_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4), 
                            num_workers=self.hparams.get("num_workers", 16))
    
    def train_vis_dataloader(self, shuffle=False):
        return DataLoader(self.train_vis_data, shuffle=False,
                            batch_size=self.n_vis_seq, 
                            num_workers=self.hparams.get("num_workers", 16))
    
    def val_dataloader(self, shuffle=False):
        return DataLoader(self.val_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4),
                            num_workers=self.hparams.get("num_workers", 16))
    
    def val_vis_dataloader(self, shuffle=False):
        return DataLoader(self.val_vis_data, shuffle=shuffle,
                            batch_size=self.n_vis_seq,
                            num_workers=self.hparams.get("num_workers", 16))
    
    def test_dataloader(self, shuffle=False):
        return DataLoader(self.test_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4),
                            num_workers=self.hparams.get("num_workers", 16))
    
    def test_vis_dataloader(self, shuffle=False):
        return DataLoader(self.test_vis_data, shuffle=shuffle,
                            batch_size=self.n_vis_seq,
                            num_workers=self.hparams.get("num_workers", 16))
    
    def full_dataloader(self, shuffle=False):
        return DataLoader(self.full_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4), 
                            num_workers=self.hparams.get("num_workers", 16))

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        out_dict = self.forward(batch)
        # Is there a better way to do this that doesn't require logging as much data?
        # log_data = {"input": batch, "output": out_dict}
        # self.train_log_data.append(log_data)
        loss, metrics = self.loss(out_dict, batch)

        self.log("Train/Loss/loss", loss,on_step=True, on_epoch=True, prog_bar=True, logger=True)
        for key in metrics:
            self.log(f"Train/Loss/{key}", metrics[key], on_step=True, on_epoch=True, prog_bar=False, logger=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        out_dict = self.forward(batch)
        # Is there a better way to do this that doesn't require logging as much data?
        # log_data = {"input": batch, "output": out_dict}
        # self.validation_log_data.append(log_data)
        loss, metrics = self.loss(out_dict, batch)
        self.log("Validation/Loss/loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        for key in metrics:
            self.log(f"Validation/Loss/{key}", metrics[key], on_step=True, on_epoch=True, prog_bar=False, logger=True)
        return loss
    
    
    def test_step(self, batch, batch_idx):
        out_dict = self.forward(batch)
        loss, metrics = self.loss(out_dict, batch)
        self.log("Test/Loss/loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        for key in metrics:
            self.log(f"Test/Loss/{key}", metrics[key], on_step=True, on_epoch=True, prog_bar=False, logger=True)
        return loss
    
    def predict_step(self, batch, batch_idx):
        out_dict = self.forward(batch)
        pred = {"input": batch, "output": out_dict}
        return pred
    
    # TODO: Determine if we need this method
    # def validation_epoch_end(self, outputs):
    #     avg_loss = torch.stack(
    #         tuple(
    #             output["batch_val_loss"] 
    #             for output in outputs
    #         )
    #     ).mean()
        
    #     return {
    #         "val_loss": avg_loss,
    #         "progress_bar":{"avg_val_loss": avg_loss}
    #     }

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.hparams.get("lr", 0.001))
        return optimizer
    
    ## Convenience Methods ##
    def fit(self): #TODO: Evaluate if this had an effect
        # self._set_seed(self.hparams.get("random_state", 42))
        self._build_trainer()
        # self.logger.log_graph(self)
        self.trainer.fit(self)

    def test(self):
        # self._set_seed(self.hparams.get("random_state", 42))
        self._build_trainer()
        self.trainer.test(self)

    def _set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _build_datasets(self, train, val, test, full_data, n_vis_seq):
        train_data = DozerSoilDataset(train, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        n_train_vis_seq = min(n_vis_seq, len(train))
        train_vis = train[self.rnd_vis_seq_gen.sample(range(len(train)), n_train_vis_seq)]
        train_vis_data = DozerSoilDataset(train_vis, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        val_data = DozerSoilDataset(val, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        n_val_vis_seq = min(n_vis_seq, len(test))
        test_vis = test[self.rnd_vis_seq_gen.sample(range(len(test)), n_val_vis_seq)]
        test_vis_data = DozerSoilDataset(test_vis, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        test_data = DozerSoilDataset(test, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        n_test_vis_seq = min(n_vis_seq, len(val))
        val_vis = val[self.rnd_vis_seq_gen.sample(range(len(val)), n_test_vis_seq)]
        val_vis_data = DozerSoilDataset(val_vis, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        full_data = DozerSoilDataset(full_data, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        return train_data, val_data, test_data, full_data, train_vis_data, val_vis_data, test_vis_data
    
    def _build_transforms(self, data):
        # Create temporary datasets and dataloders to compute the mean and std of the data
        metadata_FEE_param_names = get_metadata_FEE_param_names()
        FEEClipBounds, FEERegBounds, FEERanges = build_FEELimits(metadata_FEE_param_names)
        metadata_transform = TransformMetadata(metadata_FEE_param_names, correct_friction_angles=self.hparams.get("correct_friction_angles", False))
        corrDataset = CorrectDataset(remove_gravity=self.hparams.get("remove_gravity", False)) # should not be inverted later
        data_transform = transforms.Compose([corrDataset, MakePositionRelative()]) 
        train_data_unnorm = DozerSoilDataset(data, metadata_transform=metadata_transform, data_transform=data_transform)
        train_dataloader = DataLoader(train_data_unnorm, batch_size=self.hparams.get("batch_size", 100))
        std, mean = batch_std_mean(train_dataloader, metadata_FEE_param_names)
        # If we are estimating the uncertainty of the FEE parameters then we need to build the metadata transform with the variances
        # This doesn't affect the normalization of the input data (it may affect normalization of the metadata, but assuming range is used this should be fine)
        ranges = FEERanges
        if self.hparams.get("add_uncertainty", False):
            FEE_Metadata_std = build_FEE_Metadata_std(FEERanges, metadata_FEE_param_names)
            metadata_transform = TransformMetadataWithVariances(metadata_FEE_param_names, FEE_Metadata_std, correct_friction_angles=self.hparams.get("correct_friction_angles", False))
            force_covar_ranges = build_force_covar_ranges(std, physics_infused=self.hparams.get("physics_infused", False))
            ranges = {**ranges, **force_covar_ranges}
        # Add in the end2end parameter normalizations if we are using them
        if self.hparams.get("add_end2end", False):
            std, mean, end2end_covar_ranges = build_end2end_norms(std, mean, add_end2end_uncertainty=self.hparams.get("add_end2end_uncertainty", False))
            ranges = {**ranges, **end2end_covar_ranges}
        same_norm_keys_dict = build_same_norm_keys_dict()

        # Now build the transforms
        normalize_transform = NormalizeDozerSoil(mean, std, ranges, self.hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict)
        inverse_normalize_transform = InverseNormalize(mean, std, ranges, self.hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict)
        data_transform = transforms.Compose([corrDataset, MakePositionRelative(), normalize_transform])
        inverse_data_transform = transforms.Compose([inverse_normalize_transform, MakePositionAbsolute()])
        return metadata_transform, metadata_FEE_param_names, data_transform, inverse_data_transform, normalize_transform, inverse_normalize_transform, FEEClipBounds, FEERegBounds
    
    def _build_loss(self):
        # TODO: Determine if we want more metrics if they should be separate classes or added to this class
        return CuttingForceLoss(self.hparams['physics_infused'], self.hparams['add_end2end'], self.normalize_transform, self.inverse_data_transform,
                                self.FEERegBounds, get_metadata_FEE_param_names(),
                                self.hparams["unknown_FEE_params"], self.hparams["loss_type"], self.hparams["loss_weights"])

    def _build_trainer(self):
        # Try catch block to determine if the trainer is already defined
        try:
            hasattr(self, 'trainer')
        except:
            self.trainer_params = self._get_trainer_params()
            self.trainer = pl.Trainer(**self.trainer_params)
        
    
    def _get_trainer_params(self):

        monitor = self.hparams.get("checkpoint_monitor", "Train/Loss/loss")
        # replace all / with - for filename
        monitor_str = monitor.replace("/", "-")
        monitor_str = "{"+monitor_str+":0.0f}"
        if self.hparams["physics_infused"]:
            phys_inf = "phys_inf"
        else:
            phys_inf = "no_phys_inf"
        dataset_shorthand = self.hparams["dataset_shorthand"]
        filename = f"{dataset_shorthand}-{phys_inf}-{{epoch:02d}}-{monitor_str}"

        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            save_last=True,
            save_top_k=10,
            every_n_epochs=self.hparams.get("checkpoint_every_n_epochs", 10),
            monitor=monitor,
            save_on_train_epoch_end=True,
            mode=self.hparams.get(
                "checkpoint_monitor_mode", "min"
            ),
            verbose=self.hparams.get("verbose", True),
            filename=filename
        )

        early_stop_callback = pl.callbacks.EarlyStopping(
            monitor=self.hparams.get(
                "early_stop_monitor", "Validation/Loss/loss" # TODO: Revisit this
            ),
            min_delta=self.hparams.get(
                "early_stop_min_delta", 0.001
            ),
            patience=self.hparams.get(
                "early_stop_patience", 6
            ),
            verbose=self.hparams.get("verbose", True),
        )

        model_summary_callback = pl.callbacks.ModelSummary(max_depth=-1)
        # device_stats_callback = pl.callbacks.DeviceStatsMonitor()
        # TODO: Add profiler later when optimizing: https://lightning.ai/docs/pytorch/stable/tuning/profiler_basic.html
        fig_callback = FigureCallback()
        if not self.hparams.get("disable_logging", False):
            if self.hparams["physics_infused"]:
                phys_inf = "phys_inf"
            else:
                phys_inf = "no_phys_inf"
            dataset_shorthand = self.hparams["dataset_shorthand"]
            save_dir = f"./lightning_logs/{dataset_shorthand}-{phys_inf}/"
            logger = pl_loggers.TensorBoardLogger(save_dir=save_dir,log_graph=True)
            callbacks = [checkpoint_callback, early_stop_callback, model_summary_callback, fig_callback]
        else:
            logger = False
            callbacks = [model_summary_callback]


        trainer_params = {
            "callbacks": callbacks,
            "accumulate_grad_batches": self.hparams.get(
                "accumulate_grad_batches", 1
            ),
            "logger": logger,
            "log_every_n_steps": self.hparams.get("log_every_n_steps", 50),
            "devices": self.hparams.get("devices", "auto"),
            "accelerator": self.hparams.get("accelerator", "auto"),
            "limit_train_batches": self.hparams.get("limit_train_batches", 1),
            "max_epochs": self.hparams.get("max_epochs", 10),
            "gradient_clip_val": self.hparams.get(
                "gradient_clip_val", 0
            ),
            "num_sanity_val_steps": self.hparams.get("num_sanity_val_steps", 0),
        }
        return trainer_params
    
    def _build_model(self):
        # TODO: Consider passing config as a dictionary
                # Create example input array. Useful for visualizing the model graph and debugging
        temp_dataloader = DataLoader(self.train_data,
                                    batch_size=self.hparams.get("batch_size", 4), 
                                    num_workers=self.hparams.get("num_workers", 16))
        metadata_FEE_param_names = get_metadata_FEE_param_names()
        return DozerSoilPropEstNet(self.hparams['feat_keys'], temp_dataloader, self.hparams['sample_len'],
                        self.hparams['t_reduction'], self.hparams['d_model'], self.hparams['num_heads'],
                        self.hparams['num_layers'], self.hparams['dim_feedforward'],
                        dropout=self.hparams['dropout'], pos_encoding=self.hparams['pos_encoding'],
                        activation=self.hparams['activation'], norm=self.hparams['normalization_layer'],
                        freeze=self.hparams['freeze'], physics_infused=self.hparams['physics_infused'], 
                        metadata_FEE_param_names=metadata_FEE_param_names, unknown_FEE_params=self.hparams['unknown_FEE_params'],
                        unknown_FEE_params_logvars=self.hparams['unknown_FEE_params_logvars'],
                        NormalizeTransform=self.normalize_transform, InvNormalizeTransform=self.inverse_normalize_transform,
                        FEE_bounds=self.FEEClipBounds, add_end2end=self.hparams['add_end2end'], add_uncertainty=self.hparams['add_uncertainty'],
                        add_end2end_uncertainty=self.hparams['add_end2end_uncertainty'])

def logpath_helper(phys_inf, dataset_shorthand, version):
    if phys_inf:
        phys_inf = "phys_inf"
    else:
        phys_inf = "no_phys_inf"
    log_dir = f'./lightning_logs/{dataset_shorthand}-{phys_inf}/lightning_logs/version_{version}'
    checkpoint_path = 'checkpoints/last.ckpt'
    checkpoint_path = os.path.join(log_dir, checkpoint_path)
    return log_dir, checkpoint_path

def dataset_helper(dataset_shorthand):
    if dataset_shorthand == 'Vortex-default':
        data_dir = './data/record_dataset0'
        correct_friction_angles =  True
        remove_gravity =  True
    elif dataset_shorthand == 'Vortex-default-thin':
        data_dir = './data/record_dataset1-Vortex-default-thin-blade'
        correct_friction_angles =  False
        remove_gravity =  False
    elif dataset_shorthand == 'Vortex-FEE':
        data_dir = './data/record_dataset2-FEE_compatible-Qfix'
        correct_friction_angles =  False
        remove_gravity =  False
    else:
        raise ValueError('Invalid dataset shorthand')
    return data_dir, correct_friction_angles, remove_gravity

if __name__ == '__main__':
    # TODO: Load this from file
    dataset_shorthand = 'Vortex-FEE'
    # dataset_shorthand = 'Vortex-default'
    # dataset_shorthand = 'Vortex-default-thin'
    data_dir, correct_friction_angles, remove_gravity = dataset_helper(dataset_shorthand)
    loss_weights = {'fee_param_range_reg_invalidate': 10.0,
                    'fee_param_range_reg': 1.0,
                    'diff_d_mse_reg': 0.05,
                    'c_mae_reg': 0.03, # Not Used
                    'beta_mae_reg': 1.0, # Not Used
                    'phi_mae_reg': 0.01, # Not Used
                    'N_gamma_beta_mae_reg': 1.0, # Not Used
                    'dN_gamma_beta_mae_reg': 0.2,
                    'N_c_mae_reg': 0.1, # Not Used
                    'end2end_mae_reg': 0.03,
                    'end2endxz_mae_reg': [1.0, 0.2],
                    'F_mag_mae_loss': 1.0,
                    'Fxz_mae_loss': [1.0, 0.2],
                    'F_mag_mse_loss': 1.0, # Not Used
                    'Fxz_mse_loss': [1.0, 0.1], # Not Used
                    'F_mag_nll_loss': 0.5, # Will need tuned
                    }

    hparams = hparams = {
        # Required hparams
        # Data Parameters
        "data_dir": data_dir,
        'correct_friction_angles': correct_friction_angles,
        'remove_gravity': remove_gravity,
        'dataset_shorthand': dataset_shorthand,
        'test_fraction': 0.1,
        'val_fraction_of_train': 0.1,
        'soil_type_test_holdout': [None], # Must be capitalized [None, 'Clay', 'Loam', 'Sand', 'Gravel']
        'metadata_norm_method': 'range',
        'random_vis_state': 42, # For selecting Visualization ranges
        'random_state': 42, # For Making training deterministic
        # Optional hparams
        "num_workers": 0, # Keep this at 0 because of windows bug
        "accelerator": "gpu",
        "devices": 1,
        "lr": 1e-2,
        "limit_train_batches": None,
        "max_epochs": 100,
        "n_gpu": 1,
        "batch_size": 100,
        # allows us to "simulate" having larger batches 
        "accumulate_grad_batches": 1,
        "gradient_clip_val": 0, # possiblu use this to reduce big jumps in the loss # TODO: Try this soon
        "disable_logging": False,
        "checkpoint_monitor": "Train/Loss/N_mag_mean",
        "checkpoint_monitor_mode": "min",
        "checkpoint_every_n_epochs": 10,
        # "early_stop_monitor": "Validation/Loss/N_mag_mean", # TODO: Should probably be validation if we are using validation
        "early_stop_monitor": "Train/Loss/N_mag_mean",
        "early_stop_min_delta": 10,
        "early_stop_patience": 20, # TODO: Could be smaller for default dataset
        "num_sanity_val_steps": None, # TODO: For debugging long sanity checking
        "log_every_n_steps": 1,
        "n_vis_seq": 8, # Number of sequences to visualize during training
        # Network Parameters
        'd_model': 12,
        'num_heads': 2,
        'num_layers': 2,
        'dim_feedforward': 20,
        'dropout': 0.1,
        'pos_encoding': 'fixed',
        'activation': 'gelu',
        'normalization_layer': 'LayerNorm',
        'freeze': False,
        'feat_keys': ['position', 'velocity', 'action'],#, 'surchargeForce'],
        # 'feat_keys': ['cuttingForce'],
        'sample_len': 60,
        't_reduction': 6,
        'physics_infused': True, # Enable physics infused model
        'add_end2end': False, # Add end2end/residual force
        'add_uncertainty': True, # Enable uncertainty for FEE params
        'add_end2end_uncertainty': False, # Independently enable uncertainty for end2end/residual force
        'unknown_FEE_params': ['c', 'beta', 'phi', 'delta', 'diff_d'],
        # 'unknown_FEE_params': ['beta','diff_d'], # Don't estiamte any FEE params just use to get end2end
        'unknown_FEE_params_logvars': ['c', 'beta', 'phi', 'delta'], # Just testing right now
        'loss_weights': loss_weights,
        'loss_type': 'nll', # 'mae' or 'mse' or 'nll'
        'notes' : (
            "v92 FEE - Angsum fix helped a bunch running for longer now."
            "v91 FEE - Trying with angsum fix in Jacobian. also changed rho norm"
            "upping nll loss weight to 0.5\n"
            "v60+ FEE - Debugging plotting!!!\n"
            "v59 FEE - upped nll loss again.\n"
            "v58 FEE - upped nll loss to see if that helps.\n"
            "v57 FEE -  back to regular nll, but with end2end uncertainty.Worked better, but mae still high\n"
            "v56 FEE - fixed loss bug, and reduced nll loss weight again.\n"
            "v55 FEE - Adding mae to nll.\n"
            "v54 FEE - Trying with uncertainty again.and nnl loss agian, but added some more logging. and made nll loss weight smaller \n"
            "v53 FEE - Trying with uncertainty again.and nnl loss.\n"
            "v52 FEE - Trying with uncertainty again.- forgot to switch loss back to nll\n"
            "v51 FEE - still diff_d mse reg disabled, changed end2end x back and doubled overall end2end mae weight. - made delta worse a bit\n"
            "v50 FEE - diff_d mse reg disabled, changed end2end x weight from 1 to .2 - Made worse phi est if anything\n "
            "v49 FEE - Disabled diff_d mse reg. and now estimating params again.\n"
            "V48 FEE - Trying with just beta and diff_d as unknowns. Seeing what size end2end gets to.\n"
            "v47 FEE - changing back to FEE. Seeing if c clipping is helping.\n"
            "v25 default-thin - adding back in delta.\n"
            "v24 default-thin - testing with added c clipping of 15e3\n"
            "v23 default-thin - testing with no delta estimated.\n"
            "v22 default-thin - testing with different seed. 43 instead of 42.\n"
            "v21 default-thin - testing without uncertainty.\n"
            "v20 default-thin - adding in invalidation of NNL loss\n"
            "v19 - defualt-thin - test\n"
            "v46 FEE - correcting use of weight in nll loss\n"
            "v45 FEE - adding end2end and end2end uncertainty back in. running for 50 epochs.\n"
            "v44 FEE - Trying without end2end at all\n"
            "v43 FEE - Testing out removing independent end2end uncertainty.\n"
            "v41-42 FEE - Beginiging to test NLL loss.\n"
            "v40 FEE - Testing out adding independent end2end uncertainty.\n"+
            "v39 FEE - Testing out cholesky decomposition for uncertainty.\n"+
            "v38 FEE - enabling uncertainty to see if it has an effect even though loss is not implemented yet.\n"+
            "v37 FEE - unreverted random changes after verifying that was the cause of the difference. That is ok for now.\n" +
            "v36 FEE - v35 was different (seems to be network initialization) verifying by revertting random changes mostly\n" +
            "v35 FEE - Testing with changes to random, other minor changes\n" +
            "v34 FEE - Testing with end2end, and uncertainty\n" +
            "v33 FEE - Testing with end2end, no uncertainty (still worked!)\n" +
            "v32 trying out with the latest code and bug norm bug fixed (worked!)\n" +
            "v31 working with DozerSoilPropEstNet_working_revertedsome.py (fixed normalization bug)\n" +
            "v29 FEE - trying to isolate problem. debugging.\n" +
            "v28 FEE - trying to isolate problem. less reverted\n" +
            "v27 FEE - Reverting changes to network forward function. still no end2end\n" +
            "v26 FEE - Trying without end2end\n" +
            "v25 FEE - debugging now\n" +
            "v24 FEE - double checking this still matches up with new code\n" +
            "v 22-23 FEE - now these are same with addition of set seed\n" +
            "v21 FEE - testing to see if it aligns with v18. orders should be same...\n" +
            "v20 FEE - still on stash but with a couple of minor changes\n" +
            "v19 FEE - Reverted to 3f034dbd92f9c7c54cb80cfef06679f8ce66e7ca (stash)\n" +
            "v18 FEE - Reverted to 3aa83a738f1d0bed551169873fe66718853b7622\n" +
            "v17 FEE - Testing with fee dataset with changes to loss structure.\n" +
            "v16 FEE - Testing with fee dataset with added Jacobain. No change to loss yet\n" +
            "v14 FEE - Testing that it all still works before modifying\n" +
            "v10 FEE - Testing with fee dataset with bugfix to delta_leq_q reg. Plots for paper\n" +
            "v18 THIN - Training again with delta_leq_phi normalization bug fix. Updated plots with invalidation fEE params in averaging are invalid e.g. 'remove'.\n" +
            "v17 set end2end weight back to .03\n" +
            "v16 Fixed bug in using normalized not unnormalized dn to determine if d<0\n" +
            "v15 THIN - made end2end reg gain 5 times large from .03 to .15. X end2end was very large this last run. tHis makes sense that this would be large because the model is not penalized as often for making it large.\n" +
            "v14 THIN - testing same change to d_valid worked well on fee dataset.\n" +
            "v12 FEE dataset - testing change to d_valid.\n" +
            "v11 FEE dataset - testing thin dataset without c reg. just want to see if it works. if not that is ok.It still works pretty well. Force plot is a tad worse, but phi is better, c is worse...\n" +
            "v13 (best!!!) I think v12 was a bit better than v12, but had x end2end collapse to 0 meaning error is worse during good times too. but trying turning of c reg and setting end2end reg back to .03 to compare\n" +
            "v12 c is underestimated for loam and clay. Going to first try upping end2end reg weight to .1\n" +
            "v11 THIN (BEST!) - Trying with same config that was good for FEE dataset. Including full dataset to begin with.\n" +
            "v10(BEST! - creg, dN_gamma_beta reg, diff_d, full dataset) (v9) was ok, but the force for loam drops and high density. add back in diff_d\n" +
            "v9 (v8) looked like v1 still. I think it is the c reg. setting dN_gamma_beta=.2 and enabling creg. still no rd>60 thing.\n" +
            "v8 Thinking more methodically/clearly: Getting rid of rd>60 thing, setting dN_gamma_beta back to .1 from .2. Want to get back to looking more like v0\n" +
            "v7 Adding delta back in to see if it breaks anything.\n" +
            "v6 adding back end2end to see if that will help phi. removing diff_d didn't help.\n" +
            "v5 try without diff_d to see if phi will be estimated more correctly\n" +
            "v4 trying again but with averaging over 10 samples for vx and vz\n" +
            "v3 (should have been v3 last time) adding dNgamma back in to see if Vortex-fee still works with our changes\n" +
            "v2 trying to determine if there is a bug in the way delta is calculated. trying on fee dataset.\n" +
            "v10 (v9) didn't hurt, but didn't change much either. going to try disabling end2end\n" +
            "v9 (v8) didn't have right valid condition. Now making it doesn't penalize when d isn't valid.\n" +
            "v8 (v7) made beta a bit smaller and I think phi a tad bit smaller, but hard to tell. Going to try not penalizing end2end when model is invalid. Hope it doesn't converge to making model invalid intentionally.\n" +
            "v7 (v6) was better the force plot looks ok, but the params are not great. Turning of dN_gamma_beta to see if that allows beta to vary more and allows phi and c to be more reasonable.\n" +
            "v6 Got rid of c reg again. now removing gravel and sand above 80 and nothing else. also had to remove stratification of dataset wrt relative density\n" +
            "v5 Add in c reg to see if we can get it to go down a bit.\n" +
            "v4 Not terribly helpful. delta is collapsing to 0. could add c reg, but trying without delta first.\n" +
            "v2 That was worse. I think that we need to remove just the clay and sand for those, but I think that will break plotting. For now add back in, and set surcharge contribution factor to .5.\n" +
            "v1 that wasn't great... Trying removing relative densities > 60% to see if that helps. Idea is that those samples are contaminating the dataset and are not representative of real soil physics.\n" +
            "v0 First run with Vortex-default-thin dataset.\n" +
            "v1 Testing out with FEE dataset to see if I broke anything. I think this config is the same as v6, but I'm not sure. I think this is the best config so far.\n" +
            "v9 Turning c red down to 0.001 and upping dN_gamma_beta reg to .4 from .2\n" +
            "v8 (v7) Turning c reg down to .01 weight. previous run converged to overestimating phi and underestimating c and delta.\n" +
            "v7 (v6) worked pretty well, but still having issues where depth of cut is smalll. Add back in c reg with .03 weight as test. Need to test other dataset again soon.\n" +
            "v6 Adding delta<=phi reg with weight of 1. This is to combat phi getting too small and delta getting large. This is also more justifiable than c reg.\n" +
            "v5 Last run was maybe and improvement, hard to tell. Now going to try and get rid of c reg to see if that will allow better est of phi.\n" +
            "( I was confused about the versions review. v1 not v2 is best based on looking at param figs)\n" +
            "v4 Changing weights back for end2end. .03 for overall and .2 for z. Then moving dNgamma_beta to .2 Hope is to get dN_gamma beta to look more like v1(was typo here before). if this doesn' work try setting end2end weights like v2.\n" +
            "v3 Trying to get x end2ed loss to be smaller. Upped end2end weight from .05 to .08 and chagned z weight to .075 to keep it the same contribution as before the overall weight change.\n" +
            "v2 Changing z end2ed weight to 0.12 to allow model to use z as much as it did before changing the end2end overall weight to .05.\n" +
            "v1(best) Upping end2end weight from .03 to .05 to see if we can get better param estimation for soils where we can penetrate the ground.\n" +
            "v0 Turning dN_gamma_beta back to 0.1 to see if we can match version 1/131 performance (which isn't great, but wanting to rule out other issues).\n" +
            "Now trying out default/old dataset to see if performance holds up with the new scaling of end2end and the increase of dN_beta_gamma weight."
        )
    }

    task = ['train', 'eval'] # ['train', 'test', 'eval']
    # Config for loading a checkpoint. overrides hparams if not training.
    phys_inf_eval = True
    dataset_shorthand_eval = 'Vortex-FEE'; version_eval = 14; d_eval = 0.2
    # dataset_shorthand_eval = 'Vortex-default'
    # dataset_shorthand_eval = 'Vortex-default-thin'; version_eval = 18; d_eval = 0.1
    data_dir_eval, _, _ = dataset_helper(dataset_shorthand_eval)
    log_dir, checkpoint_path = logpath_helper(phys_inf_eval, dataset_shorthand_eval, version_eval)
    fig_dir_name = "figures_latex_svg"

    dz = None

    if 'train' in task:
        dz = DozerSoilPropEstModel(hparams)
        dz.fit()
        log_dir, _ = logpath_helper(hparams['physics_infused'], dataset_shorthand, dz.trainer.logger.version)
        # For restoring full training....
        # model = LitModel()
        # trainer = Trainer()

        # # automatically restores model, epoch, step, LR schedulers, etc...
        # trainer.fit(model, ckpt_path="some/path/to/my_checkpoint.ckpt")
    
    if 'test' in task:
        if dz is None:
            dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path)
        with torch.no_grad():
            dz.test()

    if 'eval' in task:
        if dz is None:
            dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path, data_dir=data_dir_eval, disable_logging=False) # Loading data_dir instead for debugging
        # dz.eval() # Turns off dropout and layer norm I think... # TODO: !!!!!!!!!!!!!!!!!!!!!!!!!!!!!Probably comment this back in!!!!!!!!!!!!
        # dz._build_trainer()
        # trainer = dz.trainer
        trainer = pl.Trainer(logger=False)
        # dataloader = dz.test_dataloader(shuffle=False)
        dataloader = dz.full_dataloader(shuffle=False)
        with torch.no_grad():
            preds = trainer.predict(dz, dataloader)
        # chunk_len = 0
        # for batch in train_preds:
        #     chunk_len += len(batch['input']['position'])
        # print("N batches: {}".format(len(train_preds)))
        # print("chunked length: {}".format(chunk_len))
        preds = unchunk_data(preds)
        # print("unchunked length: {}".format(len(train_preds['input'])))
        # print("debug")

        fig_dir = os.path.join(log_dir, fig_dir_name)
        if not os.path.exists(fig_dir):
            os.makedirs(fig_dir)

        if hparams['physics_infused']:
            est_FEE_params_dict, vx_FEE_params_dict = extract_FEE_vs_rd(dz, preds, dz.FEEClipBounds, param_limit_violation_behavior='remove')

            param_figs = plot_FEE_param_preds(est_FEE_params_dict, vx_FEE_params_dict)
            f_v_rd_fig = plot_FEE_force_vs_rd(est_FEE_params_dict, vx_FEE_params_dict, d=d_eval, Q=0.0)
            # Save figures in log directory
            for soil_type in param_figs.keys():
                fig = param_figs[soil_type]
                filepath = os.path.join(fig_dir, soil_type+"_params")
                filepath = filepath.replace(':', '--')
                fig.savefig(filepath+'.png')
                fig.savefig(filepath+'.svg')
            filepath = os.path.join(fig_dir, "F_v_rd")
            filepath = filepath.replace(':', '--')
            f_v_rd_fig.savefig(filepath+'.png')
            f_v_rd_fig.savefig(filepath+'.svg')
        
        n_seq = 3
        rnd_vis_gen = random.Random()
        # Could use dz.rnd_vis_gen here, but that might result in different sequences being visualized run to run if training differs
        # rnd_vis_gen.seed(dz.hparams.get("random_vis_state", 42))
        rnd_vis_gen.seed(0)
        seqs = rnd_vis_gen.sample(range(len(preds['input'])), n_seq)
        force_figs, fee_figs = generate_plots(dz, preds, seqs)
        # Save figures in log directory
        for seq in force_figs.keys():
            fig = force_figs[seq]
            filepath = os.path.join(fig_dir, "sequence_"+str(seq)+"_force")
            # filepath = filepath.replace(':', '--')
            fig.savefig(filepath+'.png')
            fig.savefig(filepath+'.svg')
        for seq in fee_figs.keys():
            fig = fee_figs[seq]
            filepath = os.path.join(fig_dir, "sequence_"+str(seq)+"_fee_params")
            # filepath = filepath.replace(':', '--')
            fig.savefig(filepath+'.png')
            fig.savefig(filepath+'.svg')

        plt.show()

    # plot_FEE_params(input, output, seq, dz.model.metadata_FEE_param_names, dz.hparams['unknown_FEE_params'])
    # plt.show()
    print("debug")

        


    # dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path)
    # test = 1
    # dz.test()

    # fake_image_batch = Tensor(4, 28 * 28)
    # imgs, labels = next(iter(dz.test_dataloader()))

    # # embeddings = encoder(fake_image_batch)
    # # print("⚡" * 20, "\nPredictions (4 image embeddings):\n", embeddings, "\n", "⚡" * 20)
    # # reconstruction = autoencoder.decoder(embeddings)

    # x = imgs.view(imgs.size(0), -1)
    # r_imgs = dz.model(x)
    # for i in range(len(imgs)):
    #     img = imgs[i].detach().numpy().reshape(28,28)
    #     rimg = r_imgs[i].detach().numpy().reshape(28,28)
    #     # create subplot with 2 columns and 1 row
    #     fig, ax = plt.subplots(2, 1)
    #     # plot the image
    #     ax[0].imshow(img, cmap='gray')
    #     ax[0].set_title('Original')
    #     ax[1].imshow(rimg, cmap='gray')
    #     ax[1].set_title('Reconstruction')
    # plt.show()