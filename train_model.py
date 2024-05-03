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
import pandas as pd
import numpy as np
import copy
from sklearn.linear_model import LinearRegression
from import_dataset import create_splits, unchunk_data, extract_FEE_vs_rd, logvar_to_std,  batch_std_mean, build_FEELimits, \
                                        build_FEE_Metadata_std, build_end2end_norms, build_force_covar_ranges, build_same_norm_keys_dict, \
                                        get_metadata_FEE_param_names, \
                                        DozerSoilDataset, \
                                        NormalizeDozerSoil, InverseNormalize,\
                                        MakePositionRelative, MakePositionAbsolute, \
                                        TransformMetadata, TransformMetadataWithVariances, CorrectDataset
from DozerSoilPropEstNet import DozerSoilPropEstNet, CuttingForceLoss
import warnings
from FEE import FEE
import math
import re

# Configure matplotlib to use latex
# plt.rcParams.update({
#     "text.usetex": True,
#     "font.family": "Helvetica"
# })

f_x_max = 30000.0
f_z_max = 20000.0
f_mag_max = math.sqrt(f_x_max**2+f_z_max**2)
latex_FEE_params = {"phi": '$\phi$', "gamma": '$\gamma$', "delta": '$\delta$', "beta": '$\\beta$', "rho": '$\\rho$', "alpha": '$\\alpha$', "w": '$w$', "d": '$d$', "c": '$c$', "c_a": '$c_a$', "Q": '$Q$', "vx": '$v_x$', "vz": '$v_z$', 'end2endx': '$F_{x}^r$', 'end2endz': '$F_{z}^r$'}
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
    f_step = input['step'].detach().cpu()
    f_pred_step = output['pred_step'].detach().cpu()
    # s = input['surchargeForce']
    # simFEE = input['FEEForce']
    f_fig = plt.figure()
    f_ax = f_fig.gca()
    ## Actual Force
    f_ax.plot(f_step, f[:,0]/f_x_max*100,'-r', label='$F_x$')
    f_ax.plot(f_step, f[:,1]/f_z_max*100,'-b', label='$F_z$')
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
    rd = input['metadata']['relative_density']
    assert torch.all(rd == rd[0]), "Relative density is not constant for sequence {}".format(seq)
    plt.suptitle("Actual vs Predicted Forces - Sequence: {}, Soil: {}, $I_d$={:0.2f}".format(seq, input['metadata']['soil_type'], rd[0]))
    f_fig.set_size_inches(8, 6)
    return f_fig

def plot_FEE_params(input, output, seq, unknown_FEE_params, unknown_FEE_params_logvars, add_uncertainty, FEERanges):

    params = input['metadata']
    est_params = output['metadata']
    step = input['step'].detach().cpu()
    pred_step = output['pred_step'].detach().cpu()
    # Create figure with subplot for each parameter
    fee_params_to_plot = list(set(unknown_FEE_params).union(set(unknown_FEE_params_logvars)))
    fee_params_to_plot.sort() # Ensure consistent ordering of plots
    fig, axs = plt.subplots(len(fee_params_to_plot), 1, sharex=True)
    rd = input['metadata']['relative_density']
    assert torch.all(rd == rd[0]), "Relative density is not constant for sequence {}".format(seq)
    fig.suptitle('$\hat{\Theta}_u$'+':  Sequence: {}, Soil: {}, $I_d$={:0.2f}'.format(seq, input['metadata']['soil_type'], rd[0]))
    for i, param_name in enumerate(fee_params_to_plot):
        
        param = params[param_name]
        param = param.detach().cpu()
        axs[i].plot(pred_step, param, label='Psuedo-Truth', color='g')
        if param_name in unknown_FEE_params: # Only plot the estimated value if it is an unknown parameter
            est_val = est_params[param_name].detach().cpu()
            ylabel = param_name
            axs[i].plot(pred_step, est_val, label='Estimated', color='b')
        if add_uncertainty:
            if param_name not in unknown_FEE_params:
                # Need to use the true value of the parameter to center the uncertaity on
                est_val = params[param_name].detach().cpu()
                ylabel = param_name
            unc_param_name = param_name+'_logvar'
            # We have nullspace uncertainty too we want to plot
            if unc_param_name in est_params.keys() and unc_param_name+'_null' in est_params.keys(): # unc_param_name in unknown_FEE_params:
                val_std = logvar_to_std(est_params[unc_param_name+'_nn']).detach().cpu()
                color = 'b' # use same color if we are estimating uncertainty
                axs[i].fill_between(pred_step, est_val-val_std, est_val+val_std, alpha=0.5, color=color)

                # Also plot the nullspace uncertainty
                val_std_null = logvar_to_std(est_params[unc_param_name+'_null']).detach().cpu()
                color_null = 'k'
                # Color the remaining uncertainty with the null
                # axs[i].fill_between(pred_step, est_val-val_std, est_val-val_std-val_std_null, alpha=0.5, color=color_null)
                # axs[i].fill_between(pred_step, est_val+val_std, est_val+val_std+val_std_null, alpha=0.5, color=color_null)
                # Overlay the null uncertainty. The max is what is treated as the true uncertainty
                axs[i].fill_between(pred_step, est_val-val_std_null, est_val+val_std_null, alpha=0.5, color=color_null)

                # Fill in the remaining uncertainty with the nn uncertainty
                # axs[i].fill_between(pred_step, est_val-val_std_null, est_val-val_std_null-val_std, alpha=0.5, color=color)
                # axs[i].fill_between(pred_step, est_val+val_std_null, est_val+val_std_null+val_std, alpha=0.5, color=color)
            elif unc_param_name in est_params.keys(): #implied and unc_param_name not in unknown_FEE_params:
                val_std = logvar_to_std(est_params[unc_param_name]).detach().cpu()
                color = 'b'
                # 1 sigma confidence interval
                axs[i].fill_between(pred_step, est_val-val_std, est_val+val_std, alpha=0.5, color=color)
            else:
                val_std = logvar_to_std(params[unc_param_name]).detach().cpu()
                # use purple if we are not estimating uncertainty
                color = 'tab:purple'
                # 1 sigma confidence interval
                axs[i].fill_between(pred_step, est_val-val_std, est_val+val_std, alpha=0.5, color=color)


        axs[i].set_ylabel(latex_FEE_params[ylabel])
        axs[-1].set_xlabel('Step')
        # TODO: Could add clipping ranges as black lines on the plot
        # Set range of y axis using expected FEERanges
        range_buffer_factor = 0.1
        if param_name in FEERanges.keys():
            range = FEERanges[param_name]
            range = range.cpu().numpy()
            range_buffer = (range[1]-range[0])*range_buffer_factor
            range = [range[0]-range_buffer, range[1]+range_buffer]
            axs[i].set_ylim(range[0], range[1])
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

def compute_FEE_param_stats_unc(FEE_params_dict, vx_FEE_params_dict, soil_key, param_name):
    # Compute the prediction error and compare that to the predicted uncertainty
    # For a given relative density and soil type compute the prediction error.
    # Let the x axis be the prediction error and the y axis be the predicted standard deviation
    # Ideally this should be a line with a slope of 1 an intercept of 0
    # Fit a line to this data and compute the R^2 value

    # Assumes a 1d value to be added to the stats
    def concat_stats(stats_current, stats_to_add, stat_name):
        if type(stats_to_add) != torch.Tensor:
                stats_to_add = torch.tensor(stats_to_add)
        if stat_name not in stats_current.keys():
            stats_current[stat_name] = stats_to_add.unsqueeze(0)
        else:
            stats_current[stat_name] = torch.cat((stats_current[stat_name], stats_to_add.unsqueeze(0)), dim=0)
        return stats_current

    def compute_unc_stats(est_vals, vx_vals, est_std, param_stats, rd_str, plot_pts=True, ax=None, color=None):
        est_err = torch.abs(est_vals - vx_vals)
        est_err = est_err.unsqueeze(1)
        mean_error = torch.mean(est_err)
        param_stats = concat_stats(param_stats, mean_error, 'mean_error')
        if est_std is not None:
            mean_std = torch.mean(est_std)
            param_stats = concat_stats(param_stats, mean_std, 'mean_std')
            # Fit a line to the data
            # Compute the mean, intercept, R^2 value, and mean prediction error
            model = LinearRegression()
            model.fit(est_err, est_std)
            R2 = model.score(est_err, est_std)
            param_stats = concat_stats(param_stats, R2, 'R2')
            # Get slope and intercept
            slope = model.coef_[0]
            param_stats = concat_stats(param_stats, slope, 'slope')
            intercept = model.intercept_
            param_stats = concat_stats(param_stats, intercept, 'intercept')
            if ax is not None:
                if plot_pts:
                    ax.plot(est_err, est_std, 'o', label='I_d='+rd_str)
                    if color is None:
                        color = ax.lines[-1].get_color()
                # plot the line of best fit with the same color as the points
                ax.plot(est_err, model.predict(est_err), c=color)
        return param_stats

    param_stats = {}
    rd_stats = torch.tensor([])
    if param_name not in FEE_params_dict[soil_key].keys() or param_name not in vx_FEE_params_dict[soil_key].keys():
        raise ValueError("Parameter {} not found in FEE_params_dict[{}] or vx_FEE_params_dict[{}]".format(param_name, soil_key, soil_key))
    # Create a plot of the prediction error vs the predicted uncertainty
    has_std = param_name + '_logvar' in FEE_params_dict[soil_key].keys()
    if has_std:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    else:
        fig = None
        ax = None

    Est_Vals = torch.tensor([])
    Est_Std = None
    Vx_Vals = torch.tensor([])
    for rd in FEE_params_dict[soil_key]['relative_density']: # In here somewhere resume for plotting partial stds...
        rd_key = 'relative_density_{:0.2f}'.format(rd.item())
        rd_stats = torch.cat((rd_stats, rd.unsqueeze(0)), dim=0)
        est_vals = FEE_params_dict[soil_key][param_name][rd_key]
        Est_Vals = torch.cat((Est_Vals, est_vals), dim=0)
        vx_vals = vx_FEE_params_dict[soil_key][param_name][rd_key]
        Vx_Vals = torch.cat((Vx_Vals, vx_vals), dim=0)
        if has_std:
            est_std = torch.sqrt(FEE_params_dict[soil_key][param_name + '_logvar'][rd_key].exp())
            if Est_Std is None:
                Est_Std = est_std
            else:
                Est_Std = torch.cat((Est_Std, est_std), dim=0)
        else:
            est_std = None
        param_stats = compute_unc_stats(est_vals, vx_vals, est_std, param_stats, rd_str='{:0.2f}'.format(rd.item()), plot_pts=True, ax=ax)

    param_stats = compute_unc_stats(Est_Vals, Vx_Vals, Est_Std, param_stats, rd_str='All', plot_pts=False, ax=ax, color='k')
    rd = torch.tensor([-1.0])
    rd_stats = torch.cat((rd_stats, rd), dim=0)
    
    if has_std:
        ax.set_xlabel('Prediction Error')
        ax.set_ylabel('Predicted Uncertainty')
        ax.legend()
        fig.suptitle('{} Prediction Error vs Predicted Uncertainty for {}'.format(param_name, soil_key))
        # Plot 1:1 line for reference in dashed black
        ax.plot(ax.get_xlim(), ax.get_xlim(), 'k--')
    
    return param_stats, rd_stats, fig

def gen_FEE_param_accuracy_tables(est_FEE_params_dict, vx_FEE_params_dict, FEERanges):
    
    # Then produce a table with the mean, intercept, R^2 value, and mean prediction error for each parameter at a given relative density
    # Produce a table for each soil type
    
    # Compute the prediction error and compare that to the predicted uncertainty
    Figs = []
    Tables = []
    for soil_key in est_FEE_params_dict.keys():
        param_names = list(est_FEE_params_dict[soil_key].keys())
        del param_names[param_names.index('relative_density')]
        del param_names[param_names.index('end2endx')]
        del param_names[param_names.index('end2endz')]
        # del param_names[param_names.index('beta')]
        # Remove all param names that have logvar in the name as well
        param_names = [param_name for param_name in param_names if not re.search(r'_logvar', param_name)]
        for param_name in param_names:
            param_stats, rd_stats, figs = compute_FEE_param_stats_unc(est_FEE_params_dict, vx_FEE_params_dict, soil_key, param_name)
            Figs.append(figs)
            # Now make a table with the stats
            df = pd.DataFrame()
            # df_title = 'FEE Parameter Accuracy Table'
            # df = df.append([pd.DataFrame([df_title])])
            data = []
            for i, rd in enumerate(rd_stats):
                if 'R2' in param_stats.keys():
                    data.append({'Relative Density': rd.item(), 'Mean Error': param_stats['mean_error'][i].item(), 'Mean Std. Dev.': param_stats['mean_std'][i].item(), 'R2': param_stats['R2'][i].item(), 'Slope': param_stats['slope'][i].item(), 'Intercept': param_stats['intercept'][i].item()})
                else:
                    data.append({'Relative Density': rd.item(), 'Mean Error': param_stats['mean_error'][i].item()})
            df = pd.concat([df, pd.DataFrame(data)])

            # Add title row
            title = '{} Accuracy Table for {}'.format(param_name, soil_key)
            Tables.append([title, df])
            print(title)
            print(df)
        
    return Tables, Figs


def plot_avg_FEE_param_preds(est_FEE_params_dict, vx_FEE_params_dict, FEERanges):
    # Make some plot showing the each of the FEE Params vs the relative density
    figs = {}
    for soil_key in est_FEE_params_dict.keys():
        param_names = list(est_FEE_params_dict[soil_key].keys())
        del param_names[param_names.index('relative_density')]
        # Remove all param names that have logvar in the name as well
        param_names = [param_name for param_name in param_names if not re.search(r'_logvar', param_name)]
        fig, axs = plt.subplots(len(param_names), 1)
        if len(param_names) == 1:
            axs = [axs]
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
            # est_pl_handles.append(est_pl)
            # We don't have an actual ground truth beta or end2end
            if param_name not in  ['beta', 'end2endx', 'end2endz']:
                axs[i].errorbar(rd_stats, vx_vals_stats['mean'], yerr=vx_vals_stats['std'], fmt='o', c='g', label='$\Theta_u$')
                # vx_pl = axs[i].scatter(rds, vx_vals, c='g', label='Vortex')
                # vx_pl_handles.append(vx_pl)
            fontsize = 10
            axs[i].set_ylabel(ylabel, fontsize=fontsize)
            axs[i].tick_params(axis='y', which='major', labelsize=fontsize)
            if param_name == 'end2endx' or param_name == 'end2endz' or param_name == 'c':
                axs[i].set_yscale('linear')
                # axs[i].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
            if param_name not in ['end2endx', 'end2endz']:
                range_buffer_factor = 0.1
                range = FEERanges[param_name].cpu().numpy()
                range_buffer = (range[1]-range[0])*range_buffer_factor
                range = [range[0]-range_buffer, range[1]+range_buffer]
                axs[i].set_ylim(range[0], range[1])
        fig.suptitle("$\Theta_u$ vs. $\hat{\Theta}_u$ " +"for {}".format(soil_key))
        # axs[0].legend()
        axs[-1].tick_params(axis='both', which='major', labelsize=fontsize)
        axs[-1].set_xlabel('$I_d$ (%)', fontsize=fontsize)
            # l = ax1.legend([(est_pl_handles), (vx_pl_handles)], ['Estimated', 'Vortex'],handler_map={tuple: HandlerTuple(ndivide=None)})
        figs[soil_key] = fig
    
    return figs

def plot_avg_FEE_force_vs_rd(est_FEE_params_dict, vx_FEE_params_dict, d=0.1, Q=0.0, vx=1, vz=0, no_end2end=True):
    # Make some plot showing the predicted force vs the relative density for a fixed cut depth, and surcharge force
    fig, axs = plt.subplots(2, 1)
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k'] # Used for denoting soil type
    markers = ['o', 's', '^', 'v', '<', '>', 'D'] # Used for denoting method Force is derived from
    force_labels = ['$F^\mathrm{FEE}(\hat{\Theta}_\mathrm{avg})$', '$F^\mathrm{FEE}(\Theta)$']
    if not no_end2end:
        force_labels.append('$F^\mathrm{FEE}(\hat{\Theta}_\mathrm{avg}) + F^r_\mathrm{avg}$')
    linestyles = ['-', '--', '-.']
    soil_keys = list(est_FEE_params_dict.keys())
    for s, soil_key in enumerate(soil_keys):
        est_param_names = list(est_FEE_params_dict[soil_key].keys())
        vx_param_names = list(vx_FEE_params_dict[soil_key].keys())
        del est_param_names[est_param_names.index('relative_density')]
        # Remove any _logvars from the list of params
        est_param_names = [param_name for param_name in est_param_names if not re.search(r'_logvar', param_name)]
        del vx_param_names[vx_param_names.index('relative_density')]
        # Remove beta from the list of params as we want the FEE to find it using optimization of N_gamma
        if 'beta' in est_param_names:
            del est_param_names[est_param_names.index('beta')]
        if 'beta' in vx_param_names:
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
        est_F_comp_w_end2end = np.zeros((est_stats['relative_density'].shape[0],2))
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
                end2end_x = est_params['end2endx']
                end2end_z = est_params['end2endz']
                del est_params['end2endx']
                del est_params['end2endz']
            else:
                end2end_x = 0
                end2end_z = 0
            # del vx_params['end2end']
            # SHould have s_q from metadata now
            # TODO: Should really be clipping the params prior to providing to FEE to ensure valid forces
            # additionally clip angsum as it is derived from the parameters and wouldn't be clipped anyway
            est_F[i], est_beta, est_F_comp[i,0], est_F_comp[i,1] = FEE(**est_params, minimizer='accurate', print_ang_sum=False, clip_angsum=True)
            vx_F[i], vx_beta, vx_F_comp[i,0], vx_F_comp[i,1] = FEE(**vx_params, minimizer='accurate', print_ang_sum=False, clip_angsum=True)
            est_F_comp_w_end2end[i] = est_F_comp[i] + np.array([end2end_x, end2end_z])
        
        # Sort the results by relative density to nice line plot
        rds, inds = vx_stats['relative_density'].sort()
        vx_F = vx_F[inds]
        est_F = est_F[inds]
        vx_F_comp = vx_F_comp[inds]
        est_F_comp = est_F_comp[inds]
        est_F_comp_w_end2end = est_F_comp_w_end2end[inds]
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
        est_pl = axs[0].plot(rds, abs(est_F_comp[:,0])/f_x_max*100, marker=markers[0], c=colors[s], ls=linestyles[0]) #, label='{}'.format(soil_key)+'-$\hat{F}^\mathrm{FEE}$')
        vx_pl = axs[0].plot(rds, abs(vx_F_comp[:,0])/f_x_max*100, marker=markers[1], c=colors[s], ls=linestyles[1])#, label='{}'.format(soil_key)+'-$F^\mathrm{FEE}$')
        if not no_end2end:
            est_end2end_pl = axs[0].plot(rds, abs(est_F_comp_w_end2end[:,0])/f_x_max*100, marker=markers[0], c=colors[s], ls=linestyles[2])#soil_key+'-w/ $F^r$')
        axs[0].hlines(y=100, color='k', xmin=0, xmax=100, linewidth=2, linestyle='-')
        # Plot z component of force
        est_pl = axs[1].plot(rds, abs(est_F_comp)[:,1]/f_z_max*100, marker=markers[0], c=colors[s], ls=linestyles[0]) #, label='{}'.format(soil_key)+'-$\hat{F}^\mathrm{FEE}$')
        vx_pl = axs[1].plot(rds, abs(vx_F_comp[:,1])/f_z_max*100, marker=markers[1], c=colors[s], ls=linestyles[1])#, label='{}'.format(soil_key)+'-$F^\mathrm{FEE}$')
        if not no_end2end:
            est_end2end_pl = axs[1].plot(rds, abs(est_F_comp_w_end2end[:,1])/f_z_max*100, marker=markers[2], c=colors[s], ls=linestyles[2])#, label=soil_key+'-w/ $F^r$')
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
    legend_helper_func = lambda m,c,l: plt.plot([],[],marker=m, color=c, ls=l)[0]
    soil_handles = [legend_helper_func("s", colors[s], 'none') for s in range(len(soil_keys))]
    force_handles = [legend_helper_func(markers[f_i], "k", linestyles[f_i]) for f_i in range(len(force_labels))]
    soil_legend = axs[0].legend(handles=soil_handles, labels=soil_keys, handletextpad=0,loc='upper left',fontsize=fontsize-4)
    axs[0].add_artist(soil_legend)
    force_legend = axs[0].legend(handles=force_handles, labels=force_labels, handletextpad=0,loc='lower left',fontsize=fontsize-4)
    axs[0].add_artist(force_legend)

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

def plot_FEE_force_error_avgs_vs_rd(est_Forces_dict, vx_Forces_dict, no_end2end=True):
    # Make some plot showing the predicted force errors
    # Averaging over forces not over parameters
    fig, axs = plt.subplots(2, 1)
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k'] # Used for denoting soil type
    markers = ['o', 's', '^', 'v', '<', '>', 'D'] # Used for denoting method Force is derived from
    linestyles = ['-', '--', '-.']
    # Warning: This order is hardcoded here
    supported_est_force_keys = ['cuttingForce_FEE', 'cuttingForce']
    supported_vx_force_keys = ['cuttingForce', 'cuttingForce_FEE_beta_from_phi']
    # [est_cuttingForce err, est cuttingForce_FEE err, vx cuttingForce_FEE_beta_from_phi err]

    force_labels = ['$\left|F - F^\mathrm{FEE}(\hat{\Theta})\\right|_\mathrm{avg}$',
                    '$\left|F - F^\mathrm{FEE}(\Theta)\\right|_\mathrm{avg}$']
    if not no_end2end:
        force_labels = force_labels.append('$\left|F - (F^\mathrm{FEE}(\hat{\Theta})+F^\mathrm{r})\\right|_\mathrm{avg}$')
    
    soil_keys = list(est_Forces_dict.keys())
    est_force_keys = list(est_Forces_dict[soil_keys[0]].keys())
    del est_force_keys[est_force_keys.index('relative_density')]
    assert set(est_force_keys) == set(supported_est_force_keys), "Estimated Force keys are not as expected"
    # Set ordering to the expected ordering
    est_force_keys = copy.deepcopy(supported_est_force_keys)
    if no_end2end:
        # Remove the cuttingForce which includes the end2end forces
        del est_force_keys[est_force_keys.index('cuttingForce')]
    vx_force_keys = list(vx_Forces_dict[soil_keys[0]].keys())
    del vx_force_keys[vx_force_keys.index('relative_density')]
    assert vx_force_keys == supported_vx_force_keys, "Vortex Force keys are not as expected"
    del vx_force_keys[vx_force_keys.index('cuttingForce')] # remove the truth cutting force

    def compute_and_plot_F_err(truth_force, comp_force, soil_key, rds, s, f_i, axs):
        F_mae = np.zeros((rds.shape[0],2))
        for rd_i, rd in enumerate(rds):
            rd_key = 'relative_density_{:0.2f}'.format(rd.item())
            F_err = truth_force[rd_key] - comp_force[rd_key]
            F_mae[rd_i] = torch.mean(torch.abs(F_err), dim=0)
        F_pl = axs[0].plot(rds, abs(F_mae[:,0])/f_x_max*100, marker=markers[f_i], ls=linestyles[f_i], c=colors[s])
        # Plot z component of force
        F_pl = axs[1].plot(rds, abs(F_mae)[:,1]/f_z_max*100, marker=markers[f_i], ls=linestyles[f_i], c=colors[s])
        return F_mae, F_pl

    for s, soil_key in enumerate(soil_keys):
        rds = est_Forces_dict[soil_key]['relative_density']
        truth_force = vx_Forces_dict[soil_key]['cuttingForce']
        # WARNING: The order these loops run in is hardcoded above to ensure the labels are correct
        for f_ie, force_key in enumerate(est_force_keys):
            comp_force = est_Forces_dict[soil_key][force_key]
            _, _ = compute_and_plot_F_err(truth_force, comp_force, soil_key, rds, s, f_ie, axs)
        rds = vx_Forces_dict[soil_key]['relative_density']
        for f_iv, force_key in enumerate(vx_force_keys):
            comp_force = vx_Forces_dict[soil_key][force_key]
            _, _ = compute_and_plot_F_err(truth_force, comp_force, soil_key, rds, s, (f_ie+1)+f_iv, axs)

    # Draw 100% line
    axs[0].hlines(y=100, color='k', xmin=0, xmax=100, linewidth=2, linestyle='-')
    axs[1].hlines(y=100, color='k', xmin=0, xmax=100, linewidth=2, linestyle='-')
    # set figure size
    fontsize = 16
    fig.set_size_inches(16, 9)
    axs[1].set_xlabel('$I_d$ (%)',fontsize = fontsize)
    # axs[0].set_ylabel('$\left|\hat{F}^\mathrm{FEE}\\right|$ (% of max)', fontsize=fontsize)
    # axs[0].set_yscale('function', functions=(sqrt_forward, sqrt_inverse))
    axs[0].set_ylabel('$\left|F_x - \hat{F}_x\\right|$ (% of max)', fontsize=fontsize)
    # axs[0].set_yscale('function', functions=(sqrt_forward, sqrt_inverse)) # TODO: possibly change this
    axs[1].set_ylabel('$\left|F_x - \hat{F}_x\\right|$ (% of max)', fontsize=fontsize)
    # axs[1].set_yscale('function', functions=(sqrt_forward, sqrt_inverse))
    fig.suptitle('Force Prediction Error vs. $I_d$', fontsize=fontsize+6)
    axs[0].tick_params(axis='both', which='major', labelsize=fontsize)
    axs[1].tick_params(axis='both', which='major', labelsize=fontsize)
    # axs[2].tick_params(axis='both', which='major', labelsize=fontsize)
    legend_helper_func = lambda m,c,l: plt.plot([],[],marker=m, color=c, ls=l)[0]
    soil_handles = [legend_helper_func("s", colors[s], 'none') for s in range(len(soil_keys))]
    force_handles = [legend_helper_func(markers[f_i], "k", linestyles[f_i]) for f_i in range(len(force_labels))]
    soil_legend = axs[0].legend(handles=soil_handles, labels=soil_keys, handletextpad=0,loc='upper left',fontsize=fontsize-4)
    axs[0].add_artist(soil_legend)
    force_legend = axs[0].legend(handles=force_handles, labels=force_labels, handletextpad=0,loc='lower left',fontsize=fontsize-4)
    axs[0].add_artist(force_legend)
    # Set Y axis range to value
    Fx_max = 60
    Fz_max = 40
    F_min = -5
    axs[0].set_ylim(F_min, Fx_max)
    axs[1].set_ylim(F_min, Fz_max)

    return fig

def generate_plots(pl_module, log_data, seqs):
    force_figs = {}
    fee_figs = {} # Will be empty of fee is not enabled
    for seq in seqs:
        # renormalize the data
        if torch.all(log_data['input'][seq]['metadata']['normalized']):
            input = pl_module.inverse_data_transform(log_data['input'][seq])
        else:
            input = log_data['input'][seq]
        if torch.all(log_data['output'][seq]['metadata']['normalized']):
            output = pl_module.inverse_normalize_transform(log_data['output'][seq])
        else:
            output = log_data['output'][seq]
        
        fig = plot_prediction(input, output, seq)
        force_figs[seq] = fig
        # ...log a Matplotlib Figure showing the model's predictions on a
        # random mini-batch
        if pl_module.hparams['physics_infused']:
            plot_ranges =  copy.deepcopy(dz.FEERanges)
            # Change range for c to handle large values for non-fee datasets
            if pl_module.hparams['dataset_shorthand'] != 'Vortex-FEE':
                plot_ranges['c'][1] = 20000.0
            fig = plot_FEE_params(input, output, seq, pl_module.hparams['unknown_FEE_params'], pl_module.hparams['unknown_FEE_params_logvars'], pl_module.hparams['add_uncertainty'], plot_ranges)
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
        self.FEERanges = transforms[8]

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
        train_data = DozerSoilDataset(train, sample_len=self.hparams['sample_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        n_train_vis_seq = min(n_vis_seq, len(train))
        train_vis = train[self.rnd_vis_seq_gen.sample(range(len(train)), n_train_vis_seq)]
        train_vis_data = DozerSoilDataset(train_vis, sample_len=self.hparams['sample_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        val_data = DozerSoilDataset(val, sample_len=self.hparams['sample_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        n_val_vis_seq = min(n_vis_seq, len(test))
        test_vis = test[self.rnd_vis_seq_gen.sample(range(len(test)), n_val_vis_seq)]
        test_vis_data = DozerSoilDataset(test_vis, sample_len=self.hparams['sample_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        test_data = DozerSoilDataset(test, sample_len=self.hparams['sample_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        n_test_vis_seq = min(n_vis_seq, len(val))
        val_vis = val[self.rnd_vis_seq_gen.sample(range(len(val)), n_test_vis_seq)]
        val_vis_data = DozerSoilDataset(val_vis, sample_len=self.hparams['sample_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        full_data = DozerSoilDataset(full_data, sample_len=self.hparams['sample_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        return train_data, val_data, test_data, full_data, train_vis_data, val_vis_data, test_vis_data
    
    def _build_transforms(self, data):
        # Create temporary datasets and dataloders to compute the mean and std of the data
        metadata_FEE_param_names = get_metadata_FEE_param_names()
        FEEClipBounds, FEERegBounds, FEERanges = build_FEELimits(metadata_FEE_param_names)
        # Should maybe consider not filtering velocity here if using it for std calcs... but not worrying about for now
        metadata_transform = TransformMetadata(metadata_FEE_param_names, correct_friction_angles=self.hparams.get("correct_friction_angles", False), pred_len=self.hparams["pred_len"], vel_filter_window=self.hparams.get("vel_filter_window", 5), s_q_default=self.hparams.get("s_q_default", 0.5))
        corrDataset = CorrectDataset(remove_gravity=self.hparams.get("remove_gravity", False)) # should not be inverted later
        data_transform = transforms.Compose([corrDataset, MakePositionRelative()]) 
        train_data_unnorm = DozerSoilDataset(data, sample_len=self.hparams['sample_len'], metadata_transform=metadata_transform, data_transform=data_transform)
        train_dataloader = DataLoader(train_data_unnorm, batch_size=self.hparams.get("batch_size", 100))
        std, mean = batch_std_mean(train_dataloader, metadata_FEE_param_names)
        # If we are estimating the uncertainty of the FEE parameters then we need to build the metadata transform with the variances
        # This doesn't affect the normalization of the input data (it may affect normalization of the metadata, but assuming range is used this should be fine)
        ranges = FEERanges
        if self.hparams.get("add_uncertainty", False):
            FEE_Metadata_std = build_FEE_Metadata_std(FEERanges, metadata_FEE_param_names)
            metadata_transform = TransformMetadataWithVariances(metadata_FEE_param_names, FEE_Metadata_std, correct_friction_angles=self.hparams.get("correct_friction_angles", False), pred_len=self.hparams["pred_len"], vel_filter_window=self.hparams.get("vel_filter_window", 5), s_q_default=self.hparams.get("s_q_default", 0.5))
            force_covar_ranges = build_force_covar_ranges(std, physics_infused=self.hparams.get("physics_infused", False))
            ranges = {**ranges, **force_covar_ranges}
        # Add in the end2end parameter normalizations if we are using them
        if self.hparams.get("add_end2end", False):
            std, mean, end2end_covar_ranges = build_end2end_norms(std, mean, add_end2end_uncertainty=self.hparams.get("add_end2end_uncertainty", False))
            ranges = {**ranges, **end2end_covar_ranges}
        same_norm_keys_dict = build_same_norm_keys_dict()

        # Now build the transforms
        normalize_transform = NormalizeDozerSoil(mean, std, ranges, get_metadata_FEE_param_names(), self.hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict)
        inverse_normalize_transform = InverseNormalize(mean, std, ranges, self.hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict)
        data_transform = transforms.Compose([corrDataset, MakePositionRelative(), normalize_transform])
        inverse_data_transform = transforms.Compose([inverse_normalize_transform, MakePositionAbsolute()])
        return metadata_transform, metadata_FEE_param_names, data_transform, inverse_data_transform, normalize_transform, inverse_normalize_transform, FEEClipBounds, FEERegBounds, ranges
    
    def _build_loss(self):
        # TODO: Determine if we want more metrics if they should be separate classes or added to this class
        return CuttingForceLoss(self.hparams['physics_infused'], self.hparams['add_end2end'], self.hparams['add_uncertainty'],
                                self.normalize_transform, self.inverse_data_transform, self.FEERegBounds, get_metadata_FEE_param_names(),
                                self.hparams["unknown_FEE_params"], self.hparams['residual_FEE_params'], self.hparams['unknown_FEE_params_logvars'], self.hparams["loss_type"], self.hparams["loss_weights"],
                                self.hparams["pred_len"])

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
        monitor_name = "{" + monitor + ":0.2f}"
        if self.hparams["physics_infused"]:
            phys_inf = "phys_inf"
        else:
            phys_inf = "no_phys_inf"
        dataset_shorthand = self.hparams["dataset_shorthand"]
        filename = f"{dataset_shorthand}-{phys_inf}-epoch-{{epoch:02d}}-{monitor_str}-{monitor_name}"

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
            filename=filename,
            auto_insert_metric_name=False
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
                        self.hparams['t_reduction'], self.hparams['pred_len'], self.hparams['d_model'], self.hparams['num_heads'],
                        self.hparams['num_layers'], self.hparams['dim_feedforward'],
                        dropout=self.hparams['dropout'], pos_encoding=self.hparams['pos_encoding'],
                        activation=self.hparams['activation'], norm=self.hparams['normalization_layer'],
                        freeze=self.hparams['freeze'], physics_infused=self.hparams['physics_infused'], 
                        metadata_FEE_param_names=metadata_FEE_param_names, unknown_FEE_params=self.hparams['unknown_FEE_params'],
                        residual_FEE_params=self.hparams['residual_FEE_params'], unknown_FEE_params_logvars=self.hparams['unknown_FEE_params_logvars'],
                        NormalizeTransform=self.normalize_transform, InvNormalizeTransform=self.inverse_normalize_transform,
                        FEE_bounds=self.FEEClipBounds, add_end2end=self.hparams['add_end2end'], add_uncertainty=self.hparams['add_uncertainty'],
                        add_end2end_uncertainty=self.hparams['add_end2end_uncertainty'], beta_from_phi=self.hparams['beta_from_phi'])

def find_best_epoch(ckpt_folder):
    """
    Find the highest epoch in the Test Tube file structure.
    :param ckpt_folder: dir where the checpoints are being saved.
    :return: Integer of the highest epoch reached by the checkpoints.
    """
    # First check of the folder exists
    if not os.path.exists(ckpt_folder):
        warnings.warn("Checkpoint folder does not exist. Returning last.ckpt")
        return 'last.ckpt'
    ckpt_files = os.listdir(ckpt_folder)  # list of strings
    # Files should have following format:
    #
    # e.g Vortex-FEE-phys_inf-epoch-00-Train-Loss-N_mag_mean-12501.01.ckpt
    # which is generated using the following format:
    # f"{dataset_shorthand}-{phys_inf}-epoch-{epoch_name}-{monitor_str}-{monitor_name}"
    # Extract the Train-Loss-N_mag_mean- value from the string
    pattern = r".*-(\d+\.\d+)\.ckpt"
    best_loss = None
    best_loss_file = None
    for filename in ckpt_files:
        match = re.search(pattern, filename)
        if match:
            if best_loss is None or float(match.group(1)) < best_loss:
                best_loss = float(match.group(1))
                best_loss_file = filename
    if best_loss_file is None:
        if 'last.ckpt' in ckpt_files:
            return 'last.ckpt'
        raise ValueError("No checkpoint files found in {}".format(ckpt_folder))
    elif best_loss == 0:
        warnings.warn("All checkpoints have loss of 0. Returning last checkpoint")
        return 'last.ckpt'
    return best_loss_file

def logpath_helper(phys_inf, dataset_shorthand, version, checkpoint_type='last'):
    if phys_inf:
        phys_inf = "phys_inf"
    else:
        phys_inf = "no_phys_inf"
    log_dir = f'./lightning_logs/{dataset_shorthand}-{phys_inf}/lightning_logs/version_{version}'
    checkpoint_dir = os.path.join(log_dir, 'checkpoints')
    if checkpoint_type == 'last':
        checkpoint_name = 'last.ckpt'
    elif checkpoint_type == 'best':
        checkpoint_name = find_best_epoch(checkpoint_dir)
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    return log_dir, checkpoint_path



def dataset_helper(dataset_shorthand):
    if dataset_shorthand == 'Vortex-default':
        data_dir = './data/record_dataset0'
        correct_friction_angles =  True
        remove_gravity =  True
        s_q_default = 0.5
    elif dataset_shorthand == 'Vortex-default-thin':
        data_dir = './data/record_dataset1-Vortex-default-thin-blade'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = 0.5
    elif dataset_shorthand == 'Vortex-FEE':
        data_dir = './data/record_dataset2-FEE_compatible-Qfix'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = 1.0 # although it shuoldn't matter because Q is zero
    elif dataset_shorthand == 'FEE-FY24':
        data_dir = './data/record_FY24_FEE_Dataset'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = None # Should come from metadata
    else:
        raise ValueError('Invalid dataset shorthand')
        data_dir = './data/record_' + dataset_shorthand
        s_q_default = None # Should come from metadata
        correct_friction_angles = False
        remove_gravity = False
    return data_dir, correct_friction_angles, remove_gravity, s_q_default

if __name__ == '__main__':
    # TODO: Load this from file
    dataset_shorthand = 'Vortex-FEE'
    # dataset_shorthand = 'Vortex-default'
    # dataset_shorthand = 'Vortex-default-thin'
    # dataset_shorthand = 'FEE-FY24'
    data_dir, correct_friction_angles, remove_gravity, s_q_default = dataset_helper(dataset_shorthand)
    loss_weights = {'fee_param_range_reg_invalidate': 10.0,
                    'fee_param_range_reg': 1.0,
                    'fee_param_logvar_range_reg': 0.1,
                    'd_res_mse_reg': 0.1, # possibly revert to 0.05
                    'beta_res_mse_reg': 0.05, # comment in our out to disable these res reg terms
                    'N_gamma_beta_mae_reg': 1.0, # Not Used
                    'dN_gamma_beta_mae_reg': 0.2,
                    'N_c_mae_reg': 0.1, # Not Used
                    # 'end2end_mae_reg': 0.1, # used for nll loss
                    'end2end_mae_reg': 0.03, # used for mae loss or mae-nll loss
                    'end2endxz_mae_reg': [1.0, 0.2],
                    'F_mag_mae_loss': 1.0,
                    'Fxz_mae_loss': [1.0, 0.5],
                    'F_mag_mse_loss': 1.0, # Not Used
                    'Fxz_mse_loss': [1.0, 0.1], # Not Used
                    'F_mag_nll_loss': 0.5, # Will need tuned
                    'Fxz_nll_loss': [1.0, 1.0], # Will need tuned
                    'Sigma_F_fee_contrib_mae_reg': 0.1,
                    'Sigma_F_fee_contribxz_mae_reg': [[1.0, 0.25], [0.25, 0.5]] # May want to change this (even weight for xx, zz, xz) (0.5 for xz and zx due to averaging)
                    }

    hparams = hparams = {
        # Required hparams
        # Data Parameters
        "data_dir": data_dir,
        'correct_friction_angles': correct_friction_angles,
        's_q_default': s_q_default,
        'vel_filter_window': 5,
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
        "early_stop_patience": 200, # TODO: Could be smaller for default dataset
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
        'pred_len': 30,
        'physics_infused': True, # Enable physics infused model
        'add_end2end': True, # Add end2end/residual force
        'add_uncertainty': True, # Enable uncertainty for FEE params
        'add_end2end_uncertainty': False, # Independently enable uncertainty for end2end/residual force
        'unknown_FEE_params': ['c', 'phi', 'delta', 'd', 'beta'],
        'beta_from_phi': True, # If true then beta will be estimated from phi using pi/4-.5*phi
        'residual_FEE_params': ['d', 'beta'], # Designates an parameter in unknown_FEE_params to be computed as a residual from the known parameters
        'unknown_FEE_params_logvars': ['c', 'phi', 'delta','vz'], # not trying w or s_q
        'loss_weights': loss_weights,
        'loss_type': 'mae-nll', # 'mae' or 'mse' or 'nll' or 'mae-nll'
        'notes' : [ "v53 FEE - Running for 100 instead of 50.(not used for RD24)",
                    "v7 FEE-FY24 - Running with same config as v56 of default-thin for RD24 plots.",
                    "v52 FEE - Running with same config as v56 of default-thin for RD24 plots. (USED FOR RD24)",
                    "v57 default-thin - trying with centering nll around FEE force. want to see if we can better incoroporate end2end force into the uncertainties. (USED FOR RD24)",
                    "v56 default-thin - try with lowered d_res_mse_reg (not a big difference other than more valid seqs)", 
                    "v55 default-thin - trying with changes to beta_res_mse_reg.,"
                    "v51 FEE - (best force)re-enabling beta_res, but with beta_res_mse_reg=0.05, and beta_from_phi=True. hoping to compromise between 49 and 50 to get low force error and better param est across all params avoiding tradeoff between clay and other soils.",
                    "v50 FEE - trying without beta_res, but with beta_from_phi",
                    "v49 FEE - (best overall params) Testing on FEE dataset with beta from phi changes and increased d_res_mse weight.",
                    "v54 default-thin - debugging with beta_from_phi enabled",
                    "v47-53 default-thin - debugging changes to residual fee params now",
                    "v46 default-thin - adding back in diff_d, still pgt beta from phi, upped diff_d_mse_reg to 0.2 from 0.05",
                    "v45 default-thin - Think that bug in 43 uncovered that if diff_d is very small that when beta is provided from ground truth phi, the model ests. phi much better. Disabling diff_d for test. - helped a bit, but still same mag loss ish. much better phi est for sand and gravel though. should consider increasing diff_d_mse. better perf must be due to large nll loss forcing network out of local min.",
                    "v44 default-thin - fixing bug in combining uncertainties that made last force unc use only pre-computed small fixed values",
                    "v43 default-thin - testing with beta derived from pseudo-ground truth phi. Hoping to see phi be more corect if beta computed via pi/4-.5*phi",
                    "v42 default-thin - testing with beta from phi but changed clipping to be larger range",
                    "v41 default-thin - testing with beta from phi",
                    "v6 FEE-FY24 - Trying now with NLL centered on combined force. null_scale=1",
                    "v5 FEE-FY24 - Testing on FY24 dataset now. with NLL centered on FEE force and null_scale=1",
                    "v48 FEE - Centering mean of nll loss on combined forc. running with null_scale=-1",
                    "v47 fee - running again bc interrupted",
                    "v46 FEE - Testing this config on FEE dataset to see how unc est works and make sure param est still works",
                    "v40 default-thin - Pretty happy with v39. Now trying with FEE force centered NLL loss to see if we can accomodate the residual forces into the uncertainties without making the correlations worse.",
                    "v39 default-thin - retraining without clipping logvars. Only clip at the end when we are trying to perform the correlation... individual parameter plots will not be clipped currently. Should be very similar to 32",
                    "v38 default-thin - changed scaling back to uniform. changed clipping bounds to 1 std at max error though.",
                    "v37 default-thin - changed logvar scaling again so that values correspond with 1 std at max error. removed clipping from null bc it should already be limited through inv norm of null_std"
                    "v36 default-thin - Changed logvar scaling which will affect the null vector. Also trying out clipping of logvars to keep them from being too big or too small. Want to see the effect on the correlation.",
                    "v35 default-thin - That didn't work so it is reverted. Running again still without diff_d. to establish a new baseline. - stopping early because equivalent to 32",
                    "v34 default-thin - Testing out adding null unc into propogated unc to encourage system to move to area of parameter space that is more estimatable.",
                    "v33 default-thin - try adding diff_d unc back in. to see if that has an effect, but removing it from null unc.-Not a big effect, but maybe made phi a bit worse, delta a bit better?",
                    "v32 default-thin - removing beta and diff_d unc ests. to improve unc vs error correlation. leaving vz..- definitely better than 31 for phi and delta unc corr",
                    "v31 default-thin - removing all of the unc est params for corresponding fee params that aren't being est. except for vz. Idea is that is a noisy signal that significantly affects the direction of the frictional forces. Maybe it can account for some of the phi noise without diluting the measurements",
                    "v30 default-thin - moving back to combined force for nll mean (see notes in word doc). running with null_scale=1 and max std. Adding a bunch of params for unc est",
                    "v29 default-thin - Using FEE force only in mae-nll to capture residual force uncer. Adding back in beta to see if it helps with decreasing delta unc or with phi a bit. setting null_scale to 2 (should probably change logvar ranges instead)",
                    "v28 default-thin - Running to compare against run 27 same except change mean of mae-nll to use fee force only. Want to see how use of combined force vs fee force in nll loss affects parameters. ",
                    "v27 default-thin - trying modification of mae-nll to use combined force again. hope is that this will result in uncertainties that correlate better with error.-- Pretty good phi correlation with null=1",
                    "v26 default-thin - turing null weight to 0 (not disabling) and only estimating unc of params we want to track"
                    "v25 default-thin - try again with new tensorboard session.",
                    "v24 default-thin - only compute nullspace unc for estimated fee params with est uncertainties. also increase null_weight to 10 to better visualize separation in scatter plot",
                    "v23 default-thin - increasing z nll weight from 0.5 to 1.0. hoep is that this will better accomodate large residual forces in z by increasing uncertainties appropriately.",
                    "v22 default-thin - Adding in rho and alpha for unc. Trying to get other uncertaintites to behave better.",
                    "v21 default-thin - testing on default now to see if inclusin of surchage makes it more estimable. - FIXED abs bug in null unc",
                    "v0 default-old - mistake - testing on default now to see if inclusin of surchage makes it more estimable.",
                    "v45 FEE - Estimating more terms in logvars (beta this time) with idea being that uncertainty in phi will be lower in cases where unc is really coming from the other params.",
                    "v44 FEE - chagned null std mag to 1",
                    "v43 FEE - debugging nullspace inflation of variances",
                    "v20 default - adding delta unc est back in. Hope is that this reduces extraneous noise in phi and c unc est.",
                    "v19 default - adding in diff_d unc estimation",
                    "v18 default - testing on default now without delta and logvar reg losses",
                    "v42 FEE - trying removing delta from unc est to force other params to absorb more of the uncertainty.",
                    "v41 FEE - Also disabling logvar param range regularization.",
                    "v40 FEE - Trying to improve unc est. sigma_fee_contributions. phi hitting min logvar",
                    "v39 FEE - testing with fee dataset now. wanting to test out new uncertainty plotting but need to retrain because of sq",
                    "v17 default - decreasing diff_d mse weight and increasing diff_d range back to what it was",
                    "v16 default - increasing z component of mae loss to  get better tracking of z force",
                    "v15 default - trying now on default with mae-nll"
                    "v4 FY24-FEE - decreasing end2end loss weight to be what it was for mae loss",
                   "v3 FY24-FEE - back to standard parms. changed to mae-nll loss to improve uncertainty est. compare to v1",
                   "v2 FY24-FEE - adding Q. I haven't tried this before.",
                   "v1 FY24-FEE - removing gamma. - Didn't actually improve phi est at all so we can put it back if we want.",
                   "v0 FY24-FEE - first test with new fee dataset",
                   "v15 - Changing ranges for rho (not clipping just scaling)",
                   "v14 - Adding alpha",
                   "v13 - Adding rho.",
                   "v12 debugggin vel filtering and addition of s_q",
                   "v11 default - adding reg limits on gamma",
                   "v10 default - trying with gamma",
                   "v38 fee - adding gamma",
                   "v37 fee - trying on fee dataset now",
                   "v9 default - decreasing diff_d range and increase diff_d mse weight",
                   "v8 default - removing diff_d from unknown FEE params",
                   "v7 default - increasing end2end loss weight to 0.1. Trying to get end2end to be much smaller",
                   "v6 default - adding end2end.",
                   "v5 default - changed some reg limits for delta and phi and c.",
                   "V4 default - testing with current config tuned for fee dataset",
                   "v36 FEE - adding back diff_d but no unc est",
                   "v35 FEE - adding delta unc est back in.",
                   "v34 FEE - adding back in beta, but disabling beta unc est. ",
                   "v33 fee - removing delta from unc est.to try and get phi and c unc to be larger given delta is more easily estimable from the fx vs fz -could train for longer to see what happens",
                   "v32 fEE - changed z  and xz weight for fee contrib",
                   "v31 FEE - fixing beta and diff_d=0",
                   "v30 FEE - Trying with everything est. again. adding back Sigma_F_fee_contrib reg",
                   "v29 FEE - Trying with fixed beta, but including phi and c",
                   "v28 fee - pulling delta",
                   "v27 FEE - Testing with c and beta and phi  and delta again with beta_det fix",
                   "v26 - testing with beta =.3",
                   "v25 fEE - Trying with beta_det for force. Idea is beta should only change with dngamma...",
                   "v24 fEE - It can est phi when that is all that is being est with a fixed beta, but does poorly for clay. Adding back in beta. "
                   "v23 FEE - Trying with just phi to see if it is even possible to get correctly on its own",
                   "v22 FEE - trying with even smaller beta .15",
                   "v21 FEE - Trying without beta est. and setting val to .25. increasing z weight to .5.",
                   "v20 FEE - asdsume delta is known and see if both c and phi can be estimated in that case that we are not caring as much about z force",
                   "v19 FEE - Trying adding xz loss to nll and lowering z weight. forgot to add c back in",
                   "v18 FEE - Trying adding xz loss to nll and lowering z weight",
                   "v17 FEE - See what happens if we know c but not phi. Trying to see if this would allow better phi est.",
                   "v16 FEE - Increasing the pred_len to see if this helps with param identification",
                   "v15 FEE - Trying disabling diff_d est and adding d logvar est",
                   "v14 FEE - Moving dN_gamma_beta_mae_reg back to 0.2.",
                   "v13 FEE - Additionally making logvar reg weight much smaller.",
                   "v12 FEE - Disabling contribution uncertainty regularization to try logvar range reg only.",
                   "v11 FEE - Debugging adding logvar range regularization",
                   "v10 FEE - Removing beta from uncertainty estimation",
                   "v9 FEE - Debugging adding logvar regularization to the loss",
                   "v8 FEE - Increasing dN_gamma_beta_mae_reg to 0.4. end plot still broken",
                   "v7 FEE - Debugging changes to multi-step prediction",
                   "v3 default - enabling en2end.",
                   "v2 default - testing with different dataset and the losss changes",
                   "v6 FEE - Testing with new plot scaling, changes to phi and c ranges",
                   "v5 FEE - Changed loss limit on NLL to 10 down from 100.",
                   "v4 FEE - Accounting for validaiton/invalidation better. added back in diff_d_mse. "
                   "v3 FEE - New version. est diff_d unc, added grad clipping",
                   "v2 FEE - Old version 92, no end2end with unc.",
                   "v1 FEE - Old version 49 end2end, no uncertainty"]
    }

    # task = ['train', 'eval'] # ['train', 'test', 'eval']
    task = ['eval']
    # Config for loading a checkpoint. overrides hparams if not training.
    phys_inf_eval = True
    dataset_shorthand_eval = 'Vortex-FEE'; version_eval = 52; d_eval = 0.2
    # dataset_shorthand_eval = 'Vortex-default'
    # dataset_shorthand_eval = 'FEE-FY24'; version_eval = 7; d_eval = 0.1
    # dataset_shorthand_eval = 'Vortex-default-thin'; version_eval = 57; d_eval = 0.1
    # Only invalidate if our blade is above the ground
    # Angsum isn't technically a problem here because we are only looking at individual parameters and aggregating them
    # however if it is violated that means that that specific estimate would not produce valid forces if it were used in the FEE
    # if not clipped. However, we are clipping prior to providing to the FEE so we will leave it for now.
    param_invalidation_params = ['d']
    # Angsum is derived from the other params so it is the only param that will cause the FEE to produce invalid forces even after clipping.
    # But we now can clip angsum in the non network FEE function in the same way as is done in the network FEE function so we won't invalidate
    force_invalidation_params = []
    run_forces = True # speeds up eval if we don't care about the force graphs
    run_param_unc = True
    run_param_avgs = True
    run_rollouts = True
    data_dir_eval, _, _, _ = dataset_helper(dataset_shorthand_eval)
    log_dir, checkpoint_path = logpath_helper(phys_inf_eval, dataset_shorthand_eval, version_eval, checkpoint_type='best')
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
        if not (run_forces or run_param_avgs or run_param_unc or run_rollouts):
            raise ValueError("No evaluation tasks selected")
        if dz is None:
            # TODO: Consider loading best not last all of the time for evaluation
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
            if run_param_avgs or run_param_unc or run_forces:
                est_FEE_params_dict, vx_FEE_params_dict, est_Forces_dict, vx_Forces_dict = extract_FEE_vs_rd(dz, preds, dz.FEEClipBounds, param_invalidation_params=param_invalidation_params, force_invalidation_params=force_invalidation_params, run_forces=run_forces)

            if run_param_unc:
                param_unc_tables, param_unc_figs = gen_FEE_param_accuracy_tables(est_FEE_params_dict, vx_FEE_params_dict, dz.FEEClipBounds)
                # print all the tables in one file
                filepath = os.path.join(fig_dir, "param_unc_tables")
                with open(filepath+'.txt', 'w') as f:
                    for T in param_unc_tables:
                        title = T[0]
                        table = T[1]
                        f.write(title)
                        f.write("\n")
                        f.write(str(table))
                        f.write("\n\n")
                # Print all the figures, using the figure title as the file name
                for fig in param_unc_figs:
                    if fig == None:
                        continue
                    filepath = os.path.join(fig_dir, fig._suptitle.get_text())
                    filepath = filepath.replace(':', '--')
                    filepath = filepath.replace(' ', '_')
                    fig.savefig(filepath+'.png')
                    fig.savefig(filepath+'.svg')
            if run_forces:
                force_fig = plot_FEE_force_error_avgs_vs_rd(est_Forces_dict, vx_Forces_dict)
                # Save figure in log directory
                filepath = os.path.join(fig_dir, "Force_Errors")
                filepath = filepath.replace(':', '--')
                force_fig.savefig(filepath+'.png')
                force_fig.savefig(filepath+'.svg')
            if run_param_avgs:
                plot_ranges =  copy.deepcopy(dz.FEERanges)
                # Change range for c to handle large values for non-fee datasets
                if dz.hparams['dataset_shorthand'] != 'Vortex-FEE':
                    plot_ranges['c'][1] = 20000.0
                param_figs = plot_avg_FEE_param_preds(est_FEE_params_dict, vx_FEE_params_dict, plot_ranges)
                f_v_rd_fig = plot_avg_FEE_force_vs_rd(est_FEE_params_dict, vx_FEE_params_dict, d=d_eval, Q=0.0)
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
        
        if run_rollouts:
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