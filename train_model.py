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
from import_dataset import create_splits, unchunk_data, extract_FEE_vs_rd, logvar_to_std,  batch_std_mean_rng, build_FEELimits, \
                                        build_FEE_Metadata_std, build_end2end_norms, build_force_covar_ranges, build_same_norm_keys_dict, \
                                        get_metadata_FEE_param_names, \
                                        DozerSoilDataset, \
                                        NormalizeDozerSoil, InverseNormalize,\
                                        MakePositionRelative, MakePositionAbsolute, \
                                        TransformMetadata, TransformMetadataWithVariances, CorrectDataset, RemoveEMMetadata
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
latex_FEE_params = {"phi": '$\phi$', "gamma": '$\gamma$', "delta": '$\delta$', "beta": '$\\beta$', "rho": '$\\rho$', "alpha": '$\\alpha$', "w": '$w$', "d": '$d$', "c": '$c$', "c_a": '$c_a$', "Q": '$Q$', "s_q": '$s_q$',"vx": '$v_x$', "vz": '$v_z$', 'end2endx': '$F_{x}^r$', 'end2endz': '$F_{z}^r$'}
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
    # TODO: Combine this with compute_FEE_param_stats_unc and add flags for wheter or not to compute the line fit
    # est_vals = torch.tensor([])
    param_stats = {}
    rd_stats = torch.tensor([])
    if param_name not in FEE_params_dict[soil_key].keys():
        warnings.warn("Parameter {} not found in FEE_params_dict[{}]".format(param_name, soil_key))
        return param_stats, rd_stats
    for rd in FEE_params_dict[soil_key]['relative_density']:
        rd_key = 'relative_density_{:0.2f}'.format(rd.item())
        param_vals = FEE_params_dict[soil_key][param_name][rd_key]
        logvar_exists = param_name+'_logvar' in FEE_params_dict[soil_key].keys()
        if logvar_exists:
            # The mean of the estimated standard deviation
            mean_est_std_vals = torch.mean(torch.sqrt(FEE_params_dict[soil_key][param_name+'_logvar'][rd_key].exp()))
            # Make sure that mean_est_std_vals has a shape of 1
            mean_est_std_vals = mean_est_std_vals.unsqueeze(0)
        rd_stats = torch.cat((rd_stats, rd.unsqueeze(0)), dim=0)
        rd = rd.repeat(param_vals.shape[0])
        est_vals_std, est_vals_mean = torch.std_mean(param_vals)
        est_vals_std = est_vals_std.unsqueeze(0)
        est_vals_mean = est_vals_mean.unsqueeze(0)
        if 'mean' not in param_stats:
            param_stats['mean'] = est_vals_mean
            param_stats['std'] = est_vals_std
            if logvar_exists:
                param_stats['mean_est_std'] = mean_est_std_vals
        else:
            param_stats['mean'] = torch.cat((param_stats['mean'], est_vals_mean), dim=0)
            param_stats['std'] = torch.cat((param_stats['std'], est_vals_std), dim=0)
            if logvar_exists:
                param_stats['mean_est_std'] = torch.cat((param_stats['mean_est_std'], mean_est_std_vals), dim=0)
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

    def compute_unc_stats(est_vals, vx_vals, est_std, param_stats, rd, plot_pts=True, ax=None):
        if rd == 'All':
            rd_str = 'All'
        else:
            rd_str = '{:0.2f}'.format(rd)
        est_err = torch.abs(est_vals - vx_vals)
        est_err = est_err.unsqueeze(1)
        mean_error = torch.mean(est_err)
        param_stats = concat_stats(param_stats, mean_error, 'mean_error')
        if est_std is not None:
            mean_est_std = torch.mean(est_std)
            param_stats = concat_stats(param_stats, mean_est_std, 'mean_est_std')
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
                if rd == 'All':
                    color = 'k'
                else:
                    color = plt.cm.gist_earth(rd/100.0)
                if plot_pts:
                    ax.plot(est_err, est_std, 'o', label='I_d='+rd_str, c=color)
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
        param_stats = compute_unc_stats(est_vals, vx_vals, est_std, param_stats, rd=rd.item(), plot_pts=True, ax=ax)

    param_stats = compute_unc_stats(Est_Vals, Vx_Vals, Est_Std, param_stats, rd='All', plot_pts=False, ax=ax)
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
                    data.append({'Relative Density': rd.item(), 'Mean Error': param_stats['mean_error'][i].item(), 'Mean Est. Std. Dev.': param_stats['mean_est_std'][i].item(), 'R2': param_stats['R2'][i].item(), 'Slope': param_stats['slope'][i].item(), 'Intercept': param_stats['intercept'][i].item()})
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
                if 'mean_est_std' in est_vals_stats.keys():
                    est_vals_stats['mean_est_std'] = est_vals_stats['mean_est_std']/ f_x_max * 100
                ylabel += ' (%)'
            elif param_name == 'end2endz':
                est_vals_stats['mean'] = est_vals_stats['mean']/ f_z_max * 100
                est_vals_stats['std'] = est_vals_stats['std']/ f_z_max * 100
                if 'mean_est_std' in est_vals_stats.keys():
                    est_vals_stats['mean_est_std'] = est_vals_stats['mean_est_std']/ f_z_max * 100
                ylabel += ' (%)'
            else:
                vx_vals_stats, _ = compute_FEE_param_stats(vx_FEE_params_dict, soil_key, param_name)
            # est_pl = axs[i].scatter(rds, est_vals, c='b', label='Estimated')
            if 'mean_est_std' in est_vals_stats.keys():
                std_val = est_vals_stats['mean_est_std']
                ylabel += ' $+\hat{\sigma}$'
            else:
                std_val = est_vals_stats['std']
            axs[i].errorbar(rd_stats, est_vals_stats['mean'], yerr=std_val, fmt='o', c='b', label='$\hat{\Theta}_u$')
            # est_pl_handles.append(est_pl)
            # We don't have an actual ground truth beta for end2end
            if param_name not in  ['beta', 'end2endx', 'end2endz']:
                axs[i].errorbar(rd_stats, vx_vals_stats['mean'], yerr=vx_vals_stats['std'], fmt='o', c='g', label='$\Theta_u$', alpha=0.7)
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

# TODO: possibly make this a class method so that it can be used by delploy after map merging of soil properties
def get_dig_difficulty_FEE_force(est_FEE_params_dict, vx_FEE_params_dict, metadata_FEE_param_names, fixed_params):
    est_param_names = list(est_FEE_params_dict.keys())
    vx_param_names = list(vx_FEE_params_dict.keys())
    fixed_params_keys = list(fixed_params.keys())

    # Remove any _logvars from the list of params
    # TODO: Maybe add this back in later to get force uncertainty using Jacobian
    # est_param_names = [param_name for param_name in est_param_names if not re.search(r'_logvar', param_name)]
    # Remove beta from the list of params as we want the FEE to find it using optimization of N_gamma
    if 'beta' in est_param_names:
        del est_param_names[est_param_names.index('beta')]
    if 'beta' in vx_param_names:
        del vx_param_names[vx_param_names.index('beta')]

    est_params = {}
    # remove the override params from the list of params we are looping over
    
    # Initialize est_params with the vx_params and then overwite the remaining params with est_stats
    for param_name in metadata_FEE_param_names:
        if param_name in fixed_params:
            est_params[param_name] = fixed_params[param_name]
        elif param_name in est_param_names: # TODO: possibly add removal of s_q here and param_name != 's_q'
            est_params[param_name] = est_FEE_params_dict[param_name].item()
        elif param_name in vx_param_names:
            est_params[param_name] = vx_FEE_params_dict[param_name].item()
        elif param_name != 'beta':
            raise ValueError("Parameter {} not found in est_FEE_params_dict or vx_FEE_params_dict".format(param_name))
    # TODO: Should really be clipping the params prior to providing to FEE to ensure valid forces
    # additionally clip angsum as it is derived from the parameters and wouldn't be clipped anyway
    F, beta, Fx, Fz = FEE(**est_params, minimizer='accurate', print_ang_sum=False, clip_angsum=True)
    return F, Fx, Fz

def plot_avg_FEE_force_vs_rd(est_FEE_params_dict, vx_FEE_params_dict, d=0.1, Q=0.0, s_q=None, vx=1, vz=0, w=3.164, alpha=0.0, rho=1.39626, no_end2end=True):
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
                # Don't overwrite the s_q value for vortex here as we are not going to be tracking s_q as a soil property
                # Override it later if it is estimated as a fixed parameter and provided via s_q arg
                if param_name != 's_q':
                    est_params[param_name] = est_stats[param_name]['mean'][i].item()
            # Now set Q and d to the fixed values
            est_params['Q'] = Q
            if s_q is not None:
                est_params['s_q'] = s_q
            est_params['d'] = d
            est_params['w'] = w
            est_params['alpha'] = alpha
            est_params['rho'] = rho
            est_params['vx'] = vx
            est_params['vz'] = vz
            # Only override geometric params
            vx_params['Q'] = Q
            # Don't override the s_q value for vortex as it is derived from the metadata
            # vx_params['s_q'] = s_q
            vx_params['d'] = d
            vx_params['w'] = w
            vx_params['alpha'] = alpha
            vx_params['rho'] = rho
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
    # Don't add to plot title because it will only apply to the est params
    # if s_q is not None:
    #     s_q_str = '$s_q$='+'{:.2f}'.format(s_q)
    # else:
    #     s_q_str = '$s_q$=default'
    fig.suptitle('$F^\mathrm{FEE}$ & $\hat{F}^\mathrm{FEE}$ vs. $I_d$ for $d$='+'{:0.2f}m & '.format(d) + ', ' + latex_FEE_params['alpha']+'={:0.1f}'.format(alpha*180/np.pi) + '$\degree$, ' +latex_FEE_params['rho']+'={:0.2f}'.format(rho*180/np.pi) + '$\degree$, ' +'w='+'{:0.2f}m'.format(w) + ', ' +'$Q$='+'{:0.1f}N'.format(Q), fontsize=fontsize+6)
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
    markers = ['s', 'o', '^', 'v', '<', '>', 'D'] # Used for denoting method Force is derived from
    linestyles = ['--', '-', '-.']
    # Warning: This order is hardcoded here
    supported_est_force_keys = ['cuttingForce_FEE', 'cuttingForce']
    supported_vx_force_keys = ['cuttingForce', 'cuttingForce_FEE_beta_from_phi']
    # [est_cuttingForce err, est cuttingForce_FEE err, vx cuttingForce_FEE_beta_from_phi err]

    force_labels = ['$\left|F - F^\mathrm{FEE}(\Theta)\\right|_\mathrm{avg}$',
                    '$\left|F - F^\mathrm{FEE}(\hat{\Theta})\\right|_\mathrm{avg}$']
    if not no_end2end:
        force_labels.append('$\left|F - (F^\mathrm{FEE}(\hat{\Theta})+F^\mathrm{r})\\right|_\mathrm{avg}$')
    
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
        sorted_indices = np.argsort(rds)  # Sort the indices based on rds
        sorted_rds = rds[sorted_indices]  # Sort the rds array
        for rd_i, rd in enumerate(sorted_rds):
            rd_key = 'relative_density_{:0.2f}'.format(rd.item())
            F_err = truth_force[rd_key] - comp_force[rd_key]
            F_mae[rd_i] = torch.mean(torch.abs(F_err), dim=0)
        F_pl = axs[0].plot(sorted_rds, abs(F_mae[:,0])/f_x_max*100, marker=markers[f_i], ls=linestyles[f_i], c=colors[s])
        # Plot z component of force
        F_pl = axs[1].plot(sorted_rds, abs(F_mae)[:,1]/f_z_max*100, marker=markers[f_i], ls=linestyles[f_i], c=colors[s])
        return F_mae, F_pl

    for s, soil_key in enumerate(soil_keys):
        rds = est_Forces_dict[soil_key]['relative_density']
        truth_force = vx_Forces_dict[soil_key]['cuttingForce']
        # WARNING: The order these loops run in is hardcoded above to ensure the labels are correct
        for f_iv, force_key in enumerate(vx_force_keys):
            comp_force = vx_Forces_dict[soil_key][force_key]
            _, _ = compute_and_plot_F_err(truth_force, comp_force, soil_key, rds, s, f_iv, axs)
        for f_ie, force_key in enumerate(est_force_keys):
            comp_force = est_Forces_dict[soil_key][force_key]
            _, _ = compute_and_plot_F_err(truth_force, comp_force, soil_key, rds, s, (f_iv+1)+f_ie, axs)
        rds = vx_Forces_dict[soil_key]['relative_density']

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
    def __init__(self, hparams={}, mode='train', **kwargs):
        for override_hparam in kwargs.keys():
            hparams[override_hparam] = kwargs[override_hparam]
        for data_key in ["data_dir", "feat_keys"]:
            if data_key not in hparams.keys():
                raise KeyError(f"{data_key} is a required hparam in this model" )
        self.save_hyperparameters(hparams)
        
        super(DozerSoilPropEstModel,self).__init__()
        # Set seed for reproducibility if desired
        if self.hparams.get("random_state", None) is None:
            # randomly select seed to enable tracking of the seed used (shouldn't affect data split as that is hardcoded currently)
            seed = np.random.randint(0, 1000)
            self.hparams["random_state"] = seed
        self._set_seed(self.hparams["random_state"])
        
        # Only load the data if we are in train mode
        if mode in ['train', 'resume-train', 'eval']:
            # Create random number generator for selecting the sequences to visualize
            self.rnd_vis_seq_gen = random.Random()
            self.rnd_vis_seq_gen.seed(self.hparams.get("random_vis_state", 42))
            train, val, test, full = create_splits(data_dir=
                                        self.hparams.get("data_dir",'./data/debug_dataset_loader'),
                                        test_fraction = self.hparams.get("test_fraction", 0.3),
                                        val_fraction_of_train = self.hparams.get("val_fraction_of_train", 0.1),
                                        soil_type_test_holdout=hparams['soil_type_test_holdout'],
                                        EM_data=hparams.get("EM_data", False))
    
        # If we are training from scratch, we need to build the transforms
        if mode == 'train':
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
            means = transforms[9]
            stds = transforms[10]
            FEE_Metadata_std = transforms[11]
            self._build_trainer(mode) # Need to call this to get the logger
            # self.logger.save() # Make sure the folder is created
            # Add log_dir to hparams
            self.hparams["log_dir"] = self.logger.log_dir
            if not os.path.exists(self.hparams["log_dir"]):
                os.makedirs(self.hparams["log_dir"])
            self.save_scaling_params(self.hparams["log_dir"], self.FEEClipBounds, self.FEERegBounds, self.FEERanges, means, stds, FEE_Metadata_std)

        # Reload the scaling/normalization parameters if we are not training from scratch
        elif mode in ['eval', 'deploy', 'resume-train']:
            self.FEEClipBounds, self.FEERegBounds, self.FEERanges, means, stds, FEE_Metadata_std = self.load_scaling_params(self.hparams["log_dir"])
            transforms = self._build_transforms(mean=means, std=stds, ranges=self.FEERanges, FEE_Metadata_std=FEE_Metadata_std)
            self.metadata_transform = transforms[0]
            self.metadata_FEE_param_names = transforms[1]
            self.data_transform = transforms[2]
            self.inverse_data_transform = transforms[3]
            self.normalize_transform = transforms[4]
            self.inverse_normalize_transform = transforms[5]
            self.model = self._build_model()
        # We don't need the trainer or the datasets if we are deploying
        if mode in ['eval', 'train', 'resume-train']:
            self.n_vis_seq = self.hparams.get("n_vis_seq", 8)
            self.train_data, self.val_data, self.test_data, self.full_data, self.train_vis_data, self.val_vis_data, self.test_vis_data = self._build_datasets(train, val, test, full, self.n_vis_seq)
            self.loss = self._build_loss()
            self._build_trainer(mode)
        # If we are training from scratch, we need to build the model and save the network deploy parameters
        if mode == 'train':
            self.model = self._build_model()
            self.example_input, feat_dim = self.model.get_example_input() # should be example_input_array to make graph work, but doesn't work with dicts
            self.hparams["feat_dim"] = feat_dim
            self.hparams.update(self.model.get_deploy_params()) # Saves to hparams so that it can be read during deployment without having example_input
            self.save_hyperparameters(self.hparams) # Save again to include feat_dim and log_dir
            # Force save of hyperparameters to checkpoint
            self.logger.log_hyperparams(self.hparams)
            # Save the model deploy parameters to the log_dir
            self.logger.save()
            
            self.train_log_data = []
            self.validation_log_data = []
            self.test_log_data = []
    
    def save_scaling_params(self, log_dir, FEEClipBounds, FEERegBounds, FEERanges, means, stds, FEE_Metadata_std):
        # Save parameters to .npz file alongside hparams.yaml
        scaling_params = {"FEEClipBounds": FEEClipBounds, "FEERegBounds": FEERegBounds, "FEERanges": FEERanges, "means": means, "stds": stds, "FEE_Metadata_std": FEE_Metadata_std}
        np.savez(os.path.join(log_dir,"scaling_params.npz"), **scaling_params, allow_pickle=True)

    def load_scaling_params(self, log_dir):
        # Load parameters from .npz file
        scaling_params = np.load(os.path.join(log_dir,"scaling_params.npz"), allow_pickle=True)
        return scaling_params["FEEClipBounds"][()], scaling_params["FEERegBounds"][()], scaling_params["FEERanges"][()], scaling_params["means"][()], scaling_params["stds"][()], scaling_params["FEE_Metadata_std"][()]
    
    def forward(self, input):
        return self.model.forward(input)

    def train_dataloader(self, shuffle=True):
        return DataLoader(self.train_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4), 
                            num_workers=self.hparams.get("num_workers", 16))
    
    def train_vis_dataloader(self, shuffle=False):
        return DataLoader(self.train_vis_data, shuffle=shuffle,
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
    
    def deploy_dataset(self, data):
        dataset = DozerSoilDataset(data, sample_len=self.hparams['sample_len'], 
                            pred_len=self.hparams['pred_len'], 
                            metadata_transform=self.metadata_transform, 
                            data_transform=self.data_transform, 
                            EM_data=self.hparams.get("EM_data", False), 
                            extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []))
        return dataset
    
    def deploy_dataloader(self, dataset):
        # TODO: THe correct thing to do here would be to create a custom collate function and pin_memory function to get it to move to the gpu
        # https://pytorch.org/docs/stable/data.html#memory-pinning
        return DataLoader(dataset, shuffle=False, batch_size=1, num_workers=0)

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
    
    def deploy_step(self, batch):
        # batch should be a single sequence
        self.eval() # WARNING: This will change the mode of the model to eval and not change it back
        # Would be nice to have a .deploy() method that takes in a dataset and returns the predictions
        with torch.no_grad():
            out_dict = self.forward(batch)
        # renormalize the data
        output = self.inverse_normalize_transform(out_dict)
        in_metadata = self.inverse_normalize_transform.inverse_normalize_metadata(batch['metadata'], scale_only=False)
        # Un-normalize the measured cutting Force to include in the output for plotting
        in_force = {}
        in_force['cuttingForce'] = batch['cuttingForce']
        in_force['metadata']= {'normalized': batch['metadata']['normalized']}
        in_force_un = self.inverse_normalize_transform(in_force)
        do_dig_difficulty = False # Disable for now that we have it as EM plugin
        if do_dig_difficulty:
            d_eval = 0.2; Q_eval = 0.0; w_eval=3.164; alpha_eval=0.0; rho_eval=1.39626; vx_eval=1.0; vz_eval=0.0
            # if 's_q' in dz.hparams['fixed_learnable_FEE_params']:
            #     s_q_eval = dz.model.get_fixed_learnable_FEE_param('s_q')
            #     print("!!!!!!!!!!!!!!!!Learned Fixed Param s_q_eval: {:.2f} !!!!!!!!!!!!!!!!!!!!!!".format(s_q_eval))
            # else:
            # s_q_eval = None
            fixed_params = {'d': d_eval, 'Q': Q_eval, 'w': w_eval, 'alpha': alpha_eval, 'rho': rho_eval, 'vx': vx_eval, 'vz': vz_eval} #, 's_q': s_q_eval}
            F, Fx, Fz = get_dig_difficulty_FEE_force(output['metadata'], in_metadata, self.metadata_FEE_param_names, fixed_params)
        # TODO: Add code here to combine in_metadata with output. Then call FEE function to get the force and also get the Force uncertainty.
        # Pull out only the metadata parameters that we are estimating
        unk_keys = self.hparams['unknown_FEE_params']
        # Annoying that we have to move to cpu from gpu and then will later move back to gpu but with cupy not tensor...
        FEE_params = {key: output['metadata'][key].to('cpu').numpy() for key in unk_keys}
        # Add Force Magnitude as output for plotting/debugging
        # TODO: Could make max if we want instead
        MeanCuttingForceMag = torch.mean(torch.sqrt(in_force_un['cuttingForce'][:,:,0]**2 + in_force_un['cuttingForce'][:,:,1]**2 ), axis=1).to('cpu')
        FEE_params['MeanCuttingForceMag'] = np.array(MeanCuttingForceMag,dtype=np.float32)
        FEE_params_var = {}
        for key in unk_keys:
            logvar_key = key + '_logvar'
            if key in self.hparams['unknown_FEE_params_logvars']:
                FEE_params_var[key] = np.exp(output['metadata'][logvar_key].to('cpu').numpy())
            else:
                FEE_params_var[key] = np.exp(in_metadata[logvar_key].to('cpu').numpy())
        if do_dig_difficulty:
            FEE_params['dig_difficulty'] = np.array([F], dtype=np.float32)
            # Append the force to the metadata
            FEE_params['dig_difficulty'] = np.array([F], dtype=np.float32)
        return FEE_params, FEE_params_var
    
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
    def fit(self, ckpt_path=None): #TODO: Evaluate if this had an effect
        # self._set_seed(self.hparams.get("random_state", 42))
        # self._build_trainer()
        # self.logger.log_graph(self)
        self.trainer.fit(self, ckpt_path=ckpt_path)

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
        train_data = DozerSoilDataset(train, sample_len=self.hparams['sample_len'], pred_len=self.hparams['pred_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform, EM_data=self.hparams.get("EM_data", False), extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []))
        n_train_vis_seq = min(n_vis_seq, len(train))
        train_vis = train[self.rnd_vis_seq_gen.sample(range(len(train)), n_train_vis_seq)]
        train_vis_data = DozerSoilDataset(train_vis, sample_len=self.hparams['sample_len'], pred_len=self.hparams['pred_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform, EM_data=self.hparams.get("EM_data", False), extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []))
        val_data = DozerSoilDataset(val, sample_len=self.hparams['sample_len'], pred_len=self.hparams['pred_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform, EM_data=self.hparams.get("EM_data", False), extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []))
        n_val_vis_seq = min(n_vis_seq, len(test))
        test_vis = test[self.rnd_vis_seq_gen.sample(range(len(test)), n_val_vis_seq)]
        test_vis_data = DozerSoilDataset(test_vis, sample_len=self.hparams['sample_len'], pred_len=self.hparams['pred_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform, EM_data=self.hparams.get("EM_data", False), extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []))
        test_data = DozerSoilDataset(test, sample_len=self.hparams['sample_len'], pred_len=self.hparams['pred_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform, EM_data=self.hparams.get("EM_data", False), extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []))
        n_test_vis_seq = min(n_vis_seq, len(val))
        val_vis = val[self.rnd_vis_seq_gen.sample(range(len(val)), n_test_vis_seq)]
        val_vis_data = DozerSoilDataset(val_vis, sample_len=self.hparams['sample_len'], pred_len=self.hparams['pred_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform, EM_data=self.hparams.get("EM_data", False), extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []))
        full_data = DozerSoilDataset(full_data, sample_len=self.hparams['sample_len'], pred_len=self.hparams['pred_len'], metadata_transform=self.metadata_transform, data_transform=self.data_transform, EM_data=self.hparams.get("EM_data", False), extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []))
        return train_data, val_data, test_data, full_data, train_vis_data, val_vis_data, test_vis_data
    
    def _build_transforms(self, data=None, mean=None, std=None, ranges=None, FEE_Metadata_std=None):
        # CTLREVIEW - Will need to change these transforms to use new classes for CTL
        removeEMMetadata = RemoveEMMetadata(EM_data=self.hparams.get("EM_data", False))
        corrDataset = CorrectDataset(remove_gravity=self.hparams.get("remove_gravity", False)) # should not be inverted later
        posRel = MakePositionRelative(self.hparams.get("old_pos", True))
        data_transform = transforms.Compose([removeEMMetadata, corrDataset, posRel])
        metadata_FEE_param_names = get_metadata_FEE_param_names()
        # For extr integration network parameters use data to compute normalization
        extra_int_net_FEE_params = self.hparams.get("extra_int_net_FEE_params", [])

        if data is None:
            if self.hparams.get("add_uncertainty", False):
                assert FEE_Metadata_std is not None, "FEE_Metadata_std must be provided if add_uncertainty is True and no data is provided"
                metadata_transform = TransformMetadataWithVariances(metadata_FEE_param_names, FEE_Metadata_std, correct_friction_angles=self.hparams.get("correct_friction_angles", False), pred_len=self.hparams["pred_len"], vel_filter_window=self.hparams.get("vel_filter_window", 5), s_q_default=self.hparams.get("s_q_default", 0.5), EM_data=self.hparams.get("EM_data", False), old_pos=self.hparams.get("old_pos", True), extra_EM_metadata_keys=extra_int_net_FEE_params, apply_extra_em_transform=self.hparams.get("apply_extra_em_transform", False))
        else:
            # Create temporary datasets and dataloders to compute the mean and std of the data if 
            FEEClipBounds, FEERegBounds, FEERanges = build_FEELimits(metadata_FEE_param_names)
            # Should maybe consider not filtering velocity here if using it for std calcs... but not worrying about for now
            metadata_transform = TransformMetadata(metadata_FEE_param_names, correct_friction_angles=self.hparams.get("correct_friction_angles", False), pred_len=self.hparams["pred_len"], vel_filter_window=self.hparams.get("vel_filter_window", 5), s_q_default=self.hparams.get("s_q_default", 0.5), EM_data=self.hparams.get("EM_data", False), old_pos=self.hparams.get("old_pos", True), extra_EM_metadata_keys=self.hparams.get("extra_int_net_FEE_params", []), apply_extra_em_transform=self.hparams.get("apply_extra_em_transform", False))
            train_data_unnorm = DozerSoilDataset(data, sample_len=self.hparams['sample_len'], pred_len=self.hparams['pred_len'], metadata_transform=metadata_transform, data_transform=data_transform, EM_data=self.hparams.get("EM_data", False), extra_EM_metadata_keys=extra_int_net_FEE_params)
            train_dataloader = DataLoader(train_data_unnorm, batch_size=self.hparams.get("batch_size", 100))
            params_to_compute_stats = metadata_FEE_param_names.copy()

            ranges = FEERanges
            if extra_int_net_FEE_params != []:
                params_to_compute_stats += extra_int_net_FEE_params
            std, mean, range = batch_std_mean_rng(train_dataloader, params_to_compute_stats)
            for param in extra_int_net_FEE_params:
                ranges[param] = range['metadata'][param]

            # If we are estimating the uncertainty of the FEE parameters then we need to build the metadata transform with the variances
            # This doesn't affect the normalization of the input data (it may affect normalization of the metadata, but assuming range is used this should be fine)
            if self.hparams.get("add_uncertainty", False):
                FEE_Metadata_std = build_FEE_Metadata_std(FEERanges, metadata_FEE_param_names)
                metadata_transform = TransformMetadataWithVariances(metadata_FEE_param_names, FEE_Metadata_std, correct_friction_angles=self.hparams.get("correct_friction_angles", False), pred_len=self.hparams["pred_len"], vel_filter_window=self.hparams.get("vel_filter_window", 5), s_q_default=self.hparams.get("s_q_default", 0.5), EM_data=self.hparams.get("EM_data", False), old_pos=self.hparams.get("old_pos", True), extra_EM_metadata_keys=extra_int_net_FEE_params, apply_extra_em_transform=self.hparams.get("apply_extra_em_transform", False))
                force_covar_ranges = build_force_covar_ranges(std, physics_infused=self.hparams.get("physics_infused", False))
                ranges = {**ranges, **force_covar_ranges}
            # Add in the end2end parameter normalizations if we are using them
            if self.hparams.get("add_end2end", False):
                std, mean, end2end_covar_ranges = build_end2end_norms(std, mean, add_end2end_uncertainty=self.hparams.get("add_end2end_uncertainty", False))
                ranges = {**ranges, **end2end_covar_ranges}
        same_norm_keys_dict = build_same_norm_keys_dict()

        # Now build the transforms
        normalize_transform = NormalizeDozerSoil(mean, std, ranges, get_metadata_FEE_param_names(), self.hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict, accelerator=self.hparams.get("accelerator", "auto"))
        inverse_normalize_transform = InverseNormalize(mean, std, ranges, self.hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict, accelerator=self.hparams.get("accelerator", "auto"))
        data_transform = transforms.Compose([removeEMMetadata, corrDataset, posRel, normalize_transform])
        inverse_data_transform = transforms.Compose([inverse_normalize_transform, MakePositionAbsolute()])
        if data is None:
            return metadata_transform, metadata_FEE_param_names, data_transform, inverse_data_transform, normalize_transform, inverse_normalize_transform
        else:
            return metadata_transform, metadata_FEE_param_names, data_transform, inverse_data_transform, normalize_transform, inverse_normalize_transform, FEEClipBounds, FEERegBounds, ranges, mean, std, FEE_Metadata_std
    
    def _build_loss(self):
        # TODO: Determine if we want more metrics if they should be separate classes or added to this class
        return CuttingForceLoss(self.hparams['physics_infused'], self.hparams['add_end2end'], self.hparams['add_uncertainty'],
                                self.normalize_transform, self.inverse_data_transform, self.FEERegBounds, get_metadata_FEE_param_names(),
                                self.hparams["unknown_FEE_params"], self.hparams['residual_FEE_params'], self.hparams['unknown_FEE_params_logvars'], self.hparams["loss_type"], self.hparams["loss_weights"],
                                self.hparams["pred_len"])

    def _build_trainer(self, mode=None):
        # Try catch block to determine if the trainer is already defined
        try:
            hasattr(self, 'trainer')
        except:
            self.trainer_params = self._get_trainer_params(mode)
            self.trainer = pl.Trainer(**self.trainer_params)
        
    
    def _get_trainer_params(self, mode):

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
            if mode == 'resume-train':
                version = self.hparams['log_dir'].split('_')[-1]
            else:
                # Have logger inspect the directory and find the next version number
                version = None
            logger = pl_loggers.TensorBoardLogger(save_dir=save_dir,log_graph=True, version=version)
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
        metadata_FEE_param_names = get_metadata_FEE_param_names()
        if 'train_data' in self.__dict__:
            sample_dataloader = self.train_dataloader(shuffle=False)
            feat_dim=None
            device=None
            n_known_fee=None
            n_known_fee_uncertainty=None
        else:
            sample_dataloader = None
            feat_dim = self.hparams["feat_dim"]
            device = self.device
            n_known_fee = self.hparams["n_known_fee"]
            n_known_fee_uncertainty = self.hparams["n_known_fee_uncertainty"]

        return DozerSoilPropEstNet(self.hparams['feat_keys'], self.hparams['sample_len'],
                        self.hparams['t_reduction'], self.hparams['pred_len'], self.hparams['d_model'], self.hparams['num_heads'],
                        self.hparams['num_layers'], self.hparams['dim_feedforward'], sample_dataloader=sample_dataloader,
                        dropout=self.hparams['dropout'], pos_encoding=self.hparams['pos_encoding'],
                        activation=self.hparams['activation'], norm=self.hparams['normalization_layer'],
                        freeze=self.hparams['freeze'], physics_infused=self.hparams['physics_infused'], 
                        metadata_FEE_param_names=metadata_FEE_param_names, unknown_FEE_params=self.hparams['unknown_FEE_params'],
                        fixed_learnable_FEE_params=self.hparams.get("fixed_learnable_FEE_params", []), extra_int_net_FEE_params=self.hparams.get("extra_int_net_FEE_params", []),
                        residual_FEE_params=self.hparams['residual_FEE_params'], unknown_FEE_params_logvars=self.hparams['unknown_FEE_params_logvars'],
                        NormalizeTransform=self.normalize_transform, InvNormalizeTransform=self.inverse_normalize_transform,
                        FEE_bounds=self.FEEClipBounds, add_end2end=self.hparams['add_end2end'], add_uncertainty=self.hparams['add_uncertainty'],
                        add_end2end_uncertainty=self.hparams['add_end2end_uncertainty'], beta_from_phi=self.hparams['beta_from_phi'],
                        feat_dim=feat_dim, device=device, n_known_fee=n_known_fee, n_known_fee_uncertainty=n_known_fee_uncertainty)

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
    # Helps to configure the dataset based on the shorthand
    # data_dir is the directory where the dataset is stored
    # correct_friction_angles is a boolean that determines if the friction angles should be corrected (with atan)
    # remove_gravity is a boolean that determines if gravity should be removed from the z force data
    # s_q_default is the default value for s_q if it is not in the metadata
    # EM_data is a boolean that determines if the dataset is from the elevation mapping dataset
    # old_pos is a boolean that determines if the dataset uses the old position format
    if dataset_shorthand == 'Vortex-default':
        data_dir = './data/record_dataset0'
        correct_friction_angles =  True
        remove_gravity =  True
        s_q_default = 0.5
        EM_data = False
        old_pos = True
    elif dataset_shorthand == 'Vortex-default-thin':
        data_dir = './data/record_dataset1-Vortex-default-thin-blade'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = 0.5
        EM_data = False
        old_pos = True
    elif dataset_shorthand == 'Vortex-default-thin-debug':
        data_dir = './data/record_dataset1-Vortex-default-thin-blade-debug'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = 0.5
        EM_data = False
        old_pos = True
    elif dataset_shorthand == 'Vortex-FEE':
        data_dir = './data/record_dataset2-FEE_compatible-Qfix'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = 1.0 # although it shuoldn't matter because Q is zero
        EM_data = False
        old_pos = True
    elif dataset_shorthand == 'FEE-FY24':
        data_dir = './data/record_FY24_FEE_Dataset'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = None # Should come from metadata
        EM_data = False
        old_pos = True
    elif dataset_shorthand == 'Elevation-Mapping1':
        data_dir = './data_mapping/EM_Dataset_July27'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = None
        EM_data = True
        old_pos = False
    elif dataset_shorthand == 'Elevation-Mapping1_debug':
        data_dir = './data_mapping/EM_Dataset_July27_debug'
        correct_friction_angles =  False
        remove_gravity =  False
        s_q_default = None
        EM_data = True
        old_pos = False
    else:
        raise ValueError('Invalid dataset shorthand')
    return data_dir, correct_friction_angles, remove_gravity, s_q_default, EM_data, old_pos

if __name__ == '__main__':
    # TODO: Load this from file
    dataset_shorthand = 'Elevation-Mapping1_debug'
    # dataset_shorthand = 'Elevation-Mapping1'
    # dataset_shorthand = 'Vortex-default-thin-debug'
    data_dir, correct_friction_angles, remove_gravity, s_q_default, EM_data, old_pos = dataset_helper(dataset_shorthand)
    loss_weights = {'fee_param_range_reg_invalidate': 10.0,
                    'fee_param_range_reg': 1.0,
                    'fee_param_logvar_range_reg': 0.1,
                    'd_res_mse_reg': 0.1, # possibly revert to 0.05
                    'beta_res_mse_reg': 0.05, # comment in our out to disable these res reg terms
                    'Q_res_mse_reg': 0.4,
                    's_q_res_mse_reg': 0.1,
                    'alpha_res_mse_reg': 0.05,
                    'rho_res_mse_reg': 0.05,
                    'N_gamma_beta_mae_reg': 1.0, # Not Used
                    'dN_gamma_beta_mae_reg': 0.2,
                    'N_c_mae_reg': 0.1, # Not Used
                    # 'end2end_mae_reg': 0.1, # used for nll loss
                    'end2end_mae_reg': 0.1, # used for mae loss or mae-nll loss
                    'end2endxz_mae_reg': [1.0, 0.2],
                    'F_mag_mae_loss': 1.2,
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
        'EM_data': EM_data,
        'old_pos': old_pos,
        'dataset_shorthand': dataset_shorthand,
        'test_fraction': 0.1,
        'val_fraction_of_train': 0.1,
        'soil_type_test_holdout': [None], # Must be capitalized [None, 'Clay', 'Loam', 'Sand', 'Gravel']
        'metadata_norm_method': 'range',
        'random_vis_state': 42, # For selecting Visualization ranges
        'random_state': 3, # For Making training deterministic
        # Optional hparams
        "num_workers": 0, # Keep this at 0 because of windows bug
        "accelerator": "gpu",
        "devices": 1,
        "lr": 1e-2,
        "limit_train_batches": None,
        "max_epochs": 50,
        "n_gpu": 1,
        "batch_size": 100,
        # allows us to "simulate" having larger batches 
        "accumulate_grad_batches": 1,
        "gradient_clip_val": 0, # possiblu use this to reduce big jumps in the loss # TODO: Try this soon
        "disable_logging": False,
        "checkpoint_monitor": "Train/Loss/N_mag_mean",
        "checkpoint_monitor_mode": "min",
        "checkpoint_every_n_epochs": 1,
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
        'unknown_FEE_params': ['c', 'phi', 'delta', 'd', 'beta', 'alpha', 'rho', 'gamma', 'c_a'],
        'fixed_learnable_FEE_params': [ ], # These are the parameters that are fixed and learnable
        'extra_int_net_FEE_params': ['var_alpha_t', 'var_alpha_perp_t', 'var_d_t', 'var_d_perp_t'],
        'apply_extra_em_transform': False, # Currently will take a square root of the extra_int_net_FEE_params
        'beta_from_phi': True, # If true then beta will be estimated from phi using pi/4-.5*phi
        'residual_FEE_params': ['d', 'beta', 'alpha', 'rho'], # Designates an parameter in unknown_FEE_params to be computed as a residual from the known parameters # test with and without s_q
        'unknown_FEE_params_logvars': ['c', 'phi', 'delta', 'vz', 'gamma', 'c_a'], # not trying w or s_q
        'loss_weights': loss_weights,
        'loss_type': 'mae-nll', # 'mae' or 'mse' or 'nll' or 'mae-nll'
        'notes' : [ "v0 - Debugging Training with New Dataset",
                    "v1 - Increasing end2end weight to see we get better force ests for high rd.",
                    "v2 - Reverting end2end weight. Setting higher z end2end weight only.",
                    "v3 - Reverting back to original weights. Disabling delta estimation to see if that results in better z forces",
                    "v4 - Now increasing the z end2end weight and the end2end overall weight while leaving delta known to see if phi ests get better for clay and loam.",
                    "v5 - Leaving weights where they are at and adding delta back in. Hope to see better delta est and better phi and c est for sand and gravel at low end.",
                    "v6 - Try turning up z force gain to see if we can force better estimation of delta and push it into a realm where phi and c are better.",
                    "v7 - Turning up z force gain further.",
                    "v8 - v7 was an improvement on parameter estiamtes. Increasing z force gain again by doubling.",
                    "v9 - v8 was an improvement on parameter estiamtes. Now trying to reduce end2end z by increasing z weight for end2end.",
                    "v10 - v9 was also an improvement on parameter estimates. Now increasing z force gain agian by doubling again to see if we can get lower z force errors for low rds.",
                    "v11 - v10 helped with c substatially but made phi worse. Want to try to increase x force gain (x2) to see if we can get better phi ests while maintaining delta and c., but first disabling the delta_leq_phi loss because it is violated for correct phi values.",
                    "v12 - disabling delta_leq_phi improved clay phi, but made c, delta, worse. and made all ests worse for other soils. Trying increasing x force gain by 2x. Also fixed force error plot labels.",
                    "v13 - Lookign at v12 vs v9 we see better phi, c, and delta in the metrics. Going to try and increase end2endz weight to replicate. although 9 had delta_leq_phi enabled pushing phi up and delta down a bit.",
                    "v14 - v13 made delta substantially better and c a bit better, but made phi worse overall. Reverting weights to v9, but leaving delta_leq_phi disabled. Also Big change to invalidate in loss to only use end2end.",
                    "v15 - v14 did well on clay, but phi was bad for the others. Needs tuning, but for now trying changing end2end loss invalidation to d < 0.05. Hope this allows model to focus on lower rds when physics is working properly.",
                    "v16 - Starting back at v0 loss weights, but with changes to loss function (no delta_leq_phi, end2end loss invalidation for d<0.05, invalid loss for just end2end not full cuttingForce).",
                    "v17 - This looks similar to v0 results now. Going to try and increase the end2end weight to see if we can get better delta and c without making phi worse.",
                    "v18 - Debugging adding res params for alpha, Q, w, rho. (slight change to rho range normalization)",
                    "v19 - Enabed Q res as an intial test.",
                    "v20 - Turning off Q res to get a baseline. Should start the same as v18.0,"
                    "v21 - Enabling Q res again but with added .05 mse reg loss.",
                    "v22 - v21, didn't have much of an effect. Trying to increase Q res reg to 0.2.",
                    "v23 - Instead of Q res use s_q.",
                    "v24 - v23 had much better delta and somewhat beter phi, but worse c. Changing s_q normalization range, and enabling Q res again, but with doubling Q mse gain. Also enabling Q variance est.",
                    "v25 - Don't like fact that Q_res is just a constant offset. Disabling Q_res and allowing s_q to vary from .3-.7.",
                    "v26 - Turning off s_q and adding alpha, rho res with .1 mse reg and variance est.",
                    "v27 - disabling alpha, rho, Q variance est. and decreasing alpha, rho res reg to .05. Want to see if varainces look better for c and phi and if there are improvements in param ests at all or this makes it worse.(Best Run Yet)",
                    "v28 - Trying adding var_alpha_t, var_alpha_perp_t, var_d_t, var_d_perp_t to the extra_int_net_FEE_params. Want to see if network is more discerning where it changes geom params.",
                    "v29 - Trying now by using std instead of var for the extra_int_net_FEE_params to see if scaling has an effect.",
                    "v30 - v29 was a bit worse, but that might just be initialization differences. Now trying to see if we can get rid of gamma. (interrupted trial, at 5 epoch, but still looks good. may need to add unc est.)",
                    "v31 - Testing with s_q as a fixed learnable param (to better handle learning on real platform) and residual to allow for some surcharge compensation.",
                    "v32 - Adding gamma unc. Changed s_q range for plotting, but will increase clipping reg gain effectively. increased reg bounds from 0-.6 to 0-1.",
                    "v33 - Debugging constant gamma variance estimation. Setting rtol in jacobian inverse to 1e-15 from 1e-2. Essentially reducing the size of the approximate nullspace.",
                    "v34 - Determined this is Jacobian related and related to rtol. Doing more debugging with scale_only for null parameters.",
                    "v35 - Got Nullspace stuff working a bit better, but still not happy. Now trying to make sure that adding a residual parameter as a logvar means nullspace logvar is not used for that param.",
                    "v36 - Happy enough with nullspace unc. Essentially the same as before. Now trying adding c_a as a parameter to estimate with logvar est.",
                    "v37 - c_a estimates weren't bad. Try running for longer this time and change the seed/random_state.",
                    "v14debug - verify no cross contamination between known and unknown metadata.",
                    "v38 - Testing again with change to end2end invalid loss. Same config as 37 otherwise, but also changed random state.",
                    "v39 - Upping F mag loss, lowering end2end loss to see if we can get better force error and improve phi param ests.",
                    "v40 - v39 was better with phi, c. delta was worse, s_q ended up at .98, alpha and rho were very close to EM values. unc are allright. Try setting s_q to 1(not estimating) and increasing end2end weight.", 
                    "v41 - v40 was great. Now trying to add Q residual back in along with logvar for Q.  -Not great. ended early",
                    "v42 - Debugging saving normalization params."
                    "v43 - Trying to debug gpu cpu issues."
                    ]
    }

    # task = ['train', 'eval'] # ['train', 'test', 'eval', 'resume-train']
    task = ['resume-train','eval']
    task = ['eval']
    task = ['train']
    

    # Config for loading a checkpoint. overrides hparams if not training.
    phys_inf_eval = True
    dataset_shorthand_eval = 'Elevation-Mapping1'; version_eval = 42; d_eval = 0.2; Q_eval = 0.0; w_eval=3.164; alpha_eval=0.0; rho_eval=1.39626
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
    n_rollout = 8
    data_dir_eval, _, _, _, _, _ = dataset_helper(dataset_shorthand_eval)
    # TODO: Consider loading best not last all of the time for evaluation
    log_dir, checkpoint_path = logpath_helper(phys_inf_eval, dataset_shorthand_eval, version_eval, checkpoint_type='best')
    fig_dir_name = "figures_latex_svg"

    dz = None

    if 'train' in task or 'resume-train' in task:
        if 'train' in task:
            mode = 'train'
            # Don't pass log_dir as it will get determined based on the next available version number
            dz = DozerSoilPropEstModel(hparams, mode=mode)
            dz.fit()
        else:
            mode = 'resume-train'
            # TODO: Remove log_dir arg after debugging deployment issues.
            # # Could pass log_dir and data_dir_eval to enable training on new dataset... (maybe a bad idea)
            dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path, mode=mode) # Loading data_dir instead for debugging
            dz.fit(ckpt_path=checkpoint_path)
        log_dir, _ = logpath_helper(hparams['physics_infused'], dataset_shorthand, dz.trainer.logger.version)
    
    if 'test' in task:
        if dz is None:
            dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path, mode='eval')
        with torch.no_grad():
            dz.test()

    if 'eval' in task:
        if not (run_forces or run_param_avgs or run_param_unc or run_rollouts):
            raise ValueError("No evaluation tasks selected")
        if dz is None:
            # TODO: Consider loading best not last all of the time for evaluation
            # TODO: Remove log_dir arg after debugging deployment issues
            dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path, data_dir=data_dir_eval, disable_logging=False, mode='eval', log_dir=log_dir) # Loading data_dir instead for debugging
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

        if dz.hparams['physics_infused']:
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
                force_fig = plot_FEE_force_error_avgs_vs_rd(est_Forces_dict, vx_Forces_dict, no_end2end=False)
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
                # Override the s_q value if we have learned it
                if 's_q' in dz.hparams['fixed_learnable_FEE_params']:
                    s_q_eval = dz.model.get_fixed_learnable_FEE_param('s_q')
                    print("!!!!!!!!!!!!!!!!Learned Fixed Param s_q_eval: {:.2f} !!!!!!!!!!!!!!!!!!!!!!".format(s_q_eval))
                else:
                    s_q_eval = None
                f_v_rd_fig = plot_avg_FEE_force_vs_rd(est_FEE_params_dict, vx_FEE_params_dict, d=d_eval, Q=Q_eval, s_q=s_q_eval, w=w_eval, alpha=alpha_eval, rho=rho_eval)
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
            rnd_vis_gen = random.Random()
            # Could use dz.rnd_vis_gen here, but that might result in different sequences being visualized run to run if training differs
            # rnd_vis_gen.seed(dz.hparams.get("random_vis_state", 42))
            rnd_vis_gen.seed(0)
            seqs = rnd_vis_gen.sample(range(len(preds['input'])), n_rollout)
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