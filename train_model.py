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
from import_dataset import create_splits, unchunk_data, extract_FEE_vs_rd, batch_std_mean, build_FEELimits, \
                                        DozerSoilDataset, \
                                        NormalizeDozerSoil, InverseNormalize,\
                                        MakePositionRelative, MakePositionAbsolute, \
                                        TransformMetadata, CorrectDataset
from DozerSoilPropEstNet import DozerSoilPropEstNet, CuttingForceLoss, extract_FEE_params
import warnings
from FEE import FEE

def plot_prediction(input, output, seq):
    f = input['cuttingForce'].detach().cpu()
    f_pred = output['cuttingForce'].detach().cpu()
    f_pred_step = output['step'].detach().cpu()
    # s = input['surchargeForce']
    # simFEE = input['FEEForce']
    f_fig = plt.figure()
    f_ax = f_fig.gca()
    f_ax.plot(f[:,0],'-r', label='X Force')
    f_ax.plot(f[:,1],'-b', label='Z Force')
    f_ax.plot(f_pred_step, f_pred[:,0], '.-r', label='X Force Predicted')
    f_ax.plot(f_pred_step, f_pred[:,1], '.-b', label='Z Force Predicted')
    # f_ax.plot(simFEE[:,0],'.r', label='Vortex FEE X Force')
    # f_ax.plot(simFEE[:,2],'.b', label='Vortex FEE Z Force')
    # f_ax.plot(s[:,0],'-m', label='Surcharge Z Force')
    f_ax.legend()
    plt.title("Actual vs Predicted Forces: Sequence {}".format(seq))
    f_fig.set_size_inches(8, 6)
    return f_fig

def plot_FEE_params(input, output, seq, metadata_FEE_param_names, unknown_FEE_params):
    # params = input['metadata']['FEE_params'].detach().cpu() # Already renormalized
    # est_params = output['metadata']['FEE_params'].detach().cpu()
    params = extract_FEE_params(input['metadata'], metadata_FEE_param_names)
    est_params = extract_FEE_params(output['metadata'], metadata_FEE_param_names)
    pred_step = output['step'].detach().cpu()

    # Create figure with subplot for each parameter
    fig, axs = plt.subplots(len(unknown_FEE_params), 1, sharex=True)
    fig.suptitle('FEE Parameters: Sequence {}'.format(seq))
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
        axs[i].set_ylabel(ylabel)
        axs[-1].set_xlabel('Step')
    fig.set_size_inches(8, 6)
    return fig


def compute_FEE_param_stats(FEE_params_dict, soil_key, param_name):
    # est_vals = torch.tensor([])
    param_stats = {}
    rd_stats = torch.tensor([])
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
    for soil_key in est_FEE_params_dict.keys():
        param_names = list(est_FEE_params_dict[soil_key].keys())
        del param_names[param_names.index('relative_density')]
        fig, axs = plt.subplots(len(param_names), 1)
        for i, param_name in enumerate(param_names):
            est_vals_stats, rd_stats = compute_FEE_param_stats(est_FEE_params_dict, soil_key, param_name)
            vx_vals_stats, _ = compute_FEE_param_stats(vx_FEE_params_dict, soil_key, param_name)
            
            # est_pl = axs[i].scatter(rds, est_vals, c='b', label='Estimated')
            axs[i].errorbar(rd_stats, est_vals_stats['mean'], yerr=est_vals_stats['std'], fmt='o', c='b', label='Estimated')
            axs[i]
            # est_pl_handles.append(est_pl)
            if param_name != 'beta':
                axs[i].errorbar(rd_stats, vx_vals_stats['mean'], yerr=vx_vals_stats['std'], fmt='o', c='g', label='Vortex')
                # vx_pl = axs[i].scatter(rds, vx_vals, c='g', label='Vortex')
                # vx_pl_handles.append(vx_pl)
                pass
            axs[i].set_ylabel(param_name)
        fig.suptitle(soil_key)
        axs[0].legend()
        axs[-1].set_xlabel('Relative Density')
            # l = ax1.legend([(est_pl_handles), (vx_pl_handles)], ['Estimated', 'Vortex'],handler_map={tuple: HandlerTuple(ndivide=None)})

def plot_FEE_force_vs_rd(est_FEE_params_dict, vx_FEE_params_dict, d=0.1, Q=0.0):
    # Make some plot showing the predicted force vs the relative density for a fixed cut depth, and surcharge force
    fig, axs = plt.subplots(1, 1)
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

        print("debug")
        # Now compute FEE for both est and vx at each rd
        est_F = np.zeros(est_stats['relative_density'].shape)
        vx_F = np.zeros(vx_stats['relative_density'].shape)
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
            vx_params['Q'] = Q
            vx_params['d'] = d
            est_F[i], est_beta = FEE(**est_params, minimizer='accurate')
            vx_F[i], vx_beta = FEE(**vx_params, minimizer='accurate')
            print("debug")
        
        # Sort the results by relative density to nice line plot
        rds, inds = vx_stats['relative_density'].sort()
        vx_F = vx_F[inds]
        est_F = est_F[inds]
        # Now plot the results
        est_pl = axs.plot(rds, est_F, marker='o', c=colors[s], label='{} Est.'.format(soil_key))
        vx_pl = axs.plot(rds, vx_F, marker='s', linestyle='--', c=colors[s], label='{} Vortex'.format(soil_key))
    
    # set figure size
    fontsize = 20
    fig.set_size_inches(16, 9)
    axs.set_xlabel('Relative Density (%)',fontsize = fontsize)
    axs.set_ylabel('Predicted Force (N)', fontsize=fontsize)
    fig.suptitle('Predicted Force vs. Relative Density for d={:0.2f}m and Q={:0.1f}N'.format(d, Q), fontsize=fontsize+4)
    axs.tick_params(axis='both', which='major', labelsize=fontsize-4)
    axs.legend(handletextpad=0,loc='upper left',fontsize=fontsize)
    print('test')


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

# Callback for producing graphs of the predicted models 
class FigureCallback(pl.Callback):

    def __init__(self):
        super().__init__()
        self.state = {'val_vis_seq': [], 'val_epoch': 0, 'val_batch': 0,
                    'train_vis_seq': [], 'train_epoch': 0, 'train_batch': 0}
    
    def on_validation_epoch_end(self, trainer, pl_module):
        self.generate_plots(trainer, pl_module, pl_module.validation_log_data, dataset_type='Validation')

        # free up the memory
        pl_module.validation_log_data.clear()
        self.state['val_epoch'] += 1
    
    def on_train_epoch_end(self, trainer, pl_module):
        # self.generate_plots(trainer, pl_module, pl_module.train_log_data, dataset_type='Train')

        # # free up the memory
        # pl_module.train_log_data.clear()
        self.state['train_epoch'] += 1

    def generate_plots(self, trainer, pl_module, log_data, dataset_type='Validation', n_seq=8):
        if dataset_type == 'Validation':
            prefix = 'val'
        elif dataset_type == 'Train':
            prefix = 'train'
        elif dataset_type == 'Test':
            prefix = 'test'
        log_data = unchunk_data(log_data)
        # select sequences from the validation set to visualize the predictions
        n_seq = min(n_seq, len(log_data['input']))
        if len(self.state[prefix+'_vis_seq']) == 0:
            self.state[prefix+'_vis_seq'] = random.sample(range(len(log_data['input'])), n_seq)
        for seq in self.state[prefix+'_vis_seq']:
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
            # ...log a Matplotlib Figure showing the model's predictions on a
            # random mini-batch
            trainer.logger.experiment.add_figure(dataset_type+"/ForceFigs/Actual vs Predicted Forces: Sequence {}".format(seq),
                            fig,
                            global_step=self.state[prefix+'_epoch'] ) #* len(pl_module.train_dataloader())
            if pl_module.hparams['physics_infused']:
                fig = plot_FEE_params(input, output, seq, pl_module.model.metadata_FEE_param_names, pl_module.hparams['unknown_FEE_params'])
                trainer.logger.experiment.add_figure(dataset_type+"/FEEFigs/Predicted FEE Parameters: Sequence {}".format(seq),
                                fig,
                                global_step=self.state[prefix+'_epoch'] )
    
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
        train, val, test, full = create_splits(data_dir=
                                    self.hparams.get("data_dir",'./data/debug_dataset_loader'),
                                    test_fraction = self.hparams.get("test_fraction", 0.3),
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

        self.train_data, self.val_data, self.test_data, self.full_data = self._build_datasets(train, val, test, full)
        self.model = self._build_model()
        self.loss = self._build_loss()
        self.example_input, feat_dim = self.model.get_example_input() # should be example_input_array to make graph work, but forward function needs debugged to deal with tuple input and the pack arg
        self.hparams["feat_dim"] = feat_dim
        self.save_hyperparameters(hparams) # Save again to include feat_dim
        
        self.train_log_data = []
        self.validation_log_data = []
        self.test_log_data = []
    
    def forward(self, input, pack=False):
        if pack:
            input = self.model.pack(input)
        return self.model.forward(input)

    def train_dataloader(self, shuffle=True):
        return DataLoader(self.train_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4), 
                            num_workers=self.hparams.get("num_workers", 16))
    
    def val_dataloader(self, shuffle=False):
        return DataLoader(self.val_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4),
                            num_workers=self.hparams.get("num_workers", 16))
    def test_dataloader(self, shuffle=False):
        return DataLoader(self.test_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4),
                            num_workers=self.hparams.get("num_workers", 16))
    
    def full_dataloader(self, shuffle=False):
        return DataLoader(self.full_data, shuffle=shuffle,
                            batch_size=self.hparams.get("batch_size", 4), 
                            num_workers=self.hparams.get("num_workers", 16))

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        out = self.forward(batch, pack=True)
        out_dict = self.model.unpack_output(out)
        # Is there a better way to do this that doesn't require logging as much data?
        # log_data = {"input": batch, "output": out_dict}
        # self.train_log_data.append(log_data)
        loss, metrics = self.loss(out_dict, batch)

        self.log("Train/Loss/loss", loss,on_step=True, on_epoch=True, prog_bar=True, logger=True)
        for key in metrics:
            self.log(f"Train/Loss/{key}", metrics[key], on_step=True, on_epoch=True, prog_bar=False, logger=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        out = self.forward(batch, pack=True)
        out_dict = self.model.unpack_output(out)
        # Is there a better way to do this that doesn't require logging as much data?
        log_data = {"input": batch, "output": out_dict}
        self.validation_log_data.append(log_data)
        loss, metrics = self.loss(out_dict, batch)
        self.log("Validation/Loss/loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        for key in metrics:
            self.log(f"Validation/Loss/{key}", metrics[key], on_step=True, on_epoch=True, prog_bar=False, logger=True)
        return loss
    
    
    def test_step(self, batch, batch_idx):
        out = self.forward(batch, pack=True)
        out_dict = self.model.unpack_output(out)
        loss, metrics = self.loss(out_dict, batch)
        self.log("Test/Loss/loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        for key in metrics:
            self.log(f"Test/Loss/{key}", metrics[key], on_step=True, on_epoch=True, prog_bar=False, logger=True)
        return loss
    
    def predict_step(self, batch, batch_idx):
        out = self.forward(batch, pack=True)
        out_dict = self.model.unpack_output(out)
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
    def fit(self):
        self._set_seed(self.hparams.get("random_state", 42))
        self._build_trainer()
        # self.logger.log_graph(self)
        self.trainer.fit(self)

    def test(self):
        self._set_seed(self.hparams.get("random_state", 42))
        self._build_trainer()
        self.trainer.test(self)

    def _set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _build_datasets(self, train, val, test, full_data):
        train_data = DozerSoilDataset(train, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        val_data = DozerSoilDataset(val, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        test_data = DozerSoilDataset(test, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        full_data = DozerSoilDataset(full_data, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        return train_data, val_data, test_data, full_data
    
    def _build_transforms(self, data):
        # First compute the mean and std of the training data for normalization
        metadata_transform = TransformMetadata(correct_friction_angles=self.hparams.get("correct_friction_angles", False))
        corrDataset = CorrectDataset(remove_gravity=self.hparams.get("remove_gravity", False)) # should not be inverted later
        data_transform = transforms.Compose([corrDataset, MakePositionRelative()]) 
        train_data_unnorm = DozerSoilDataset(data, metadata_transform=metadata_transform, data_transform=data_transform)
        train_dataloader = DataLoader(train_data_unnorm, batch_size=self.hparams.get("batch_size", 100))
        metadata_FEE_param_names = metadata_transform.get_metadata_FEE_param_names()
        std, mean = batch_std_mean(train_dataloader, metadata_FEE_param_names)
        FEEClipBounds, FEERegBounds, FEERanges = build_FEELimits(metadata_FEE_param_names)
        # Now build the transforms
        if self.hparams.get("add_end2end", False):
            same_norm_keys_dict = {'end2end': {'same_norm_key': 'cuttingForce', 'scale': 0.1}} #TODO: Make this a parameter
        else:
            same_norm_keys_dict = {}
        normalize_transform = NormalizeDozerSoil(mean, std, FEERanges, self.hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict)
        inverse_normalize_transform = InverseNormalize(mean, std, FEERanges, self.hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict)
        data_transform = transforms.Compose([corrDataset, MakePositionRelative(), normalize_transform])
        inverse_data_transform = transforms.Compose([inverse_normalize_transform, MakePositionAbsolute()])
        return metadata_transform, metadata_FEE_param_names, data_transform, inverse_data_transform, normalize_transform, inverse_normalize_transform, FEEClipBounds, FEERegBounds
    
    def _build_loss(self):
        # TODO: Determine if we want more metrics if they should be separate classes or added to this class
        return CuttingForceLoss(self.hparams['physics_infused'], self.hparams['add_end2end'], self.normalize_transform, self.inverse_data_transform,
                                self.FEERegBounds, self.metadata_transform.get_metadata_FEE_param_names(),
                                self.hparams["unknown_FEE_params"])

    def _build_trainer(self):
        # Try catch block to determine if the trainer is already defined
        try:
            hasattr(self, 'trainer')
        except:
            self.trainer_params = self._get_trainer_params()
            self.trainer = pl.Trainer(**self.trainer_params)
        
    
    def _get_trainer_params(self):
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            monitor=self.hparams.get(
                "checkpoint_monitor", "Train/Loss/loss" # TODO: Review this
            ),
            mode=self.hparams.get(
                "checkpoint_monitor_mode", "min"
            ),
            verbose=self.hparams.get("verbose", True)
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
            logger = pl_loggers.TensorBoardLogger(save_dir="./",log_graph=True)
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
        metadata_FEE_param_names = self.metadata_transform.get_metadata_FEE_param_names()
        return DozerSoilPropEstNet(self.hparams['feat_keys'], temp_dataloader, self.hparams['sample_len'],
                        self.hparams['t_reduction'], self.hparams['d_model'], self.hparams['num_heads'],
                        self.hparams['num_layers'], self.hparams['dim_feedforward'],
                        dropout=self.hparams['dropout'], pos_encoding=self.hparams['pos_encoding'],
                        activation=self.hparams['activation'], norm=self.hparams['normalization_layer'],
                        freeze=self.hparams['freeze'], physics_infused=self.hparams['physics_infused'], 
                        metadata_FEE_param_names=metadata_FEE_param_names, unknown_FEE_params=self.hparams['unknown_FEE_params'],
                        NormalizeTransform=self.normalize_transform, InvNormalizeTransform=self.inverse_normalize_transform,
                        FEE_bounds=self.FEEClipBounds, add_end2end=self.hparams['add_end2end'])

if __name__ == '__main__':
    # TODO: Load this from file
    hparams = hparams = {
        # Required hparams
        # Data Parameters
        # "data_dir": './data/record_dataset0', 'correct_friction_angles': True, 'remove_gravity': True,
        # "data_dir": './data/debug_dataset_loader', 'correct_friction_angles': True, 'remove_gravity': True,
        # "data_dir": './data/record_dataset1-FEE_compatible', 'correct_friction_angles': False, , 'remove_gravity': False,
        "data_dir": './data/record_dataset2-FEE_compatible-Qfix', 'correct_friction_angles': False, 'remove_gravity': False,
        'test_fraction': 0.1,
        'soil_type_test_holdout': [None],
        'metadata_norm_method': 'range',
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
        "checkpoint_monitor": "Train/Loss/loss",
        "checkpoint_monitor_mode": "min",
        "early_stop_monitor": "Validation/Loss/loss",
        "early_stop_min_delta": 0.001,
        "early_stop_patience": 50,
        "num_sanity_val_steps": None, # TODO: For debugging long sanity checking
        "log_every_n_steps": 1,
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
        'physics_infused': True,
        'add_end2end': True,
        'unknown_FEE_params': ['c', 'beta', 'phi', 'diff_d', 'delta'],#'c', 'diff_d'],
        # 'unknown_FEE_params': ['phi','beta', 'c', 'delta', 'c_a', 'd', 'gamma', 'Q', 'alpha', 'rho', 'w'], # enabling all to look more like previous config
        # 'unknown_FEE_params': ['beta'],
        'Note': "New dataset without surcharge bug.\
            Try increasing weight of end2end by factor of 10 from .3 to .03 so that loss is comprable with what it was before. hoping this won't make param est worse (145 is baseline)for FEE dataset. log 146\
            Trying phys infused with end2end again on FEE with scaled end2end normalization by 10%. Hope is it will be initialized smaller initially and allow the FEE to converge to the global min for the parameters\
            changed c back to .03, now upping end2end weight xz = .6 from .3 (no improvement. need to try and scale end2end better)\
            Changed end2end z back to 0.2 and doubled c mae reg to .06 - log 141\
            Now upping z end2end to 1. Hoping this helps wiht force offset. Might need to up entire end2end loss or up c reg - log 140\
            Trying to get end2end to work as well as without for FEE dataset. Best run without is 136 where dN_gamma_beta=1, so trying that and setting end2end z weight to .4 - log 139\
            Upping end2end z weight to .4 to compare between this run (138), last run (137 where end2end z was .2) and (133 where dN_gamma_beta was .1)\
            Changing dN_gamma_beta to .5 and enabling end2end with .2 z weight log 137 (minor differences in results from log 133 where en2end z weight was .4 and dN_gamma_beta weight was .1. coverges faster, but end2end z is higher.\
            Testing increasing dN_gamma_beta weight from .1 to 1. noticed that when this went down, phi converged to correct value log 135/136 (overall not huge change in result other than model converges sooner to correct param ests. Possibly reduce a bit?)\
            Disabling end2end to see if the other factors are what is making a difference - log 134\
            Increasing weight of z end2end to .4 to see if that helps est phi correctly. log 133 (not as good as 95)\
            Testing again with FEE dataset. Only things changed are addition of end2end, averaging target force, diff_d_mae weight. (worked ok, but overestimated phi)\
            Reverting changes to phi and delta clipping to see if that allows for better FEE est. of forces. Idea is phi may be larger due to vortex contact stiffness stuff \
            Trying the opposite with end2end reg z from .4 to .05. Idea is z force is really non-FEE like in this dataset so we need end2end to capture it (not helpful changing back t .2) (128 still best)\
            Changing end2end z weight to .4 from .2. Hoping this will allow delta to grow larger while keeping other params closer to their pseudo ground truth values-  log 129 (overall a bit worse, similar param results worse force pred)\
            changing mae weight back to 1. hoping this will allow reg to do a bit more (best yet) log 128\
            Changing z end2end weight to .2 from .1. Hoping to get z contribution lower\
            Testing changing the force prediction to a mean of the last 10 steps. Hope is that this will encourage more even parameter estimates (maybe reduced variance a bit, but not much, qualitatively looks better in roll outs though)\
            changed to 0.3 and now setting z weight of reg to .1 to allow for z contributions on same order of magnitude as x\
            now trying 0.5. trying to find compromise\
            That just regressed to the non-physics infused model. Now try weight 1.0\
            Ok now trying again with end2end recommented in and weight to .01\
            disabling addition of end2end in FEE and now setting weight to very small so loss doesn't affect it\
            debuggin end2end loss - changing weight to 10 to see if it looks the same as before log 118 (not working so disabling addition in fee)\
            Testing end2end with MAE and weight of 1 log 116\
            trying withoug end2end to make sure I didn't break anything log 115\
            debugging adding end2end\
            testing removing diff_d_mse while implementing something else (not terribly helpful, but changing diff_d clip range may help some)\
            Now trying the opposite. Disabling dN_gamma_beta reg (no difference than weight with .1 really)\
            also now trying to up dN_gamma_beta weight from .1 to 1 to see if that will force beta to be more correct and therefore diff_d to be larger (not helpful)\
            lowering diff_d_mse weight to .05 from 1 (may need to change back for other dataset)\
            Going back to physics infused, but lowered clipping for phi and delta to 1.2 - should be log 101\
            Getting baseline for non-physics infused\
            Running physics infused on old dataset with best loss from small FEE dataset. Still using large train and small test set. should be version 99\
            Making sure adding gravity removal option doesn't break anything\
            Trying running without physics to make sure it still works\
            Last run was great. Allowing diff_d to have a bit more leeway by changing to MAE from MSE (overall worse-reverting to MSE)\
            Could try decreasing diff_d_mse weight a bit more, but lets try adding delta back in first.\
            Now reducing the diff_d_mse weight a bit (.05 from .1) to allow for a bit more wiggle.\
            Adding back in diff_d to see if it can help. Hopefully this will make clay look a bit better (It did. overall decent improvement)\
            Trying to get working well for non-cohesive soils. Encourage c to be small by c reg .03, no Nc or phi reg (meant to up it to .3, but set to .03 instead and this is working best so far)\
            Enabling phi reg, but making setpoint 0 to keep phi small with weight of 0.01-for real this time\
            Making z mae weight .2 to see if that helps with phi overestimation now (didn't really hurt, but didn't fix phi)\
            Adding N_c reg with 10 setpoint and 0.1 weight. Turned c reg back to .01. no phi reg (Not much different than phi reg)\
            Re working loss function to be a bit cleaner. Should have same results as last run (84) \
            This is ok, but phi is still too big in some cases. I want to try and see if encouraging c to be small could have a better effect. Disabling phi_mae and setting c weight to .1 from .01 in 80 version 80\
            This phi_mae reg helped, but makes phi too big. making weight 10x less to .01. Just want to encourage it to swap phi for c when selecting values\
            Adding in phi even with dN_gamma_reg made the model confuse phi and c. Trying to encourage phi to be larger in general with .1 weight and target of 1\
            Adding back in phi and leaving dN_gamma_beta reg with .1 weight and scale from last run [-10,10]. Idea is to see if we can get good est. of both of these params when delta and diff_d are not being used\
            Changed scaling to better interpret N_gamma and dN_gamma losses. enabling DN_gamaa reg with weight of .1, but weight logged uses 1 (This seems to do a good job of getting beta to the correct value)\
            Trying with only beta and c. Goal is to see if N_gamma_beta is actually being minimized when sources of error from other params are removed\
            Now trying without phi and adding back in c\
            Disabling dN_gamma_beta to see if that makes the training less noisy. Trying to id source of noise\
            Without c, phi is somewhat over estimated and force loss is not as good as I would like. Trying turning down dN_gamma_beta to .02\
            Trying without c to see if phi is correctly estimated\
            Changed back. No beta mae, c mae reg weight now .02. Trying again\
            Increased c mae reg weight to .05 and decreased beta mae reg to .05\
            Adding back in beta reg with weight .1\
            Adding back in c mae reg. Might try beta next\
            Changing dN_gamma_beta weight to .05. .1 might have been a bit big\
            added max to dN_gamma_beta reg loss(MSE not MAE!) to get rid of huge loss at start of training\
            Making dN_gamma_beta reg weight .001\
            Try getting rid of c MAE reg and letting dN_gamma_beta reg work on its own\
            Trying with dN_gamma_beta reg weight=.01\
            Fixed scaling of N_gamma_beta\
            Trying adding a mae reg on beta with weight 1 (for real this time) (didn't help disabling)\
            trying with diff_d_mse weight set to 0.1. hope is that allowing for more variation in depth will reduce use of c to get higher values. (didn't have a big effect)\
            Adding back in delta\
            Testing adding vel scaling to FEE (made worse)\
            Tuning c MSE reg weight. set to 0.03 now (didn't really help)\
            Added back in c reg, but made it MAE instead of MSE with weight 0.01\
            Trying to establish new baseline with MAE instead of MSE, and param ranges (for phi and c) back to normal TODO:beta\
            Removed c mse loss, replaced force mse loss with mae loss May need to up LR. Trying to see if this helps gravel and sand\
            Switched back to 1, .1 xz mse loss, added c mse reg with weight 0.01 (this helps, but trades off performance for cohesive vs non cohesive soils)\
            Try changing weight of z force back to 1 (didn't help, but might mean I need to up lr or MSE loss weight)\
            Pulling delta back out for now. And trying to change range of phi and c to reduce confusion\
            Adding delta back in... Turned N_gamma_beta back to correct setpoint\
            Testing out setting N_gamma_beta regularization to have higher setpoint...\
            Trying adding cutting force in observations to see if it has an effect at reducing phi-c confusion\
            Lowering N_gamma_beta regularization weight to 0.01\
            Tweaked regularization to use normalized setpoint\
            Debugging adding N_gamma_beta regularization\
            Trying with smaller beta clipping, reg, and ranges to encourage better est. of phi (this didn't help-reverting)\
            Now trying removing delta from unknown params. Idea is to see if phi is estimated better in this case.\
            This may tell us that adding in the vel dependence could help.\
            turning down diff_d_mse weight\
            adding diff_d to see if it has an affect (this has mse reg and range reg)\
            chaning c range to encourge it to be smaller\
            adding c back in now that it is mostly working\
            Tightening bounds/ranges on beta\
            Testing without c to see if phi can be properly \
            Testing with no diff_d (.05 d bounds/range and diff_d_mse with weight=100)\
            Testing without velocities less than 0.3 and only .1 test, .1 val, with no clay hold out\
            Testing out modifications to regularization and force zeroing related to d anyway. \
            Added d clipping in FEE, stop regularization for d<0 \
            Returning to old clip, batch, lr. - \
            Testing with new FEE dataset. starting with log 21. Main changes: fixed test/train split, fixed Q*w issue, clay test holdout, gravity removed in dataset, \
            friction angles fixed in dataset, (forgot to add increased delta to get z forces, FEE_compatible dataset with no particles, some grad clip/batch size/lr tuning"
    }

    task = ['eval', 'train'] # ['train', 'test', 'eval']
    checkpoint_path = None
    # checkpoint_path = "./lightning_logs/version_9/checkpoints/epoch=93-step=29892.ckpt" # with diff_d
    # checkpoint_path = "./lightning_logs/version_10/checkpoints/epoch=95-step=30528.ckpt" # no diff_d
    # checkpoint_path = "./lightning_logs/version_11/checkpoints/epoch=68-step=21942.ckpt" # diff_d, no gravel
    # checkpoint_path = "./lightning_logs/version_19/checkpoints/epoch=91-step=5888.ckpt" # diff_d, no clay, q fixed, grad clip tuning
    # checkpoint_path = "./lightning_logs/version_25/checkpoints/epoch=95-step=3552.ckpt" # new FEE dataset
    # checkpoint_path = "./lightning_logs/version_29/checkpoints/epoch=64-step=2275.ckpt" # possibly before beta glitch, no diffd or c
    # checkpoint_path = './lightning_logs/version_43/checkpoints/epoch=93-step=3290.ckpt' # with delta and ngamma_beta reg
    checkpoint_path = './lightning_logs/version_55/checkpoints/epoch=47-step=1680.ckpt' # with vel scaling
    
    dz = None

    if 'train' in task:
        dz = DozerSoilPropEstModel(hparams)
        dz.fit()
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
            dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path, data_dir=hparams['data_dir'], disable_logging=False) # Loading data_dir instead for debugging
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

        if hparams['physics_infused']:
            est_FEE_params_dict, vx_FEE_params_dict = extract_FEE_vs_rd(dz, preds)

            plot_FEE_param_preds(est_FEE_params_dict, vx_FEE_params_dict)
            plot_FEE_force_vs_rd(est_FEE_params_dict, vx_FEE_params_dict, d=0.1, Q=0.0)
            plt.show()

    # plot_prediction(input, output, seq)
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