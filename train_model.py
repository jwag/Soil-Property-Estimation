import os
import random
from torch import optim, nn, Tensor, torch
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor, transforms
import lightning.pytorch as pl
from lightning.pytorch import loggers as pl_loggers
import matplotlib.pyplot as plt
import numpy as np
from import_dataset import create_splits, batch_std_mean, build_FEELimits, \
                                        DozerSoilDataset, \
                                        NormalizeDozerSoil, InverseNormalize,\
                                        MakePositionRelative, MakePositionAbsolute, \
                                        TransformMetadata
from DozerSoilPropEstNet import DozerSoilPropEstNet, CuttingForceLoss
import warnings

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
        log_data = self.unchunk_data(log_data)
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
            
            fig = self.plot_prediction(input, output, seq)
            # ...log a Matplotlib Figure showing the model's predictions on a
            # random mini-batch
            trainer.logger.experiment.add_figure(dataset_type+"/ForceFigs/Actual vs Predicted Forces: Sequence {}".format(seq),
                            fig,
                            global_step=self.state[prefix+'_epoch'] ) #* len(pl_module.train_dataloader())
            if pl_module.hparams['physics_infused']:
                fig = self.plot_FEE_params(pl_module, input, output, seq)
                trainer.logger.experiment.add_figure(dataset_type+"/FEEFigs/Predicted FEE Parameters: Sequence {}".format(seq),
                                fig,
                                global_step=self.state[prefix+'_epoch'] )
    
    def on_val_batch_end(self, trainer, pl_module):
        self.state['val_batch'] += 1
    
    def on_val_batch_end(self, trainer, pl_module):
        self.state['train_batch'] += 1

    def plot_prediction(self, input, output, seq):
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
    
    def plot_FEE_params(self, plmodule, input, output, seq):
        metadata_FEE_param_names = plmodule.model.metadata_FEE_param_names
        params = input['metadata']['FEE_params'].detach().cpu() # Already renormalized
        unknown_FEE_params = plmodule.hparams['unknown_FEE_params']
        est_params = output['metadata']['FEE_params'].detach().cpu()
        pred_step = output['step'].detach().cpu()
        # Create figure with subplot for each parameter
        fig, axs = plt.subplots(len(unknown_FEE_params), 1, sharex=True)
        fig.suptitle('FEE Parameters: Sequence {}'.format(seq))
        for i, param_name in enumerate(unknown_FEE_params):
            if param_name != 'beta': # We don't have an actual ground truth beta
                if param_name == 'diff_d':
                    j = metadata_FEE_param_names.index('d')
                else:
                    j = metadata_FEE_param_names.index(param_name)
                # TODO: Take a look at get_known_FEE_params to figure out if shuffling is problematic there... reivew all of this...
                axs[i].plot(pred_step, params[:,j], label='Psuedo-Truth', color='g')
            if param_name == 'diff_d':
                est_val = est_params[:,i] + params[:,metadata_FEE_param_names.index('d')]
                ylabel = 'd'
            else:
                est_val = est_params[:,i]
                ylabel = param_name
            axs[i].plot(pred_step, est_val, label='Estimated', color='b')
            axs[i].set_ylabel(ylabel)
            axs[-1].set_xlabel('Step')
        fig.set_size_inches(8, 6)
        return fig
        
    
    # Combine data together that was originally part of the same sequence
    # This assumes that the data is in the same order. i.e. shuffle=False in the dataloader
    # although this is not strictly necessary
    def unchunk_data(self, data):
        inputs = data[0]['input']
        outputs = data[0]['output']
        current_seq= inputs['metadata']['filename'][0]
        current_chunk = inputs['metadata']['chunk'][0]-1
        in_keys = list(inputs.keys())
        del in_keys[in_keys.index('metadata')]
        out_keys = list(outputs.keys())
        del out_keys[out_keys.index('metadata')]
        in_metadata_keys = list(inputs['metadata'].keys())
        out_metadata_keys = list(outputs['metadata'].keys())
        input_new = [{}]
        output_new = [{}]

        # For cleaning up the logic below
        # will insert a sample from input and output into the new sequence
        # Modifies input_new and output_new in place
        def add_sample(input, output, batch_idx):
            add_seq_len = len(input[in_keys[0]][batch_idx])
            if input_new[-1] == {}: # This is the first sample in the sequence
                for key in in_keys:
                    input_new[-1][key] = input[key][batch_idx]
                for key in out_keys:
                    output_new[-1][key] = torch.unsqueeze(output[key][batch_idx], dim=0)
                output_new[-1]['step'] = torch.tensor([add_seq_len], dtype=torch.float32)
                input_new[-1]['metadata'] = {}
                for key in in_metadata_keys:
                    inp = input['metadata'][key][batch_idx]
                    if key == 'chunk' or key =='FEE_params':
                        inp = torch.unsqueeze(inp,dim=0)
                    input_new[-1]['metadata'][key] = inp
                output_new[-1]['metadata'] = {}
                for key in out_metadata_keys:
                    out = output['metadata'][key][batch_idx]
                    if key == 'chunk' or key == 'FEE_params':
                        out = torch.unsqueeze(out,dim=0)
                    output_new[-1]['metadata'][key] = out
            else:
                for key in in_keys:
                    input_new[-1][key] = torch.cat((input_new[-1][key], input[key][batch_idx]))
                for key in out_keys:
                    # Output format is (batch, features) not (batch, seq, features) so need to use unsqueeze before cat
                    output_new[-1][key] = torch.cat((output_new[-1][key], torch.unsqueeze(output[key][batch_idx], dim=0)))
                output_new[-1]['step'] = torch.cat((output_new[-1]['step'], torch.unsqueeze(output_new[-1]['step'][-1],dim=0)+add_seq_len))
                input_new[-1]['metadata']['chunk'] = torch.cat((input_new[-1]['metadata']['chunk'], torch.unsqueeze(input['metadata']['chunk'][batch_idx],dim=0)))
                if 'FEE_params' in in_metadata_keys:
                    input_new[-1]['metadata']['FEE_params'] = torch.cat((input_new[-1]['metadata']['FEE_params'], torch.unsqueeze(input['metadata']['FEE_params'][batch_idx],dim=0)))
                if 'FEE_params' in out_metadata_keys:
                    output_new[-1]['metadata']['FEE_params'] = torch.cat((output_new[-1]['metadata']['FEE_params'], torch.unsqueeze(output['metadata']['FEE_params'][batch_idx],dim=0)))
                if input['metadata']['normalized'][batch_idx] != input_new[-1]['metadata']['normalized']:
                    raise ValueError('Inconsistent normalization within input data chunks')
                if output['metadata']['normalized'][batch_idx] != output_new[-1]['metadata']['normalized']:
                    raise ValueError('Inconsistent normalization within output data chunks')
                
            # TODO: Also give output chunk here. Maybe need to add this in the pack function and in the concatenation above
            # output_new[-1]['metadata']['chunk'] = input_new[-1]['metadata']['chunk']
        
        for batch in data: # loop through batches
            input = batch['input']
            output = batch['output']
            for i in range(len(input['position'])): # loop through samples in batch
                # This is the next element in the sequence
                next_chunk = input['metadata']['chunk'][i]
                next_seq = input['metadata']['filename'][i]
                if next_seq == current_seq and next_chunk == current_chunk+1:
                    # This is the next chunk or first chunk in the sequence
                    # Add the data to the current sequence
                    pass
                elif next_chunk > current_chunk+1:
                    warnings.warn('Data is not sampled sequentially! Turn off shuffle in the dataloader')
                    # Starting new seqeunce for this new chunk enven though it doesn't start at 0
                    input_new.append({})
                    output_new.append({})
                else:
                    # This is a new sequence
                    input_new.append({})
                    output_new.append({})
                add_sample(input, output, i)
                current_chunk = next_chunk
                current_seq = next_seq
        return {'input':input_new, 'output':output_new}
    
    def load_state_dict(self, state_dict):
        self.state.update(state_dict)

    def state_dict(self):
        return self.state.copy()


# define the LightningModule
class DozerSoilPropEstModel(pl.LightningModule):
    def __init__(self, hparams):
        for data_key in ["data_dir", "feat_keys"]:
            if data_key not in hparams.keys():
                raise KeyError(
                    f"{data_key} is a required hparam in this model"
                )
        super(DozerSoilPropEstModel,self).__init__()
        self.save_hyperparameters(hparams)
        train, val, test = create_splits(data_dir=
                                    self.hparams.get("data_dir",'./data/debug_dataset_loader'))
        
        # Annoying long number of return args. IDK if this is the best way to make this clean
        transforms = self._build_transforms(train)
        self.metadata_transform = transforms[0]
        self.data_transform = transforms[1]
        self.inverse_data_transform = transforms[2]
        self.normalize_transform = transforms[3]
        self.inverse_normalize_transform = transforms[4]
        self.FEEBounds = transforms[5]

        self.train_data, self.val_data, self.test_data = self._build_datasets(train, val, test)
        self.trainer_params = self._get_trainer_params()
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

    def train_dataloader(self):
        return DataLoader(self.train_data, shuffle=True,
                            batch_size=self.hparams.get("batch_size", 4), 
                            num_workers=self.hparams.get("num_workers", 16))
    
    def val_dataloader(self):
        return DataLoader(self.val_data, shuffle=False,
                            batch_size=self.hparams.get("batch_size", 4),
                            num_workers=self.hparams.get("num_workers", 16))
    def test_dataloader(self):
        return DataLoader(self.test_data, shuffle=False,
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
        self.trainer = pl.Trainer(**self.trainer_params)
        # self.logger.log_graph(self)
        self.trainer.fit(self)

    def test(self):
        self._set_seed(self.hparams.get("random_state", 42))
        # Try catch block to determine if the trainer is already defined
        try:
            hasattr(self, 'trainer')
        except:
            self.trainer = pl.Trainer(**self.trainer_params)
        self.trainer.test(self)

    def _set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _build_datasets(self, train, val, test):
        train_data = DozerSoilDataset(train, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        val_data = DozerSoilDataset(val, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        test_data = DozerSoilDataset(test, metadata_transform=self.metadata_transform, data_transform=self.data_transform)
        return train_data, val_data, test_data
    
    def _build_transforms(self, data):
        # First compute the mean and std of the training data for normalization
        metadata_transform = TransformMetadata(correct_friction_angles=self.hparams.get("correct_friction_angles", True))
        data_transform = transforms.Compose([MakePositionRelative()]) 
        train_data_unnorm = DozerSoilDataset(data, metadata_transform=metadata_transform, data_transform=data_transform)
        train_dataloader = DataLoader(train_data_unnorm, batch_size=self.hparams.get("batch_size", 100))
        metadata_FEE_param_names = metadata_transform.get_metadata_FEE_param_names()
        std, mean = batch_std_mean(train_dataloader, metadata_FEE_param_names)
        FEEBounds, FEERanges = build_FEELimits(metadata_FEE_param_names)
        # Now build the transforms
        normalize_transform = NormalizeDozerSoil(mean, std, FEERanges, self.hparams.get("metadata_norm_method", "range"))
        inverse_normalize_transform = InverseNormalize(mean, std, FEERanges, self.hparams.get("metadata_norm_method", "range"))
        data_transform = transforms.Compose([MakePositionRelative(), normalize_transform])
        inverse_data_transform = transforms.Compose([inverse_normalize_transform, MakePositionAbsolute()])
        return metadata_transform, data_transform, inverse_data_transform, normalize_transform, inverse_normalize_transform, FEEBounds
    
    def _build_loss(self):
        # TODO: Determine if we want more metrics if they should be separate classes or added to this class
        return CuttingForceLoss(self.hparams['physics_infused'], self.normalize_transform, self.inverse_data_transform,
                                self.FEEBounds, self.metadata_transform.get_metadata_FEE_param_names(),
                                self.hparams["unknown_FEE_params"])
    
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
        tb_logger = pl_loggers.TensorBoardLogger(save_dir="./",log_graph=True)
        fig_callback = FigureCallback()

        trainer_params = {
            "callbacks": [checkpoint_callback, early_stop_callback, model_summary_callback, fig_callback],
            "accumulate_grad_batches": self.hparams.get(
                "accumulate_grad_batches", 1
            ),
            "logger": tb_logger,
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
                        FEE_bounds=self.FEEBounds)

if __name__ == '__main__':
    # TODO: Load this from file
    hparams = hparams = {
        # Required hparams
        "data_dir": './data/record_dataset0',
        # "data_dir": './data/debug_dataset_loader',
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
        'unknown_FEE_params': ['phi', 'c', 'delta', 'beta', 'diff_d'],
        # 'unknown_FEE_params': ['phi','beta', 'c', 'delta', 'c_a', 'd', 'gamma', 'Q', 'alpha', 'rho', 'w'], # enabling all to look more like previous config
        # 'unknown_FEE_params': ['beta'],
        # Data Parameters
        'correct_friction_angles': True,
        'metadata_norm_method': 'range',
        'Note': "diff_d relu reg only (no mse). Also increasing reg weight for all invalidate mse params. Hope is to get params to be valid more quickly. Running again with physics enabled. Getting some baselines."
    }
    dz = DozerSoilPropEstModel(hparams)
    dz.fit()

    # checkpoint_path = "./lightning_logs/version_0/checkpoints/epoch=12-step=4134.ckpt"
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