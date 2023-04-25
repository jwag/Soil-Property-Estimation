import os
import random
from torch import optim, nn, Tensor, torch
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor, transforms
import lightning.pytorch as pl
import matplotlib.pyplot as plt
import numpy as np
from import_dataset import create_splits, DozerSoilDataset, NormalizeDozerSoil, InverseNormalize, TransformDozerSoil, TransformMetadata, batch_std_mean
from DozerSoilPropEstNet import DozerSoilPropEstNet, TSTransformerEncoderClassiregressor


# define the LightningModule
class DozerSoilPropEstModel(pl.LightningModule):
    def __init__(self, hparams):
        for data_key in ["data_dir" ]:
            if data_key not in hparams.keys():
                raise KeyError(
                    f"{data_key} is a required hparam in this model"
                )
        super(DozerSoilPropEstModel,self).__init__()
        self.save_hyperparameters(hparams)
        self.trainer_params = self._get_trainer_params()
        # self.example_input_array = torch.Tensor(32, 1, 28, 28) # Consider adding this later for debugging
        train, val, test = create_splits(data_dir=
                                    self.hparams.get("data_dir",'./data/debug_dataset_loader'))
        self.metadata_transform, self.data_transform , self.inverse_normalize = self._build_transforms(train)
        self.train_data, self.val_data, self.test_data = self._build_datasets(train, val, test)
        # self. = data.labels_df.shape[1]  # dimensionality of labels
        # feat_dim = data.X_train.shape[2]  # dimensionality of features
        # TODO: Remove this later
        # Override the dataloaders with the MNIST dataset
        # setup data
        # self.mnist_dataset = MNIST(os.getcwd(), download=True, transform=ToTensor())

        self.model = self._build_model()
        self.train_loss_fn, self.val_loss_fn = self._build_loss()

    def train_dataloader(self):
        # TODO: Remove this later
        # Override the dataloaders with the MNIST dataset
        # return DataLoader(torch.utils.data.Subset(self.mnist_dataset, range(len(self.mnist_dataset))))
        return DataLoader(self.train_data, shuffle=True,
                            batch_size=self.hparams.get("batch_size", 4), 
                            num_workers=self.hparams.get("num_workers", 16))
    
    def val_dataloader(self):
        # TODO: Remove this later
        # Override the dataloaders with the MNIST dataset
        #TODO: somehow only use part of dataset because it takes forever...
        # return DataLoader(torch.utils.data.Subset(self.mnist_dataset, range(1000,2000)),batch_size=4)
        return DataLoader(self.val_data, shuffle=False,
                            batch_size=self.hparams.get("batch_size", 4),
                            num_workers=self.hparams.get("num_workers", 16))
    def test_dataloader(self):
        # TODO: Remove this later
        # Override the dataloaders with the MNIST dataset
        # return DataLoader(torch.utils.data.Subset(self.mnist_dataset, range(2000,3000)),batch_size=4)
        return DataLoader(self.test_data, shuffle=True,
                            batch_size=self.hparams.get("batch_size", 4),
                            num_workers=self.hparams.get("num_workers", 16))

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        # x, y = batch
        # x = x.view(x.size(0), -1)
        # z = self.model.encoder(x)
        # x_hat = self.model.decoder(z)
        # # TODO: Make this loss function part of the NN class or this class
        # loss = nn.functional.mse_loss(x_hat, x)
        # # Logging to TensorBoard (if installed) by default
        # self.log("train_loss", loss)
        out = self.model.forward(batch)
        # Use final measured force as the target. Not sure what I should be do though
        # TODO: instead of doing the extraction here, do it in the self.loss_fn
        loss = self.train_loss_fn(out, batch['cuttingForce'][:,-1,:])*10

        self.log("train_loss", loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        # x, y = batch
        # x = x.view(x.size(0), -1)
        # x_hat = self.model(x)
        # loss = nn.functional.mse_loss(x_hat, x)
        # self.log("val_loss", loss)
        # # TODO: Possibly return dictionary with multiple losses
        # return loss
        out = self.model.forward(batch)
        # Use final measured force as the target. Not sure what I should be do though
        loss = self.train_loss_fn(out, batch['cuttingForce'][:,-1,:])
        truth = {'cuttingForce': batch['cuttingForce'][:,-1,:]}
        pred = {'cuttingForce': out}
        truth = self.inverse_normalize(truth)
        pred = self.inverse_normalize(pred)
        loss_N = self.val_loss_fn(pred['cuttingForce'], truth['cuttingForce'])
        loss_Nx = self.val_loss_fn(pred['cuttingForce'][:,0], truth['cuttingForce'][:,0])
        loss_Nz = self.val_loss_fn(pred['cuttingForce'][:,1], truth['cuttingForce'][:,1])

        self.log("val_loss", loss)
        self.log("val_loss_N", loss_N)
        self.log("val_loss_Nx", loss_Nx)
        self.log("val_loss_Nz", loss_Nz)
        return loss
    
    
    def test_step(self, batch, batch_idx):
        # x, y = batch
        # x = x.view(x.size(0), -1)
        # x_hat = self.model(x)
        # loss = nn.functional.mse_loss(x_hat, x)
        # self.log("test_loss", loss)
        # # TODO: Possibly return dictionary with multiple losses
        # return loss
        out = self.model.forward(batch)
        # Use final measured force as the target. Not sure what I should be do though
        loss = self.train_loss_fn(out, batch['cuttingForce'][:,-1,:])
        truth = {'cuttingForce': batch['cuttingForce'][:,-1,:]}
        pred = {'cuttingForce': out}
        truth = self.inverse_normalize(truth)
        pred = self.inverse_normalize(pred)
        loss_N = self.val_loss_fn(pred['cuttingForce'], truth['cuttingForce'])
        loss_Nx = self.val_loss_fn(pred['cuttingForce'][:,0], truth['cuttingForce'][:,0])
        loss_Nz = self.val_loss_fn(pred['cuttingForce'][:,1], truth['cuttingForce'][:,1])

        self.log("test_loss", loss)
        self.log("test_loss_N", loss_N)
        self.log("test_loss_Nx", loss_Nx)
        self.log("test_loss_Nz", loss_Nz)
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
        data_transform = TransformDozerSoil()
        train_data_unnorm = DozerSoilDataset(data, metadata_transform=metadata_transform, data_transform=data_transform)
        train_dataloader = DataLoader(train_data_unnorm, batch_size=self.hparams.get("batch_size", 100))
        std, mean = batch_std_mean(train_dataloader)
        data_transform = transforms.Compose([TransformDozerSoil(), NormalizeDozerSoil(mean, std)])
        inverse_normalize = transforms.Compose([InverseNormalize(mean, std)])
        return metadata_transform, data_transform, inverse_normalize
    
    def _build_loss(self):
        train_loss = nn.MSELoss()
        val_loss = nn.L1Loss()
        return train_loss, val_loss
    
    def _get_trainer_params(self):
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            monitor=self.hparams.get(
                "checkpoint_monitor", "train_loss" # TODO: Review this
            ),
            mode=self.hparams.get(
                "checkpoint_monitor_mode", "min"
            ),
            verbose=self.hparams.get("verbose", True)
        )

        early_stop_callback = pl.callbacks.EarlyStopping(
            monitor=self.hparams.get(
                "early_stop_monitor", "val_loss" # TODO: Revisit this
            ),
            min_delta=self.hparams.get(
                "early_stop_min_delta", 0.001
            ),
            patience=self.hparams.get(
                "early_stop_patience", 3
            ),
            verbose=self.hparams.get("verbose", True),
        )

        model_summary_callback = pl.callbacks.ModelSummary(max_depth=-1)
        device_stats_callback = pl.callbacks.DeviceStatsMonitor()
        # TODO: Add profiler later when optimizing: https://lightning.ai/docs/pytorch/stable/tuning/profiler_basic.html


        trainer_params = {
            "callbacks": [checkpoint_callback, early_stop_callback, model_summary_callback, device_stats_callback],
            "accumulate_grad_batches": self.hparams.get(
                "accumulate_grad_batches", 1
            ),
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
        return DozerSoilPropEstNet(self.hparams['feat_keys'], self.hparams['feat_dim'], self.hparams['sample_len'],
                        self.hparams['t_reduction'], self.hparams['d_model'], self.hparams['num_heads'],
                        self.hparams['num_layers'], self.hparams['dim_feedforward'],
                        dropout=self.hparams['dropout'], pos_encoding=self.hparams['pos_encoding'],
                        activation=self.hparams['activation'], norm=self.hparams['normalization_layer'],
                        freeze=self.hparams['freeze'])

if __name__ == '__main__':
    # TODO: Load this from file
    hparams = hparams = {
        # Required hparams
        "data_dir": './data/record_dataset0',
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
        "early_stop_patience": 3,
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
        'feat_keys': ['position', 'velocity', 'action', 'surchargeForce'],
        'feat_dim': 10,
        'sample_len': 60,
        't_reduction': 6,
        # Data Parameters
        'correct_friction_angles': True
    }
    # dz = DozerSoilPropEstModel(hparams)
    # dz.fit()

    checkpoint_path = "./lightning_logs/version_12/checkpoints/epoch=7-step=2544.ckpt"
    dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path)
    dz.test()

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