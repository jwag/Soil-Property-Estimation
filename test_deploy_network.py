from train_model import DozerSoilPropEstModel
import numpy as np
from import_dataset import load_file

if __name__ == "__main__":

    checkpoint_path = './lightning_logs/Elevation-Mapping1-phys_inf/lightning_logs/version_42/checkpoints/last.ckpt'
    dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path, mode='deploy')

    # Get data for testing the deployment
    data_dir = './data_mapping/EM_Dataset_July27'
    filename = 'EM_FEEv1_soil-Loam_rd-20_depth-0.3_vel-0.99_2024-07-27--2341.14.npz'
    data = [load_file(data_dir, filename)]
    dataloader = dz.deploy_dataloader(data)
    # TODO: Possibly move to gpu?
    for i, batch in enumerate(dataloader):
        print(i)
        # Maybe have deploy step return requested parameters... Could include known and estimated parameters if we want
        # TODO: Change to numpy from torch. Or maybe cupy? If we could keep on the GPU...
        metadata = dz.deploy_step(batch)
        print(metadata)
    print('debug')