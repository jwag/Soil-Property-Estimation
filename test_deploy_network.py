from train_model import DozerSoilPropEstModel
import numpy as np
from import_dataset import load_file
import copy
import time
import timeit
import torch

def load_model_and_data(single=True, GPU=False):
    checkpoint_path = './lightning_logs/Elevation-Mapping1-phys_inf/lightning_logs/version_42/checkpoints/last.ckpt'
    dz = DozerSoilPropEstModel.load_from_checkpoint(checkpoint_path, mode='deploy')
    if GPU:
        dz.to('cuda')
        dz.model = dz.model.to('cuda')

    # Get data for testing the deployment
    data_dir = './data_mapping/EM_Dataset_July27'
    filename = 'EM_FEEv1_soil-Loam_rd-20_depth-0.3_vel-0.99_2024-07-27--2341.14.npz'
    data = [load_file(data_dir, filename)]
    if single:
        data[0]['em_metadata'] = data[0]['em_metadata'][0:1]
        # Test removing all the metadata params
        metadata_keys = list(data[0]['metadata'].keys())
        for key in metadata_keys:
            # remove the data from the dictionary
            del data[0]['metadata'][key]
    return dz, data

def run_deploy_dataloader(dz, data, single=True, print_metadata=False):
    dataset = dz.deploy_dataset(data)
    dataloader = dz.deploy_dataloader(dataset)
    # # TODO: Possibly move to gpu?
    for i, batch in enumerate(dataloader):
        # print(i)
        # Maybe have deploy step return requested parameters... Could include known and estimated parameters if we want
        # TODO: Moving to GPU should be handled in the dataloader instead of here
        if dz.device.type == 'cuda':
            for key in batch:
                if type(batch[key]) == torch.Tensor:
                    batch[key] = batch[key].to(dz.device)
                elif type(batch[key]) == dict:
                    for key2 in batch[key]:
                        if type(batch[key][key2]) == torch.Tensor:
                            batch[key][key2] = batch[key][key2].to(dz.device)
        metadata = dz.deploy_step(batch)
        if print_metadata:
            print(metadata)

def time_deploy_dataloader(single=True, GPU=False):
    setup = '''
from __main__ import run_deploy_dataloader
from __main__ import load_model_and_data
# Load model and data
dz, data = load_model_and_data(single={}, GPU={})
    '''.format(single, GPU)
    stmt = '''
run_deploy_dataloader(dz, data, single={})
    '''.format(single)
    print("Time elapsed with timeit: ")
    print(timeit.repeat(setup=setup, stmt=stmt, number=1, repeat=10))


if __name__ == "__main__":
    # Load model and data
    print("Running on CPU: ")
    dz, data = load_model_and_data(single=True, GPU=False)
    start = time.time()
    run_deploy_dataloader(dz, data, single=True, print_metadata=True)
    end = time.time()
    print('Time elapsed: ', end-start)
    time_deploy_dataloader(single=True, GPU=False)

    # print("Running on GPU: ")
    # dz, data = load_model_and_data(single=True, GPU=True)
    # start = time.time()
    # run_deploy_dataloader(dz, data, single=True)
    # end = time.time()
    # print('Time elapsed: ', end-start)
    # time_deploy_dataloader(single=True, GPU=True)

    