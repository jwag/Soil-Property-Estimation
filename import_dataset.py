import os
from torch.utils.data import Dataset
import numpy as np
from sklearn.model_selection import train_test_split
import math
from torch.utils.data import DataLoader

def create_splits(data_dir ='./data/record_dataset0', test_fraction = 0.3, soil_type_test_holdout=['Gravel']):
    dataset = np.array([])
    test_data = np.array([])
    stratify_classes = np.array([])
    files = os.listdir(data_dir)
    N = len(files)
    print_update = 0
    # loop through all files in the directory with index using enumerate
    for i, x in enumerate(files):
        completion_percent = i/N
        if completion_percent >= print_update:
            print_update += 0.1
            print("Loading file: {}/{} = {}%".format(i, N, completion_percent*100))
        if x.endswith(".npz"):
            fpath = os.path.join(data_dir, x)
            data = np.load(fpath, allow_pickle=True)
            metadata = data['metadata'][()]
            data_dict = {key: data[key] for key in data.keys()}
            # Hold out all gravel data for testing
            if np.any(metadata['soil_type'] == soil_type_test_holdout):
                test_data = np.append(test_data, data_dict)
            else:
                dataset = np.append(dataset, data_dict)
                # stratify_string = "{}-{}-{:.2f}-{:.2f}".format(metadata['soil_type'], metadata['relative_density'], data['action'][1,0], data['action'][1,2])
                stratify_string = "{}-{}".format(metadata['soil_type'], metadata['relative_density'])
                stratify_classes = np.append(stratify_classes, stratify_string)
            #     print(stratify_string)
            # print("Recording Configuration - soil type: {}, relative density: {}, forward velocity: {}, depth command:{}, ".\
            #     format(metadata['soil_type'], metadata['relative_density'], data['action'][1,0], data['action'][1,2]))
            
    # Split dataset into test and train. Test also includes all gravel data
    # To get a desired test train split do this
    holdout_fraction = len(test_data)/(len(dataset)+len(test_data))
    test_size = (test_fraction - holdout_fraction)/(1-holdout_fraction)
    train_dataset, test_dataset, train_strat, test_strat = train_test_split(dataset, stratify_classes, test_size=test_size, stratify=stratify_classes, random_state=1)
    test_dataset = np.append(test_dataset, test_data)
    # Now split the train into train and validation
    train_dataset, val_dataset, train_strat, val_strat = train_test_split(train_dataset, train_strat, test_size=0.1, stratify=train_strat, random_state=1)
    total_size = len(train_dataset) + len(val_dataset) + len(test_dataset)
    print("Total Dataset Size: {}".format(total_size))
    print("Fraction of Full Dataset - train: {:.2f}, test: {:.2f}, val: {:.2f}".format(len(train_dataset)/total_size, len(test_dataset)/total_size, len(val_dataset)/total_size))

    return train_dataset, val_dataset, test_dataset

class DozerSoilDataset(Dataset):
    def __init__(self, dataset, metadata_transform=None, depth_transform=None):
        self.dataset = dataset
        self.metadata_transform = metadata_transform
        self.depth_transform = depth_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        data = self.dataset[idx].copy()
        # Apply Transforms
        # TODO: Decide if this is the location to do normalization of data or if this should be done elsewhere
        # Convert metadata entry to dictionary not object
        data['metadata'] = data['metadata'][()]
        if self.metadata_transform: # TODO: add metadata transform that performs atan on phi and delta
            data['metadata'] = self.metadata_transform(data['metadata'])
        if self.depth_transform:
            data['depth'] = self.depth_transform(data['depth'])
        
        # # Observations
        # position = self.dataset[idx]['position']
        # velocity = self.dataset[idx]['velocity']
        # depth = self.dataset[idx]['depth']
        # surcharge_force = self.dataset[idx]['surchargeForce'] # Q

        # # Metadata treated as input to model
        # # TODO: Only use subset of these values for training and estimate the others implicitly through the Pysics Infused NN
        # metadata = self.dataset[idx]['metadata'][()]
        # phi = math.atan(metadata['soil_internal_friction_angle'])  # TODO: Modify metadata to use atan
        # c = metadata['soil_cohesion']
        # gamma = metadata['soil_moist_unit_weight']
        # delta = math.atan(metadata['soil_tool_friction_angle']) # TODO: Modify metadata to use atan
        # c_a = metadata['soil_tool_adhesion']
        # alpha = 0.0
        # rho = (90-metadata['blade_angle_deg'])*math.pi/180
        # w = metadata['tool_width']
        # soil_surface_height = metadata['cut_depth_offset']

        # # Actions
        # action = self.dataset[idx]['action']

        # # Regressors
        # cuttingforce = self.dataset[idx]['cuttingForce']

        # TODO: Add transform for fixing particle_config. Should be 'Disable Merging' not False. This was a bug in the data collection
        return data
    
if __name__ == '__main__':
    train, val, test = create_splits(data_dir='./data/debug_dataset_loader')
    train_data = DozerSoilDataset(train)
    ind = 0
    train_dataloader = DataLoader(train_data, batch_size=3, shuffle=True)
    train_features= next(iter(train_dataloader))
    debug = true
