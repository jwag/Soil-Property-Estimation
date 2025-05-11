import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from sklearn.model_selection import train_test_split
import math
import warnings
import copy
from FEE import FEE, get_FEE_transform
from scipy.spatial.transform import Rotation

# Defining here because I'm not sure where else to put it
metadata_FEE_param_names = ['phi', 'c', 'gamma', 'delta', 'c_a', 'alpha',
                            'rho', 'w', 'Q', 'd', 'beta', 'vx', 'vz', 's_q']
metadata_FEE_param_names.sort() # Sort the list so that it is always in the same order and sort can be used elsewhere

# Useful for decoding the metadata tensor into the params in the FEE network
def get_metadata_FEE_param_names():
    return metadata_FEE_param_names.copy()

def load_file(data_dir, filename, remove_keys=['depth', 'lidar_rear', 'lidar_front'], EM_data=True):
    fpath = os.path.join(data_dir, filename)
    data = np.load(fpath, allow_pickle=True)
    keys = list(data.keys())
    # Remove keys that are not needed for training
    for key in remove_keys:
        if key in keys:
            del keys[keys.index(key)]
    data_dict = {key: data[key] for key in keys}

    # if not EM_data:
        # Throw out data where forward velocity is too low and relative density is too high
        # TODO: Possibly remove this
        # CTLREVIEW - Disabling for now, but may need a similar check for the CTL data in the future
        # if data['action'][1,0] < 0.3:
        #     return None
    
    metadata = data_dict['metadata'][()]
    # Add in original file name for tracking later on
    metadata['filename'] = filename
    # Convert metadata entry to dictionary not object
    data_dict['metadata'] = metadata
    if EM_data:
        em_metadata = data_dict['em_metadata'][()]
        data_dict['em_metadata'] = em_metadata
    
    return data_dict

def create_splits(data_dir ='./data/record_dataset0', test_fraction = 0.3, val_fraction_of_train=0.1, soil_type_test_holdout=['Clay'], remove_keys=['depth', 'lidar_rear', 'lidar_front'], EM_data=False):
    if type(soil_type_test_holdout) is not list:
        raise ValueError('soil_type_test_holdout must be a list')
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
            data_dict = load_file(data_dir, x, remove_keys=remove_keys, EM_data=EM_data)
            if data_dict is None:
                continue
            # Hold out all some soil types for testing
            if data_dict['metadata']['soil_type'] in soil_type_test_holdout:
                test_data = np.append(test_data, data_dict)
            else:
                dataset = np.append(dataset, data_dict)
                # stratify_string = "{}-{}-{:.2f}-{:.2f}".format(metadata['soil_type'], metadata['relative_density'], data['action'][1,0], data['action'][1,2])
                # stratify_string = "{}-{}".format(metadata['soil_type'], metadata['relative_density'])
                stratify_string = "{}".format(data_dict['metadata']['soil_type'])
                stratify_classes = np.append(stratify_classes, stratify_string)
            #     print(stratify_string)
            # print("Recording Configuration - soil type: {}, relative density: {}, forward velocity: {}, depth command:{}, ".\
            #     format(metadata['soil_type'], metadata['relative_density'], data['action'][1,0], data['action'][1,2]))
    
    # Get full dataset first
    full_dataset = np.append(dataset, test_data)
    # Split dataset into test and train. Test also includes all gravel data
    # To get a desired test train split do this
    holdout_fraction = len(test_data)/(len(dataset)+len(test_data))
    test_size = (test_fraction - holdout_fraction)/(1-holdout_fraction)
    if test_size <= 0:
        # Note: test_data may be empty or may have data related to the holdout soil types
        warnings.warn('test_fraction is too small. No additional data will be held out for testing')
        train_dataset = dataset
        train_strat  = stratify_classes
        test_dataset = test_data
    else:
        train_dataset, test_dataset, train_strat, test_strat = train_test_split(dataset, stratify_classes, test_size=test_size, stratify=stratify_classes, random_state=1)
        test_dataset = np.append(test_dataset, test_data)
    # Now split the train into train and validation
    if val_fraction_of_train <= 0:
        train_dataset = train_dataset
        val_dataset = np.array([])
    else:
        train_dataset, val_dataset, train_strat, val_strat = train_test_split(train_dataset, train_strat, test_size=val_fraction_of_train, stratify=train_strat, random_state=1)
    
    total_size = len(train_dataset) + len(val_dataset) + len(test_dataset)
    print("Total Dataset Size: {}".format(total_size))
    print("Fraction of Full Dataset - train: {:.2f}, test: {:.2f}, val: {:.2f}".format(len(train_dataset)/total_size, len(test_dataset)/total_size, len(val_dataset)/total_size))

    return train_dataset, val_dataset, test_dataset, full_dataset

def extract_FEE_params(metadata, FEE_param_names, is_logvar=False):
    # Extract the FEE parameters from the metadata and organize them into a dictionary
    # This is used for plotting the FEE parameters vs relative density
    # is_logvar: If true, then '_logvar' is appended to the parameter name and the logvars are returned
    FEE_params = {}
    for param_name in FEE_param_names:
        if is_logvar:
            param_name = param_name + '_logvar'
        if param_name in metadata:
            FEE_params[param_name] = metadata[param_name]
    return FEE_params

def extract_Forces(data, keys, pred_steps=None):
    # Extract the Forces from the data and organize them into a dictionary
    # This is used for plotting the Forces vs relative density
    Forces = {}
    for key in keys:
        if key in data:
            Forces[key] = data[key]
    return Forces

# Combine data together that was originally part of the same sequence
# This assumes that the data is in the same order. i.e. shuffle=False in the dataloader
# although this is not strictly necessary
def unchunk_data(data):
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

  
    # These process fuctions are used to determine how to concatenate the data depending 
    def process_input(inp, batch_idx, sample_len, start_ind=0):
        # All the inputs are contiguous over sample_len (60) so we can just concatenate them
        assert inp.shape[1] == sample_len, 'Input shape is not sample_len'
        ret_inp = inp[batch_idx][start_ind:]
        samp_type = 'multi'
        return ret_inp, samp_type
    
    def process_output(out, batch_idx, pred_len, start_ind=0):
        if len(out.shape) >= 2: # This is a pred_len sequence
            assert out.shape[1] == pred_len, 'Output shape is not pred_len'
            ret_out = out[batch_idx][start_ind:]
            samp_type = 'multi'
        else:
            ret_out = torch.unsqueeze(out[batch_idx], dim=0)
            samp_type = 'single'
        return ret_out, samp_type
    
    # def process_output(out, batch_idx, pred_len=10):
    #     # All the outputs are contiguous over pred_len (10) so we can just concatenate them
    #     if len(out.shape) == 2 and out.shape[1] != pred_len: # This is a multi dim single sample for the sample_len
    #         ret_out = torch.unsqueeze(out[batch_idx], dim=0)
    #         samp_type = 'single'
    #     elif len(out.shape) >= 2: # This is a pred_len sequence
    #         ret_out = out[batch_idx]
    #         samp_type = 'multi'
    #     else: # single dim single sample for the sample_len
    #         ret_out = torch.unsqueeze(out[batch_idx], dim=0)
    #         samp_type = 'single'
    #     return ret_out, samp_type

    # For cleaning up the logic below
    # Determines the type of sample and processes it accordingly
    # so that it can be concatenated into the new sequence
    def process_input_metadata(in_meta, batch_idx, pred_len=10, start_ind=0):
        if hasattr(in_meta, 'shape'):
            if len(in_meta.shape) == 2: 
                if in_meta.shape[1] == pred_len: # This is a pred_len sequence
                    ret_meta = in_meta[batch_idx][start_ind:]
                    samp_type = 'multi'
                else: # This is a single sample of size in_meta.shape[1] don't expand
                    # WARNING: If the single_tensor is the same size as the pred_len, it will not be expanded unsqueezed and will be mislabelled as a multi
                    # Could handle this by looking at whether or not this was one of the FEE metadata features to the model
                    ret_meta = torch.unsqueeze(in_meta[batch_idx], dim=0)
                    samp_type = 'single_tensor'
            else: # This is a single sample for the sample_len
                ret_meta = torch.unsqueeze(in_meta[batch_idx], dim=0)
                expand_len = pred_len - start_ind
                ret_meta = ret_meta.expand(expand_len)
                samp_type = 'single_expanded_to_multi'
        else: # This is a single sample for the sample_len, but not a tensor
            ret_meta = in_meta[batch_idx]
            samp_type = 'single_non_tensor'
        return ret_meta, samp_type
    
    def process_output_metadata(out_meta, batch_idx, pred_len=10, start_ind=0):
        if hasattr(out_meta, 'shape'):
            if len(out_meta.shape) == 2:
                if out_meta.shape[1] == pred_len: # This is a pred_len sequence (likely from residual)
                    ret_meta = out_meta[batch_idx][start_ind:]
                    samp_type = 'multi'
                else: # This is a single sample of size out_meta.shape[1] don't expand
                    raise Exception('Not expecting single tensor in output metadata.')
                    # WARNING: If the single_tensor is the same size as the pred_len, it will not be expanded unsqueezed and will be mislabelled as a multi
                    # Could handle this by looking at whether or not this was one of the FEE metadata features to the model
                    ret_meta = torch.unsqueeze(out_meta[batch_idx],dim=0)
                    samp_type = 'single_tensor'
            else: # This is a single sample for the sample_len
                ret_meta = torch.unsqueeze(out_meta[batch_idx],dim=0)
                # expand the single sample to the length of the prediction sequence
                expand_len = pred_len - start_ind
                ret_meta = ret_meta.expand(expand_len)
                samp_type = 'single_expanded_to_multi'
        else:
            ret_meta = out_meta[batch_idx]
            samp_type = 'single_non_tensor'
        return ret_meta, samp_type

    # For cleaning up the logic below
    # will insert a sample from input and output into the new sequence
    # Modifies input_new and output_new in place (OK because they are lists and not tensors and are therefore mutable)
    # TODO: This really needs cleaned up. The process functions should house some of this indexing logic
    #       instead of truncating it after expanding it.
    def add_sample(input, output, batch_idx):
        sample_len = len(input[in_keys[0]][batch_idx]) # the length of data fed to the model
        pred_len = len(output[out_keys[0]][batch_idx]) # Should be equal to pred_len
        valid_pred_len = input['metadata']['valid_pred_len'][batch_idx]
        inp_start_step = input['metadata']['start_step'][batch_idx]
        end_step = inp_start_step + sample_len
        pred_start_step = end_step - valid_pred_len
        pred_start_append_ind = pred_len - valid_pred_len
        if input_new[-1] == {}: # This is the first sample in the sequence
            input_new[-1]['step'] = torch.arange(inp_start_step, end_step, dtype=torch.int32)
            output_new[-1]['pred_step'] = torch.arange(pred_start_step, end_step, dtype=torch.int32)
            for key in in_keys:
                input_new[-1][key], _ = process_input(input[key], batch_idx, sample_len, start_ind=0)
            for key in out_keys:
                output_new[-1][key], _ = process_output(output[key], batch_idx, pred_len, pred_start_append_ind)
            input_new[-1]['metadata'] = {}
            for key in in_metadata_keys:
                input_new[-1]['metadata'][key], _ = process_input_metadata(input['metadata'][key], batch_idx, pred_len, start_ind=pred_start_append_ind)
            output_new[-1]['metadata'] = {}
            for key in out_metadata_keys:
                output_new[-1]['metadata'][key], _ = process_output_metadata(output['metadata'][key], batch_idx, pred_len, start_ind=pred_start_append_ind)
        else:
            last_step = input_new[-1]['step'][-1]
            # These max functions are to handle the case where the sequence is not contiguous and there is a gap in the sequence
            # Where inputs don't overlap at all. This may not be common with the depth of cut controller data, but is possible
            # If we have a gap in the sequence, start from the start of the new sequence not the end of the last sequence
            inp_start_append_ind = torch.max(torch.tensor(0,dtype=torch.int32), (last_step + 1) - inp_start_step)
            inp_append_start_step = torch.max(last_step + 1, inp_start_step)
            input_new[-1]['step'] = torch.cat((input_new[-1]['step'], torch.arange(inp_append_start_step, end_step, dtype=torch.int32)))
            output_new[-1]['pred_step'] = torch.cat((output_new[-1]['pred_step'], torch.arange(pred_start_step, end_step, dtype=torch.int32)))
            for key in in_keys:
                # All the inputs should be contiguous so we can just concatenate them
                inp, samp_type = process_input(input[key], batch_idx, sample_len, start_ind=inp_start_append_ind)
                assert samp_type == 'multi', 'Input sample type is not multi. Only multi samples are supported currently'
                input_new[-1][key] = torch.cat((input_new[-1][key], inp))
            for key in out_keys:
                # Output format is (batch, features)
                outp, samp_type = process_output(output[key], batch_idx, pred_len, start_ind=pred_start_append_ind)
                assert samp_type == 'multi', 'Output sample type is not multi. Only multi samples are supported currently'
                output_new[-1][key] = torch.cat((output_new[-1][key], outp))

            # Add a for loop through the metadata params identifying which is sample_len and which is pred_len adn then concatenating them appropriately
            for key in in_metadata_keys:
                inp, samp_type = process_input_metadata(input['metadata'][key], batch_idx, pred_len, start_ind=pred_start_append_ind)
                if samp_type in ['multi', 'single_expanded_to_multi', 'single_tensor']:
                    input_new[-1]['metadata'][key] = torch.cat((input_new[-1]['metadata'][key], inp))
                elif samp_type == 'single_non_tensor':
                    assert inp == input_new[-1]['metadata'][key], 'single_non_tensor input metadata value changed within sequence'
            for key in out_metadata_keys:
                outp, samp_type = process_output_metadata(output['metadata'][key], batch_idx, pred_len, start_ind=pred_start_append_ind)
                if samp_type in ['multi', 'single_expanded_to_multi', 'single_tensor']:
                    output_new[-1]['metadata'][key] = torch.cat((output_new[-1]['metadata'][key], outp))
                else:
                    assert outp == output_new[-1]['metadata'][key], 'single_non_tensor output metadata value changed within sequence'
            
            if torch.any(input_new[-1]['metadata']['normalized'] != input_new[-1]['metadata']['normalized'][0]):
                raise ValueError('Inconsistent normalization within input data chunks')
            if torch.any(output_new[-1]['metadata']['normalized'] != output_new[-1]['metadata']['normalized'][0]):
                raise ValueError('Inconsistent normalization within output data chunks')
            
        # TODO: Also give output chunk here. Maybe need to add this in the pack function and in the concatenation above
        # output_new[-1]['metadata']['chunk'] = input_new[-1]['metadata']['chunk']
    

    print_update = 0.0
    N_batch = len(data)
    for b, batch in enumerate(data): # loop through batches
        input = batch['input']
        output = batch['output']
        completion_percent = b/N_batch
        if completion_percent >= print_update:
            print_update += 0.1
            print("Unchunked Batch: {}/{} = {}%".format(b, N_batch, completion_percent*100))
        # CTLREVIEW - replace position with another key
        N = len(input['action']) # Number of samples in the batch
        for i in range(N): # loop through samples in batch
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

def clip_FEE_params(FEE_params, FEEClipBounds, invalidation_params): 
    # Clip the FEE parameters to the bounds specified in FEEClipBounds
    # and return the clipped parameters along with an index of which samples had clipped parameters
    FEE_params_keys = list(FEE_params.keys())
    FEE_params_clipped = copy.deepcopy(FEE_params)
    device = FEE_params[FEE_params_keys[0]].device
    valid = torch.ones(FEE_params[FEE_params_keys[0]].shape, dtype=torch.bool, device=device)
    # Note that we are using the FEEClipBounds not the FEERegBounds here meanning that d is 
    # clipped to be > 0 and the FEE is deemed invalid if d < 0. This is what we want because
    # we don't want the plotting to show the FEE parameters for only valid model configurations

    # Helper function to clip the FEE_params_clipped in clip_keys and update the valid index
    # Warning because valid is a tensor and is immutable, it is not able to be updated in place
    # so it is returned and must be reassigned to the valid variable
    def clip_param_subset(clip_keys, FEE_params_clipped, valid):
        for param in clip_keys:
            if param in FEEClipBounds.keys():
                if FEEClipBounds[param][0] is not None:
                    v = (FEE_params_clipped[param] >= FEEClipBounds[param][0])
                    if param in invalidation_params: # only invalidate the sample if the parameter is in the invalidation_params list
                        valid = torch.logical_and(valid, v)
                if FEEClipBounds[param][1] is not None:
                    v = (FEE_params_clipped[param] <= FEEClipBounds[param][1])
                    if param in invalidation_params:
                        valid = torch.logical_and(valid, v)
                if FEEClipBounds[param][0] is not None or FEEClipBounds[param][1] is not None:
                    if '_logvar' not in param: # Debugging. don't clamp the logvars
                        FEE_params_clipped[param] = torch.clamp(FEE_params_clipped[param],min=FEEClipBounds[param][0], max=FEEClipBounds[param][1])
            # Don't warn for end2end as it is not in the FEEClipBounds
            # Also don't warn for logvars as they are not in the FEEClipBounds
            elif '_logvar' not in param and param not in ['end2endx', 'end2endz']:
                warnings.warn('FEE parameter {} not found in FEEClipBounds'.format(param))
        return FEE_params_clipped, valid

    FEE_params_clipped, valid = clip_param_subset(FEE_params_keys, FEE_params_clipped, valid)
    # TODO: This should be done in one location instead of here and in the FEE model
    additional_FEE_params_keys = []
    # Compute angsum and delta_leq_phi then add them to the full_FEE_params_keys list 
    # TODO: Rework this so that these values are obtained from the network itself. Shouldn't be doing this math in multiple places
    # if 'delta' in FEE_params_keys or 'rho' in FEE_params_keys or 'phi' in FEE_params_keys or 'beta' in FEE_params_keys:
    FEE_params_clipped['angsum'] = FEE_params_clipped['delta'] + FEE_params_clipped['rho'] + FEE_params_clipped['phi'] + FEE_params_clipped['beta']
    additional_FEE_params_keys.append('angsum')
    # if 'phi' in FEE_params_keys or 'delta' in FEE_params_keys:
    FEE_params_clipped['delta_leq_phi'] = FEE_params_clipped['phi'] - FEE_params_clipped['delta']
    additional_FEE_params_keys.append('delta_leq_phi')
    # Clip additional parameters after the initial clipping to enable invalidation based on the clipped values
    FEE_params_clipped, valid = clip_param_subset(additional_FEE_params_keys, FEE_params_clipped, valid)

    # Commenting out so that all params are returned. removing invalid params can be done outside of this function
    # for param in FEE_params_keys:
    #         FEE_params_clipped[param] = FEE_params_clipped[param][valid]
    
    return FEE_params_clipped, valid


def add_samples_to_rd_soil_dicts(vx_sample, pred_sample, valid_params, soil_key, rd, est_dict, vx_dict):
    # Modify the dictionaries in place to add the vx and pred samples (OK because they are dictionaries and not tensors and are therefore mutable)
    # Only include the valid parameters
    for param in vx_sample.keys():
        vx_sample[param] = vx_sample[param][valid_params]
    for param in pred_sample.keys():
        pred_sample[param] = pred_sample[param][valid_params]

    if soil_key not in est_dict:
        est_dict[soil_key] = {}
        vx_dict[soil_key] = {}
    if 'relative_density' not in est_dict[soil_key]:
        est_dict[soil_key]['relative_density'] = rd
        vx_dict[soil_key]['relative_density'] = rd
    else:
        existing_rd = (rd == vx_dict[soil_key]['relative_density'])
        if not torch.any(existing_rd):
            est_dict[soil_key]['relative_density'] = torch.cat((est_dict[soil_key]['relative_density'], rd), dim=0)
            vx_dict[soil_key]['relative_density'] = torch.cat((vx_dict[soil_key]['relative_density'], rd), dim=0)
    # convert index to string for use as key
    rd_key = 'relative_density_{:0.2f}'.format(rd.item())
    # Loop through params for this sequence
    for param_name in pred_sample.keys():
        if '_res' in param_name:
            continue # Don't include the residuals in the charts
        else:
            est_val = pred_sample[param_name]
        if param_name not in est_dict[soil_key]:
            est_dict[soil_key][param_name] = {rd_key: est_val}
        else:
            if rd_key not in est_dict[soil_key][param_name]:
                est_dict[soil_key][param_name][rd_key] = est_val
            else:
                est_dict[soil_key][param_name][rd_key] = torch.cat((est_dict[soil_key][param_name][rd_key], est_val), dim=0)
    for param_name in vx_sample.keys():
        if '_res' in param_name:
            continue # Don't include the residuals in the charts
        else:
            vx_val = vx_sample[param_name]
        if param_name not in vx_dict[soil_key]:
            vx_dict[soil_key][param_name] = {rd_key: vx_val}
        else:
            if rd_key not in vx_dict[soil_key][param_name]:
                vx_dict[soil_key][param_name][rd_key] = vx_val
            else:
                vx_dict[soil_key][param_name][rd_key] = torch.cat((vx_dict[soil_key][param_name][rd_key], vx_val), dim=0)


def extract_FEE_vs_rd(dz, preds, FEEClipBounds, param_invalidation_params=['d'], force_invalidation_params=[], run_forces=True):
    # Extract the FEE parameters and Forces from the data and organize them by soil type and relative density
    # This is used for plotting the FEE parameters vs relative density
    # param_invalidation_params: list of FEE params that when clip bounds are violated, those samples are removed from the collated FEE params dicts
    # force_invalidation_params: list of FEE params that when clip bounds are violated, those samples are removed from the collated force dicts
    est_FEE_params_dict = {}
    est_Forces_dict = {}
    vx_FEE_params_dict = {}
    vx_Forces_dict = {}
    param_valid_frac = 1.0
    est_force_valid_frac = 1.0
    vx_force_valid_frac = 1.0
    force_valid_frac = 1.0
    total_seqs = 0
    print("Extracting Predicted FEE parameters and Forces. Computing Pseudo-ground-truth Forces. Organizing by soil type and relative density")
    n_seqs = len(preds['input'])
    print_update = 0.0
    for seq in range(n_seqs):
        # Provide user with update on progress of loop every 10% of the way through
        completion_percent = seq / float(n_seqs)
        if completion_percent >= print_update:
            print_update += 0.1
            print("Extracting Predicted FEE parameters and Forces: {}/{} = {}%".format(seq, n_seqs, completion_percent*100))
        # renormalize the data
        if torch.any(preds['input'][seq]['metadata']['normalized']):
            input = dz.inverse_data_transform(preds['input'][seq])
        else:
            input = preds['input'][seq]
        if torch.any(preds['output'][seq]['metadata']['normalized']):
            output = dz.inverse_normalize_transform(preds['output'][seq])
        else:
            output = preds['output'][seq]

        soil_key = input['metadata']['soil_type']
        # print("Soil type: {}".format(soil_key))
        # Assuming that all the samples in the sequence have the same rd (should be enforced by chunk_data)
        rd = input['metadata']['relative_density'][0].unsqueeze(0)
        FEE_params_vx =  extract_FEE_params(input['metadata'], dz.metadata_FEE_param_names)
        # FEE_params_unc_vx = extract_FEE_params(output['metadata'], dz.metadata_FEE_param_names, is_logvar=True)
        FEE_params_pred = extract_FEE_params(output['metadata'], dz.hparams['unknown_FEE_params'])
        FEE_params_unc_pred = extract_FEE_params(output['metadata'],  dz.hparams['unknown_FEE_params'], is_logvar=True)
        FEE_params_pred.update(FEE_params_unc_pred)
        # Add in end2end force if it is enabled
        if dz.hparams['add_end2end']:
            # end2end = output['end2end'].detach().cpu()
            end2end = output['end2end'].detach()
            FEE_params_pred['end2endx'] = end2end[:,0]
            FEE_params_pred['end2endz'] = end2end[:,1]
        
        if run_forces:
            # Compute the derived FEE force from the pseudo ground truth
            pred_len = len(input['metadata']['Q'])
            in_device = input['metadata']['Q'].device
            input['cuttingForce_FEE_beta_from_phi'] = torch.zeros(pred_len, 2, dtype=torch.float32, device=in_device)
            for i in range(pred_len):
                vx_params = {}
                for param in FEE_params_vx:
                    vx_params[param] = FEE_params_vx[param][i].cpu().numpy()
                # Only using the beta derived from phi currently. Could add optimized method later, but it will be time consuming
                # WARNING: FEE function doesn't currenlty clip the parameters, but is F=0 for d <= 0.
                # TODO: could try to make this function support batched inputs
                # Clip angsum in the FEE function to avoid producing an invalid force
                _, _, vx_Fx, vx_Fz = FEE(**vx_params, min_force=False, print_ang_sum=False, clip_angsum=True)
                input['cuttingForce_FEE_beta_from_phi'][i,0] = vx_Fx
                input['cuttingForce_FEE_beta_from_phi'][i,1] = vx_Fz
            # Extract forces that we want to organize by soil type and relative density
            forces_keys_vx = ['cuttingForce', 'cuttingForce_FEE_beta_from_phi']
            # the cuttingForce_FEE_beta_from_phi is not resampled because the input metadata has been aligned with the predictions
            # Maybe should change this to make this clearer
            resample_forces_keys_vx = ['cuttingForce']
            forces_keys_pred = ['cuttingForce', 'cuttingForce_FEE']
            Forces_vx = extract_Forces(input, forces_keys_vx)
            Forces_pred = extract_Forces(output, forces_keys_pred)
            # Pull out the forces at the timesteps that align with the predicted forces steps
            # find the indices of the input[step] array where output[pred_step] array matches
            Forces_vx_resample = {}
            for key in resample_forces_keys_vx:
                Forces_vx_resample[key] = torch.zeros_like(Forces_pred[forces_keys_pred[0]])
            ind_last = None

            for i, so in enumerate(output['pred_step']):
                ind = torch.where(input['step'] == so)[0][0]
                if ind_last is not None:
                    # 1 overlap step is allowed, but they should be in order
                    assert ind >= ind_last, 'Indices are not in order'
                for key in resample_forces_keys_vx:
                    Forces_vx_resample[key][i] = Forces_vx[key][ind]
                    #TODO: RESUME Here. Debug why input['cuttingForce'] is shorter than input['step']
                ind_last = ind
            Forces_vx.update(Forces_vx_resample)
            # Check if the parameters are within the bounds of the FEE model
            # If not, either clip them or don't include them in the charts
        combined_FEE_params = copy.deepcopy(FEE_params_vx)
        # Override the known params with the predicted params
        for param in FEE_params_pred.keys():
            combined_FEE_params[param] = FEE_params_pred[param].clone()
        combined_FEE_params, valid_params = clip_FEE_params(combined_FEE_params, FEEClipBounds, param_invalidation_params)
        param_valid_frac = (param_valid_frac*total_seqs + torch.mean(valid_params.float())) / (total_seqs + 1)
        some_valid_param = torch.any(valid_params)
        # Use the clipped estimated FEE params
        for param in FEE_params_pred.keys():
            FEE_params_pred[param] = combined_FEE_params[param]
        if run_forces:
            _, valid_est_forces = clip_FEE_params(combined_FEE_params, FEEClipBounds, force_invalidation_params)
            est_force_valid_frac = (est_force_valid_frac*total_seqs + torch.mean(valid_est_forces.float())) / (total_seqs + 1)
            _, valid_vx_forces = clip_FEE_params(FEE_params_vx, FEEClipBounds, force_invalidation_params)
            vx_force_valid_frac = (vx_force_valid_frac*total_seqs + torch.mean(valid_vx_forces.float())) / (total_seqs + 1)
            # If either the vx or est parameters are deemed invalid for force collation then remove both
            valid_forces = torch.logical_and(valid_est_forces, valid_vx_forces)
            force_valid_frac = (force_valid_frac*total_seqs + torch.mean(valid_forces.float())) / (total_seqs + 1)
            some_valid_forces = torch.any(valid_forces)
        total_seqs += 1
        
        if some_valid_param:
            add_samples_to_rd_soil_dicts(FEE_params_vx, FEE_params_pred, valid_params, soil_key, rd, est_FEE_params_dict, vx_FEE_params_dict)
            
        if run_forces and some_valid_forces:
            add_samples_to_rd_soil_dicts(Forces_vx, Forces_pred, valid_forces, soil_key, rd, est_Forces_dict, vx_Forces_dict)
    print("Fraction of valid param sequences: {:.2f}".format(param_valid_frac))
    if run_forces:
        print("Fraction of valid estimated force sequences: {:.2f}".format(est_force_valid_frac))
        print("Fraction of valid vortex force sequences: {:.2f}".format(vx_force_valid_frac))
        print("Fraction of valid combined force sequences: {:.2f}".format(force_valid_frac))

    return est_FEE_params_dict, vx_FEE_params_dict, est_Forces_dict, vx_Forces_dict

def std_mean(loader):
    data = next(iter(loader))
    # Data is a dictionary of numpy arrays
    # Compute the mean and std of each of these arrays
    mean = {}
    std = {}
    keys = list(data.keys())
    keys.remove('metadata')
    for key in keys:
        # Converting to float64 to ensure precision
        samp = data[key].to(torch.float64)
        shp = samp.shape
        # Regular features, not image
        if len(shp) == 3:
            reduce_dims = [0, 1]
            moment_shp = shp[2]
        # Else depth image. Normalize over all pixels
        elif len(shp) == 4:
            reduce_dims = [0, 1, 2, 3]
            moment_shp = [1]
        else:
            raise ValueError("Invalid shape for sample[{}].shape".format(key, shp))
        # Reduce the first two dimensions [batch, time, ...]
        s, m = torch.std_mean(data[key],dim=reduce_dims)
        # std[key] = np.clip(s.detach().numpy(),a_min=1e-6,a_max=None)
        std[key] = s.detach().numpy().astype(np.float32)
        mean[key] = m.detach().numpy().astype(np.float32)
    return std, mean


def compute_moments(sample, fst_moment, snd_moment, cnt):
    # Converting to float64 to ensure precision
    samp = sample.to(torch.float64)
    shp = samp.shape
    # Static FEE params are 1D
    if len(shp) == 1:
        reduce_dims = [0]
        moment_shp = [1]
    # Dynamic FEE params are 2D
    elif len(shp) == 2:
        reduce_dims = [0, 1]
        moment_shp = [1]
    # Regular Input features, not image
    elif len(shp) == 3:
        reduce_dims = [0, 1]
        moment_shp = shp[2]
    # Else depth image. Normalize over all pixels
    elif len(shp) == 4:
        reduce_dims = [0, 1, 2, 3]
        moment_shp = [1]
    else:
        raise ValueError("Invalid shape shape {}".format(shp))
    if fst_moment is None:
        cnt = 0
        fst_moment = torch.zeros(moment_shp, dtype=torch.float64)
        snd_moment = torch.zeros(moment_shp, dtype=torch.float64)
    n = 1
    for d in reduce_dims:
        n *= shp[d]
    sum_ = torch.sum(samp, dim=reduce_dims)
    sum_of_square = torch.sum(samp ** 2,
                            dim=reduce_dims)
    fst_moment = (cnt * fst_moment + sum_) / (
                cnt + n)
    snd_moment = (cnt * snd_moment + sum_of_square) / (
                        cnt + n)
    cnt += n
    return fst_moment, snd_moment, cnt

def compute_range(sample, range):
    # Converting to float64 to ensure precision
    samp = sample.to(torch.float64)
    shp = samp.shape
    # Static FEE params are 1D
    if len(shp) == 1:
        reduce_dims = [0]
        feat_shp = [2,1]
    # Dynamic FEE params are 2D
    elif len(shp) == 2:
        reduce_dims = [0, 1]
        feat_shp = [2,1]
    # Regular Input features, not image
    elif len(shp) == 3:
        reduce_dims = [0, 1]
        feat_shp = [2,shp[2]]
    # Else depth image. Normalize over all pixels
    elif len(shp) == 4:
        reduce_dims = [0, 1, 2, 3]
        feat_shp = [2,1]
    else:
        raise ValueError("Invalid shape shape {}".format(shp))
    if range is None:
        range = torch.zeros(feat_shp, dtype=torch.float64)
    min_ = torch.amin(samp, dim=reduce_dims)
    max_ = torch.amax(samp, dim=reduce_dims)
    range[0] = torch.min(range[0], min_)
    range[1] = torch.max(range[1], max_)
    return range

def compute_std_mean_from_moments(fst_moment, snd_moment, cnt):
    correction = cnt / (cnt - 1)
    mean = fst_moment
    std = torch.sqrt((snd_moment - fst_moment ** 2)*correction)
    # Convert to 32 bit tensors
    mean = mean.to(torch.float32)
    # Note: Min used to be .01. Made smaller to have smaller uncertainty for the FEE parameters (angles in particular)
    std = torch.clamp(std, min=0.001).to(torch.float32) # Use minimum std of to avoid nans
    return std, mean

# For some reason these two functions compute slightly different means and stds when the features get large
# It is very minor though. I think it has to do with their internal floating point representations
def batch_std_mean_rng(loader, metadata_FEE_param_names):
    
    cnt = {}
    fst_moment = {}
    snd_moment = {}
    range = {}

    for sample in loader:
        keys = list(sample.keys())
        for key in keys:
            # check if key is in fst_moment
            if key not in fst_moment:
                fst_moment[key] = None
                snd_moment[key] = None
                range[key] = None
                cnt[key] = 0
            if key == 'metadata':
                for mkey in metadata_FEE_param_names:
                    if mkey not in sample[key]:
                        warnings.warn('metadata key {} not found in sample'.format(mkey))
                        continue
                    if fst_moment[key] == None:
                        fst_moment[key] = {}
                        snd_moment[key] = {}
                        range[key] = {}
                        cnt[key] = {}
                    if mkey not in fst_moment[key]:
                        fst_moment[key][mkey] = None
                        snd_moment[key][mkey] = None
                        range[key][mkey] = None
                        cnt[key][mkey] = 0
                    fst_moment[key][mkey], snd_moment[key][mkey], cnt[key][mkey] = compute_moments(sample[key][mkey], fst_moment[key][mkey], snd_moment[key][mkey], cnt[key][mkey])
                    range[key][mkey] = compute_range(sample[key][mkey], range[key][mkey])
            else:
                fst_moment[key], snd_moment[key], cnt[key] = compute_moments(sample[key], fst_moment[key], snd_moment[key], cnt[key])
                range[key] = compute_range(sample[key], range[key])

    mean = {}
    std = {}
    keys = list(fst_moment.keys())
    for key in keys:
        if key == 'metadata':
            if 'metadata' not in mean:
                mean['metadata'] = {}
                std['metadata'] = {}
            for mkey in metadata_FEE_param_names:
                # Don't compute std and mean for the key if it is not in the dataset
                if mkey not in fst_moment[key]:
                    # warnings.warn('metadata key {} not found in sample'.format(mkey))
                    continue
                std[key][mkey], mean[key][mkey] = compute_std_mean_from_moments(fst_moment[key][mkey], snd_moment[key][mkey], cnt[key][mkey])
                range[key][mkey] = range[key][mkey].to(torch.float32)
                # Possibly override the mean and std for parameters that we don't have measurements of in the dataset
                # e.g. beta. SHould use limits from FEERanges probably
                if mkey == 'beta':
                    # Force to be NaN so that it throws an error if we try to use it later
                    mean[key][mkey] = torch.tensor([np.NAN])
                    std[key][mkey] = torch.tensor([np.NAN])
                    range[key][mkey] = torch.tensor([[np.NAN], [np.NAN]])

        else:
            std[key], mean[key] = compute_std_mean_from_moments(fst_moment[key], snd_moment[key], cnt[key])
    return std, mean, range

def ceildiv(a, b):
    return -(a // -b)

def logvar_to_std(logvar):
    return torch.sqrt(torch.exp(logvar))


def compute_std_from_range(range, method='uniform', std=3):
    # range: [min, max]
    # returns: standard deviation

    assert method in ['uniform', 'normal-centered', 'normal-max'], "Invalid method: {}".format(method)
    if method=='normal-centered':
        # Compute the standard deviation of a normal distribution given where the range corresponds to the 99% confidence interval (i.e. +-3 sigma)
        stddev =  abs(range[1] - range[0]) / (2*std)
    elif method=='normal-max':
        # The maximum the uncertainty could be is where the value lies at one end of the range
        # but the estimated value lies at the other end of the range.
        # Let that be 1 standard deviations away
        # Compute the standard deviation of a normal distribution given where the range corresponds to the 67% confidence interval (i.e. +1 sigma)
        stddev =  abs(range[1] - range[0]) / (std)
    elif method=='uniform':
        # Assume a uniform distribution over the range
        # and then compute the standard deviation
        # The variance is 1/12*(b-a)^2
        # Compute the standard deviation of a uniform distribution given the range and the number of standard deviations
        stddev =  abs(range[1] - range[0]) / (2*math.sqrt(3))

    return stddev

def compute_logvar_ranges(range: list, min_range_scale=0.1, max_range_scale=1.0, method='uniform', std=3):
    # Compute uncertainty (log variance) range based on the range of the parameter and the scaling factors
    # These ranges are used for normalization of predicted uncertainties to help with training stability
    # range: [min, max]
    # min_range_scale: Used to produce the minimum variance/stddev.
    #                  Equivalent to scaling of the FEE_range by this value before computing the minimum uncertainty range.
    #                  Also equivalent to simply scaling the standard deviation by this value.
    # max_range_scale: Used to produce the maximum variance/stddev.
    #                  Equivalent to scaling of the FEE_range by this value before computing the maximum uncertainty range.
    #                  Also equivalent to simply scaling the standard deviation by this value.
    # Returns: numpy array of [min_logvar, max_logvar]

    assert min_range_scale < max_range_scale, "min_range_scale must be <= max_range_scale"
    std_rng = compute_std_from_range(range, method=method, std=std)
    std_max = std_rng*max_range_scale
    std_min = std_rng*min_range_scale
    var_max = std_max**2
    var_min = std_min**2

    # Since we want our network to output ln(var) we need to take the log of the variance
    return [math.log(var_min), math.log(var_max)]


def build_FEELimits( metadata_FEE_param_names):
    # CTLREVIEW  - Should review these values and make sure none need to change for CTL. maybe some of the residual ranges need expanded
    # Dict that hold bounds for the metadata fee_params that is used for clipping, (and regularization)
    # These values should be chosen to ensure that the params to the FEE model are within a reasonable range
    # such that the model is valid. Specifically we want to avoid issues where the model becomes invalid due to singularities.
    # However, these values can be restricted a bit further, e.g. beta > 2 deg instead of beta > 0 deg if desired.
    FEEClipBounds = {}
    # None means no bound
    # Format [min, max]
    # TODO: Revisit all of these values
    # FEEClipBounds['phi'] = [0.0, 1.2] # Vortex max is .95, reasonable values are < .78, giving a bit of a buffer
    FEEClipBounds['phi'] = [0.0, torch.pi/2]
    FEEClipBounds['c'] = [0.0, None]
    FEEClipBounds['gamma'] = [0.0, None]
    # FEEClipBounds['delta'] = [0.0, 1.2] # delta should not be more than phi in general so shouldn't allow it to have higher limits
    FEEClipBounds['delta'] = [0.0, torch.pi/2]
    FEEClipBounds['c_a'] = [0.0, None]
    alpha_deg_maxmin = 30 # Slope randomization is .1 rad= +-5.7 deg, but terrain randomization also means we can have higher slopes
    FEEClipBounds['alpha'] = [-alpha_deg_maxmin*torch.pi/180, alpha_deg_maxmin*torch.pi/180]
    FEEClipBounds['alpha_res'] = [None, None] # No clipping currently possible for residual parameters.... If we want this ability can modify network
    # The 2 degree buffer is arbitrary, but shouldn't be 0 as this results in the nan values
    rho_buffer_deg = 2
    FEEClipBounds['rho'] = [(0.0+rho_buffer_deg)*torch.pi/180, (180 - rho_buffer_deg)*torch.pi/180] # If terrain is sloped alpha could be >90 deg
    FEEClipBounds['rho_res'] = [None, None] # No clipping currently possible for residual parameters.... If we want this ability can modify network
    FEEClipBounds['w'] = [0.0, 1.850] # 1.850 is the width of the CTL blade
    FEEClipBounds['w_res'] = [None, None] # No clipping currently possible for residual parameters.... If we want this ability can modify network
    FEEClipBounds['Q'] = [0.0, None]
    FEEClipBounds['Q_res'] = [None, None] # No clipping currently possible for residual parameters.... If we want this ability can modify network
    FEEClipBounds['s_q'] = [0.0, 1.0] # surcharge contribution factor. nominally will be 0.5
    FEEClipBounds['s_q_res'] = [None, None] # No clipping currently possible for residual parameters.... If we want this ability can modify network
    FEEClipBounds['d'] = [0.0, 0.760] # 0.760 is the height of the CTL blade. the depth of cut will be less than this when rho < 90 deg] # Possibly reduce this....
    FEEClipBounds['d_res'] = [None, None] # No clipping currently possible for residual parameters.... If we want this ability can modify network
    # The 2 degree buffer is arbitrary, but shouldn't be 0 as this results in the nan values
    # beta_buffer_deg = 2
    # FEEClipBounds['beta'] = [(0.0+beta_buffer_deg)*torch.pi/180, (180- beta_buffer_deg)*torch.pi/180] # Technically beta could be 180 if the failure wedge is tall and skinny (i.e. failure point is touching blade as the surface)
    # This is a bit hacky, but based on graphing beta for the known alpha, rho, and range of delta and phi values
    # Beta should be somewhere in this range. Ideally this would be taken care of by another loss function, but this is a quick fix
    # FEEClipBounds['beta'] = [0.2, 0.5] #tweaking lower to encourage smaller values
    # FEEClipBounds['beta'] = [0.2, 0.6] 
    # Bound beta to be near the derived value from phi
    beta_buffer = 0.1 # TODO: Reiveiw this value
    FEEClipBounds['beta'] = [torch.pi/4 - 0.5*FEEClipBounds['phi'][1] + beta_buffer, torch.pi/4 - 0.5*FEEClipBounds['phi'][0] - beta_buffer]
    # Not clipping beta_res as it is added to beta in the network prior to clipping beta
    FEEClipBounds['beta_res'] = [None, None]
    # The 2 degree buffer is arbitrary, but shouldn't be 0 as this results in the nan values
    # WARNING: If this value is changed, the values in FEE.py FEE() should be changed as well
    angsum_buffer_deg = 2
    # angsum = delta + rho + phi + beta
    FEEClipBounds['angsum'] = [(0.0+angsum_buffer_deg)*torch.pi/180, (180- angsum_buffer_deg)*torch.pi/180] # Singularity at pi and 0
    # We are not clipping d_res because it is added to d in the network prior to clipping d
    # Max commanded velocity is 1 m/s, but system is a bit oscillatory sometimes resulting in higher velocities. 
    FEEClipBounds['vx'] = [-2, 2]
    FEEClipBounds['vz'] = [-2, 2] 
    FEEClipBounds['delta_leq_phi'] = [0.0, None] # phi - delta >= 0

    FEERegBounds = copy.deepcopy(FEEClipBounds)
    # Override some of the bounds above to enable regularization to differ on some params than the clipping bounds
    FEERegBounds['phi'] = [15*torch.pi/180, 55*torch.pi/180]
    FEERegBounds['c'][1] = 20e3 
    # Allow for some deviation of beta from the phi derived value
    # allowed_res_beta_ = 0.1
    # FEERegBounds['res_beta'] = [-allowed_res_beta_, allowed_res_beta_]
    # TODO: Consider adding tighter regularization of beta
    # FEERegBounds['beta'] = [torch.pi/4 - 0.5*FEERegBounds['phi'][1] - allowed_res_beta_, torch.pi/4 - 0.5*FEERegBounds['phi'][0] + allowed_res_beta_]
    FEERegBounds['gamma'] = [10e3, 22e3] # mathalino but lower minimum because vortex uses even smaller values
    FEERegBounds['delta'] = [ 10*torch.pi/180, 35*torch.pi/180]
    FEERegBounds['c_a'] = [0.0, 10e3] # making the same as 50% of max c for now
    # alpha_deg_maxmin = 15 # Slope randomization is .1 rad= +-5.7 deg, but terrain randomization also means we can have higher slopes
    # FEERegBounds['alpha'] = [-alpha_deg_maxmin*torch.pi/180, alpha_deg_maxmin*torch.pi/180]
    allowed_res_alpha_ = 5*torch.pi/180 # allow the network to correct up to 5 degrees
    FEERegBounds['alpha_res'] = [-allowed_res_alpha_, allowed_res_alpha_]
    # Setting range to reasonable values given the slopes we can expect
    # rho_deg_maxmin = alpha_deg_maxmin
    # rho_deg_nominal = 80
    # FEERegBounds['rho'] = [(rho_deg_nominal-rho_deg_maxmin)*torch.pi/180, (rho_deg_nominal+rho_deg_maxmin)*torch.pi/180]
    allowed_res_rho_ = allowed_res_alpha_ # allow the network to correct up to 5 degrees
    FEERegBounds['rho_res'] = [-allowed_res_rho_, allowed_res_rho_]
    # Leave w reg bounds the same, but add res bounds
    allowed_res_w_ = 0.1 # allow the network to correct up to 10 cm
    FEERegBounds['w_res'] = [-allowed_res_w_, allowed_res_w_]
    # FEERegBounds['Q'] = [0.0, 15e3] # Currently EM params set so that max Q is .3*3.164*14635.9=13892.4 N, but we want to allow for higher
    allowed_res_Q_ = 5e3 # allow the network to correct up to 5 kN
    FEERegBounds['Q_res'] = [allowed_res_Q_, allowed_res_Q_]
    FEERegBounds['s_q'] = [0.0, 1.0] # surcharge contribution factor. nominally will be 0.5
    allowed_res_s_q_ = 0.2 # allow the network to correct up to 10%
    FEERegBounds['s_q_res'] = [-allowed_res_s_q_, allowed_res_s_q_]
    # The model already zeros the force output when d is negative so we don't want to regularize d when it is negative
    # as there are some cases where our blade actually goes above ground level. 
    FEERegBounds['d'][0] = None
    # We do want to regularize d_res to stay small even though we don't want to clip it
    allowed_d_res_ = 0.5 # 10 cm total
    FEERegBounds['d_res'] = [-allowed_d_res_, allowed_d_res_]

    # Dict that hold reasonable ranges for the metadata fee_params. This is used for normalization of the params
    # prior to feeding to the integration network to help training stability. Many of these values are the same as the FEEClipBounds,
    # but there can not be any None values in this dict. Select reasonable values for the ranges, but even if they don't encompass
    # the entire range of the fee params found in the dataset, the model should still be able to learn to predict the full range.
    # WARNING: Changing these values will affect model the weight of the regularization using the FEERegBounds
    FEERanges = {}
    # Format [min, max]
    # TODO: Revisit all of these values and check out references from Soil-Adaptive Excavation Using Reinforcement Learning paper
    FEERanges['phi'] = [17*torch.pi/180, 55*torch.pi/180] # https://www.geotechdata.info/parameter/angle-of-friction # Consider making top bound larger to allow for better selection of phi
    # FEERanges['phi'] = [25*torch.pi/180, 60*torch.pi/180] # Debugging 
    # Changing to encourage c to be more within range of values of soil we are exploring
    FEERanges['c'] = [0.0, 12e3] # https://www.geotechdata.info/parameter/cohesion has some around 100 kPa, but Vortex max is 12 kPa..
    # FEERanges['c'] = [0.0, 5e3] # Debugging
    FEERanges['gamma'] = [10e3, 22e3] # https://mathalino.com/reviewer/geotechnical-engineering/unit-weights-and-densities-soil, lower limit lowered because vortex uses even smaller values
    FEERanges['delta'] = [ 11*torch.pi/180, 35*torch.pi/180] #https://www.finesoftware.eu/help/geo5/en/table-of-ultimate-friction-factors-for-dissimilar-materials-01/
    FEERanges['c_a'] = [0.0, 10e3] # making the same as 50% of max c for now
    alpha_deg_maxmin = 10 # Slope randomization is .1 rad= +-5.7 deg, but terrain randomization also means we can have higher slopes
    FEERanges['alpha'] = [-alpha_deg_maxmin*torch.pi/180, alpha_deg_maxmin*torch.pi/180]
    allowed_res_alpha_ = 5*torch.pi/180 # allow the network to correct up to 5 degrees
    FEERanges['alpha_res'] = [-allowed_res_alpha_, allowed_res_alpha_]
    # The 2 degree buffer is arbitrary, but shouldn't be 0 as this results in the nan values
    # rho_buffer_deg = 2
    # # rho is set to 10 deg for all of our tests based on alpha=0 (flat ground) and a fixed blade angle, but for sloped terrain it could be larger
    # FEERanges['rho'] = [(0.0+rho_buffer_deg)*torch.pi/180, (180 - alpha_deg_maxmin)*torch.pi/180]
    # Changing range so that it will plot better. Clipping still allow larger values though
    rho_deg_maxmin = alpha_deg_maxmin
    rho_deg_nominal = 80
    FEERanges['rho'] = [(rho_deg_nominal-rho_deg_maxmin)*torch.pi/180, (rho_deg_nominal+rho_deg_maxmin)*torch.pi/180]
    allowed_res_rho_ = allowed_res_alpha_ # allow the network to correct up to 5 degrees
    FEERanges['rho_res'] = [-allowed_res_rho_, allowed_res_rho_]
    FEERanges['w'] = [0.0, 1.850] # 1.850 is the width of the CTL blade
    allowed_res_w_ = 0.1 # allow the network to correct up to 10 cm
    FEERanges['w_res'] = [-allowed_res_w_, allowed_res_w_]
    FEERanges['Q'] = [0.0, 15e3] # Max force of the tool is 30,000 N in the x direction and 20,000 in the positive z, but that doesn't really correspond to surcharge...
    allowed_res_Q_ = 5e3 # allow the network to correct up to 5 kN
    FEERanges['Q_res'] = [-allowed_res_Q_, allowed_res_Q_]
    nominal_s_q = 1.0
    # # TODO: add in after plotting
    s_q_maxmin = 0.2 # Allow for beter scaling of the in the plots
    FEERanges['s_q'] = [nominal_s_q-s_q_maxmin, nominal_s_q+s_q_maxmin] # surcharge contribution factor. nominally will be 0.5
    allowed_res_s_q_ = 0.2 # allow the network to correct up to 10%
    FEERanges['s_q_res'] = [-allowed_res_s_q_, allowed_res_s_q_]
    FEERanges['d'] = [0.0, 0.30] # 0.0.760 is the height of the CTL blade, but we only allow the blade to go down to 0.3 in the controller. the depth of cut will be less than this when rho < 90 deg], we are allowing for negative values here even though they are clipped in the FEE
    allowed_d_res_ = 0.05 # 10 cm
    FEERanges['d_res'] = [-allowed_d_res_, allowed_d_res_]
    # The 2 degree buffer is arbitrary
    # beta_buffer_deg = 2
    # Not fed to the integration network, but these values will affect the regularization weighting.
    # TODO: May need to lower range if having issues with beta being too large
    # FEERanges['beta'] = [(0.0+beta_buffer_deg)*torch.pi/180, (180- beta_buffer_deg)*torch.pi/180] # Technically beta could be 180 if the failure wedge is tall and skinny (i.e. failure point is touching blade as the surface)
    # This is a bit hacky, but based on graphing beta for the known alpha, rho, and range of delta and phi values
    # Beta should be somewhere in this range. Ideally this would be taken care of by another loss function, but this is a quick fix
    # FEERanges['beta'] = [0.2, 0.3] # Making a lot smaller to encourage smaller values
    # FEERanges['beta'] = [0.2, 0.6]
    allowed_beta_res_ = 0.1
    FEERanges['beta_res'] = [-allowed_beta_res_, allowed_beta_res_]
    FEERanges['beta'] = [torch.pi/4 - 0.5*FEERanges['phi'][1], torch.pi/4 - 0.5*FEERanges['phi'][0]] # Could increase range by res beta, but that would just change scaling of the regularization
    angsum_buffer_deg = 2
    # angsum = delta + rho + phi + beta
    FEERanges['angsum'] = [(0.0+angsum_buffer_deg)*torch.pi/180, (180- angsum_buffer_deg)*torch.pi/180]# No idea what range should be here, but singularity at pi and 0
    FEERanges['vx'] = [0, 1] # Max commanded velocity is 1 m/s
    FEERanges['vz'] = [-1, 1] # Not sure what this should be exactly
    FEERanges['delta_leq_phi'] = FEERanges['delta'] # phi - delta >= 0 # shouldn't really be used now, but would be cleaner if we did
    # Adding range for N_gamma_beta as IDK where else to put it
    FEERanges['N_gamma_beta'] = [1.0, 10.0] # TODO: Revisit these values, this is just a guess
    FEERanges['dN_gamma_beta'] = [-10, 10] # Somewhat arbitrary, but comes from graphing dN_gamma_beta
    FEERanges['N_c'] = [1, 10] # Somewhat arbitrary, but comes from graphing N_c

    # Use FEERanges for determining a reasonable normalization range for the FEE_param uncertainties
    # This is used for the loss function
    # These will have the same keys as FEERanges, but with _logvar appended
    for param_name in metadata_FEE_param_names: # Has the same order as metadata_FEE_param_names
        FEERanges[param_name+'_logvar'] = compute_logvar_ranges(FEERanges[param_name], min_range_scale=0.05, max_range_scale=1.0, method='uniform')
        # Also add in logvar ranges for the nn estimated logvars and the nullspace
        FEERanges[param_name+'_logvar_nn'] = FEERanges[param_name+'_logvar'].copy()
        FEERanges[param_name+'_logvar_null'] = FEERanges[param_name+'_logvar'].copy()
        # Also add regularization bounds for the logvars
        FEERegBounds[param_name+'_logvar'] = FEERanges[param_name+'_logvar'].copy()
        # Add clipping at a higher values for the logvars to allow for the network to estimate larger uncertainties if necessary
        FEEClipBounds[param_name+'_logvar'] = compute_logvar_ranges(FEERanges[param_name], min_range_scale=0.05, max_range_scale=1.0, method='normal-max',std=1)


    # Convert to tensors
    # for key in FEEClipBounds.keys():
    #     FEEClipBounds[key] = torch.tensor(FEEClipBounds[key], dtype=torch.float32)
    # for key in FEERegBounds.keys():
    #     FEERegBounds[key] = torch.tensor(FEERegBounds[key], dtype=torch.float32)
    for key in FEERanges.keys():
        FEERanges[key] = torch.tensor(FEERanges[key], dtype=torch.float32)

    return FEEClipBounds, FEERegBounds, FEERanges

def build_FEE_Metadata_std(FEERanges, metadata_FEE_param_names):
    # Dict that hold standard deviations for the metadata fee_params that is used for default values for the uncertainties
    # Many of these will be overriden by the network or the data, but this will allow us to control the variances
    # of the parameters that we don't want the network to estimate the uncertainty for.

    FEE_Metadata_std = {}
    # None means we want to force the network to estimate the uncertainty
    # This is somewhat arbitrary and may require tuning
    range_scale = 0.01 # 1% of the range of the parameter is considered the default uncertainty, i.e. fairly accurate
    method = 'normal-max'
    for key in metadata_FEE_param_names:
        FEE_Metadata_std[key] = compute_std_from_range(FEERanges[key], method=method, std=3)*range_scale

    return FEE_Metadata_std

def compute_covar_ranges(std, param, min_range_scale=0.05, max_range_scale=1.0):
    # Compute normalization ranges for covariance matrix based on the range of the parameter and the scaling factors
    # The std deviation for param represents the variation of the parameter itself, but
    # we want to find the range for the estimated covariance matrix for that parameter
    # Since we don't have any measurements of the covariance matrix we must find a way to estimate its range
    # for normalization purposes. To do this, we assume that since the parameter itself has a variance of std^2
    # Then the variance of the paramter std dev estimate will range between a scaled version of the parameter variance.
    # i.e. the variance of the std dev estimate will be between std^2*min_range_scale^2 and std^2*max_range_scale^2
    # Assumed 2x2 covariance for now
    var_min = (std[param] * min_range_scale)**2
    var_max = (std[param] * max_range_scale)**2
    # Compute the offdiag variance range too
    # Note that we aren't actually using the covariance of the cuttingForce to compute the covariance of the end2end logvars
    # This is just used for normalization, so it doesn't really matter as long as we choose a reasonable range
    # and the covariance matrix is symmetric positive semidefinite
    # By cauchy-schwarz the covariance of the end2end variance is bounded by the product of the stds
    # |E{(X-E(X))(Y-E(Y))}|^2 <= E{(X-E(X))^2}*E{(Y-E(Y))^2} = var(X)*var(Y)
    # Taking the square root of both sides gives us the upper bound of the covariance
    # Now the covariance may actually be negative, and we need to accomodate that.
    # Therefore the minimum and maximum correspond to positive and negative covariance of the maximum magnitude
    # We will choose this maximum theoertical value to compute both the min and max offdiag values
    var_max_offdiag = torch.abs(std[param][0]*std[param][1]*max_range_scale**2)
    var_min_offdiag = -var_max_offdiag
    # Convert zero-dimensional tensors to one-dimensional tensors
    if var_min_offdiag.dim() == 0:
        var_min_offdiag = var_min_offdiag.unsqueeze(0)
    if var_max_offdiag.dim() == 0:
        var_max_offdiag = var_max_offdiag.unsqueeze(0)
    # Combine the on and off diag ranges inserting the offdiag range in the middle to enable use of the 
    # triu_indicies functions to generate the covariance matrix
    idx = 1
    covar_triu_min = torch.cat([var_min[:idx], var_min_offdiag, var_min[idx:]], dim=0)
    covar_triu_max = torch.cat([var_max[:idx], var_max_offdiag, var_max[idx:]], dim=0)
    covar_min = torch.zeros((2,2), dtype=torch.float32)
    covar_max = torch.zeros((2,2), dtype=torch.float32)
    row_inds, col_inds = torch.triu_indices(2,2)
    # Fill in the covariance matrix
    covar_min[row_inds, col_inds] = covar_triu_min
    covar_min.T[row_inds, col_inds] = covar_triu_min
    covar_max[row_inds, col_inds] = covar_triu_max
    covar_max.T[row_inds, col_inds] = covar_triu_max
    # Add the end2end covariance range to the ranges dictionary
    covar_range = torch.stack([covar_min, covar_max])
    return covar_range

def build_end2end_norms(std, mean, add_end2end_uncertainty=True):
    # Don't use same norm keys for end2end as cuttingForce as the mean will be non-zero, and it doesn't make sense to assume a non-zero mean
    end2end_norm_scale = 0.1 # the end2end values are assumed to have a std of 10% of the cuttingForce (i.e. the cuttingForce is 10x larger than the end2end)
    std['end2end'] = std['cuttingForce'] * end2end_norm_scale
    if std['end2end'][0] == 0.0 or std['end2end'][1] == 0.0:
        raise ValueError("std['end2end'] is 0.0. This will result in a nan when we normalize the end2end logvars.")
    mean['end2end'] = torch.zeros_like(mean['cuttingForce']) # Assume zero mean for end2end

    # Compute the range of the end2end covariance for normalizing the end2end covariance matrix using a range method
    if add_end2end_uncertainty:
        min_range_scale=0.05
        max_range_scale=1.0
        range = compute_covar_ranges(std, 'end2end', min_range_scale=min_range_scale, max_range_scale=max_range_scale)
        # Add the end2end covariance range to the ranges dictionary
        end2end_covar_ranges = {'end2end_covar' : range}
    else:
        end2end_covar_ranges = {}
    
    return std, mean, end2end_covar_ranges

def build_same_norm_keys_dict():
    # For normalizing the fee portion of the cutting force
    same_norm_keys_dict = {'cuttingForce_FEE': {'same_norm_key': 'cuttingForce', 'scale': 1.0}}
    return same_norm_keys_dict

def build_force_covar_ranges(std, physics_infused=False):
    # If we aren't physics infused but we are doing uncertainty then we need to estimate a variance for the output force
    min_range_scale=0.05
    max_range_scale=1.0
    # CTLREVIEW - cuttingForce vs cutting_force might need fixed or could do it in the metadata import instead
    range = compute_covar_ranges(std, 'cuttingForce', min_range_scale=min_range_scale, max_range_scale=max_range_scale)
    # Add the cuttingForce covariance range to the ranges dictionary
    force_covar_ranges = {'cuttingForce_covar' : range}
    if physics_infused:
        force_covar_ranges['cuttingForce_FEE_covar'] = range
        # Add in ranges for the Sigma_Fxx_fee_contrib, Sigma_Fzz_fee_contrib, Sigma_Fxz_fee_contrib
        # These are the contributions to the force covariance from the FEE parameters
        # We will assume that these are 100% of the force covariance for simplicty
        J_keys = get_metadata_FEE_param_names()
        del J_keys[J_keys.index('s_q')] # s_q is not currently estimatable or computed by the FEE Jacobian
        n_el = len(J_keys)
        # Add a dimension for the number of elements after the first dimension
        # should be (min/max, J element, 2x2cov) = (2, n_el, 2, 2)
        force_covar_ranges['Sigma_F_fee_contrib'] = range.unsqueeze(dim=1).expand(-1,n_el,-1,-1).clone() # Clone to avoid in place modification possibly used in normalization

    return force_covar_ranges


class TransformMetadata(object):
    """Apply any fixes to metadata that may be required
        Fix friction angles in metadata so that instead of tan(phi) it is phi
        Compute soil tool angle from blade angle
    """
    # CTLREVIEW - This is where the the blade_velocity should be transformed to the FEE frame using the blade_position and blade_orientation (see FEE.py)

    def __init__(self, metadata_FEE_param_names, correct_friction_angles=True, pred_len=10, vel_filter_window=5, s_q_default=0.5, EM_data=False, old_pos=True, extra_EM_metadata_keys=[], apply_extra_em_transform=True):
        self.correct_friction_angles = correct_friction_angles
        # List that determines the order of the FEE parameters in the metadata field 'FEE_params'
        self.metadata_FEE_param_names = metadata_FEE_param_names

        # Set the dattype for all but the boolean flags to be a float32
        self.dtype = np.float32
        # The length of time backwards from the end of the sample that will be included
        # in the metadata.
        self.pred_len = pred_len
        # The length of the moving average window used to filter the velocity
        self.vel_filter_window = vel_filter_window
        # The default value for the surcharge contribution factor
        self.s_q_default = np.array(s_q_default, dtype=self.dtype)
        # If the data is from the EM dataset then we need to handle the metadata differently
        self.EM_data = EM_data
        # Keep list of extra em metadata keys that we want to include in the metadata
        self.extra_EM_metadata_keys = extra_EM_metadata_keys
        # Force the extra EM metadata to be transformed
        self.apply_extra_em_transform = apply_extra_em_transform
        # If the data is from the old position dataset then we need to handle the metadata differently
        self.old_pos = old_pos

    def assert_processed(self,metadata):
        key = 'metadata_processed'
        if key in metadata:
            raise Exception("Metadata already processed")
        return

    def __call__(self, data):
        self.assert_processed(data['metadata'])
        metadata = self.transform_data(data)

        # Set metadata_processed to true
        metadata['metadata_processed'] = True

        return metadata

    def transform_data(self, data):
        metadata = data['metadata']
        if self.EM_data:
            em_metadata = data['em_metadata']
        if self.correct_friction_angles:
            # Interpolation of the soil params from the soil tables int the vortex .vxr files should be done after atan
            # not before. This means that for larger angles the values will be incorrect because atan is only linear with a slope of 1
            # to a value of around .4. The values won't be too far off, but it is something to be aware of.
            warnings.warn("Applying atan() to correct phi and delta, but this will result in poor values for larger angles.")
            metadata['soil_internal_friction_angle'] = np.arctan(metadata['soil_internal_friction_angle'], dtype=self.dtype) 
            metadata['soil_tool_friction_angle'] = np.arctan(metadata['soil_tool_friction_angle'], dtype=self.dtype)
        
        if 'surcharge_contribution_factor' not in metadata:
            metadata['surcharge_contribution_factor'] = self.s_q_default

        # A portion of these params from the metadata will be overwritten by the network estimates
        if 'soil_internal_friction_angle' in metadata:
            metadata['phi'] = np.array(metadata['soil_internal_friction_angle'], dtype=self.dtype)
        if 'soil_cohesion' in metadata:
            metadata['c'] = np.array(metadata['soil_cohesion'], dtype=self.dtype)
        if 'soil_moist_unit_weight' in metadata:
            metadata['gamma'] = np.array(metadata['soil_moist_unit_weight'], dtype=self.dtype)
        if 'soil_tool_friction_angle' in metadata:
            metadata['delta'] = np.array(metadata['soil_tool_friction_angle'], dtype=self.dtype)
        if 'soil_tool_adhesion' in metadata:
            metadata['c_a'] = np.array(metadata['soil_tool_adhesion'], dtype=self.dtype)

        if self.EM_data:
            # Assume data has already been appropriately chunked in DozerSoilDataset
            # i.e. the last pred_len samples are the ones we want to use
            alpha = np.array(em_metadata['alpha'], dtype=self.dtype)
            rho = np.array(em_metadata['rho'], dtype=self.dtype)
            w = np.array(em_metadata['w'], dtype=self.dtype)
            Q = np.array(em_metadata['Q'], dtype=self.dtype)
            d = np.array(em_metadata['d'], dtype=self.dtype)
        else:
            if 'alpha' in metadata:
                alpha = np.array(metadata['alpha'], dtype=self.dtype)
            else:
                warnings.warn("Alpha not in metadata. Setting to 0.0")
                alpha = np.array(0.0, dtype=self.dtype) # soil_surface_angle
            rho = np.array((90-metadata['blade_angle_deg'])*np.pi/180,dtype=self.dtype) # soil_tool_angle
            w = np.array(metadata['tool_width'], dtype=self.dtype)
            Q = data['surchargeForce'][-self.pred_len:,0] #data['surchargeForce'][-1,0]
            soil_surface_height = np.array(metadata['cut_depth_offset'], dtype=self.dtype)
            if self.old_pos:
                d_prime = -(data['position'][-self.pred_len:,2] - soil_surface_height)
            else:
                soil_height = np.tan(alpha)*(data['position'][-self.pred_len:,0]+metadata['blade_x_offset']) + metadata['soil_slope_z_offset']
                d_prime = soil_height -(data['position'][-self.pred_len:,1] - soil_surface_height)
            # TODO: Move all FEE calcs into single file that can be referenced across all places in the code
            d = d_prime * np.sin(rho)/np.sin(rho-alpha)

        
        metadata['alpha'] = alpha
        metadata['rho'] = rho
        metadata['w'] = w
        metadata['Q'] = Q
        metadata['d'] = d
        for key in self.extra_EM_metadata_keys:
            if self.apply_extra_em_transform:
                # We will convert the variance values to std dev values (Note the key name does not change though for simplicity)
                val = np.sqrt(em_metadata[key])
            else:
                val = em_metadata[key]
            # We want to replace any nAn values with the default value, but want to do this after we have taken the square rooth for variance values
            # These should all be variances at this point so we can select a default value that indicates no variance available
            # i.e. the variance is 0.0 or -1.0. We will use -1.0 as the default value to avoid confusion with low variance ests.
            invalid_mask = np.isnan(val)
            # Replace any inf values with the default value
            invalid_mask = np.logical_or(invalid_mask, np.isinf(val))
            if val.shape == ():
                if invalid_mask:
                    val = -1.0
            else:
                val[invalid_mask] = -1.0
            metadata[key] = np.array(val, dtype=self.dtype)

        # Metadata params that are partially derived from the time series data
        # metadata['s_q'] = np.array(metadata['surcharge_contribution_factor'], dtype=self.dtype)
        # Overwrite the metadata value with s_q = 1.0 since we are representing the entire force with the FEE not just the heightmap portion.
        # i.e. Vortex uses the FEE plus the DEM forces to compute the total force. They set s_q to .5, but since we aren't using a DEM portion
        # to predict forces then we need the FEE to predict the entire force. This is a bit of a hack, but it should work for now.
        metadata['s_q'] = np.array(1.0, dtype=self.dtype)
        if 'cut_depth_offset' in metadata:
            soil_surface_height = metadata['cut_depth_offset']
        # TODO: Move all FEE calcs into single file that can be referenced across all places in the code
        if 'phi' in metadata:
            metadata['beta'] = (np.pi/4 - 0.5*metadata['phi']).astype(self.dtype)#https://eng.libretexts.org/Bookshelves/Civil_Engineering/Book%3A_The_Delft_Sand_Clay_and_Rock_Cutting_Model_(Miedema)/02%3A_Basic_Soil_Mechanics/2.10%3A_Passive_Soil_Failure
        # Pull out the blade velocity depending on the data source
        # Old simple vortex model
        if 'velocity' in data:
            vel_F = data['velocity']
        # CTL Vortex model
        elif 'blade_linear_velocity' in data:
            # We have the blade velocity in the map frame
            vel_M = data['blade_linear_velocity']
            # We need to transform this blade velocity into a coordinate frame with the z axis aligned with the world z axis
            # and the x axis aligned with the projection of the blade x axis onto the world xy plane. Let us refer to this new frame
            # as the FEE frame F.
            # Given how we chunk the data into sample_len chunks with pred_len sweeps, and the fact that the real sweep data is sometimes shorter than pred_len,
            # and is therefore padded, we use the valid_pred_len to ensure this padding doesn't affect the training negatively. We want to obtain the velocity
            # with respect to the FEE frame F as defined as the pose at the beginning of the unpadded sweep starting at data['metadata']['valid_pred_len']
            # from the end of the sample.
            sweep_start = data['metadata']['valid_pred_len']
            T_FM = get_FEE_transform(data['blade_position'][-sweep_start], data['blade_orientation'][-sweep_start])
            # Extract the rotation matrix and ensure it is broadcasted correctly
            R_FM = T_FM[0, :3, :3]  # Extract the 3x3 rotation matrix from the first transform
            # Transform the velocity into the FEE frame
            vel_F = np.einsum('ij,kj->ki', R_FM, vel_M)

            # Hacky fix to correct alpha value
            # Will have to comment back out for verison 1
            metadata['rho'] -= 18.3*np.pi/180
        else:
            raise Exception("No velocity data found in the dataset")
        
        # apply a simple moving average filter to the velocity to reduce noise
        neg_start = self.pred_len+self.vel_filter_window-1
        neg_start = min(neg_start, len(vel_F))
        metadata['vx'] = np.convolve(vel_F[-(neg_start):,0], np.ones(self.vel_filter_window, dtype=self.dtype)/self.vel_filter_window, mode='full')[-(self.pred_len+self.vel_filter_window-1):-(self.vel_filter_window-1)]
        metadata['vz'] = np.convolve(vel_F[-(neg_start):,2], np.ones(self.vel_filter_window, dtype=self.dtype)/self.vel_filter_window, mode='full')[-(self.pred_len+self.vel_filter_window-1):-(self.vel_filter_window-1)]


        # Remove transforms
        if 'T_chassis_to_flidar' in metadata:
            del metadata['T_chassis_to_flidar']
        if 'T_chassis_to_rlidar' in metadata:
            del metadata['T_chassis_to_rlidar']
        if 'T_chassis_to_blade' in metadata:
            del metadata['T_chassis_to_blade']
        # Could ensure all FEE params are self.dtype by this
        # for key in self.metadata_FEE_param_names:
        #     metadata[key] = np.array(metadata[key], dtype=self.dtype)
        return metadata

class TransformMetadataWithVariances(TransformMetadata):
    """Extend the TransformMetadata class to include the log variances of the FEE parameters"""

    # CTLREVIEW - Will have to modify this in concert with TransformMetadata

    def __init__(self, metadata_FEE_param_names, metadata_std, correct_friction_angles=True, pred_len=10, vel_filter_window=5, s_q_default=0.5, EM_data=False, old_pos=True, extra_EM_metadata_keys=[], apply_extra_em_transform=True):
        super().__init__(metadata_FEE_param_names, correct_friction_angles=correct_friction_angles, pred_len=pred_len, vel_filter_window=vel_filter_window, s_q_default=s_q_default, EM_data=EM_data, old_pos=old_pos, extra_EM_metadata_keys=extra_EM_metadata_keys, apply_extra_em_transform=apply_extra_em_transform)
        self.metadata_std = metadata_std
        self.metadata_logvar = {}
        for key in metadata_std.keys():
            if metadata_std[key] == 0.0 :
                raise Exception("Metadata std for {} is 0.0. This will result in a nan logvar".format(key))
            self.metadata_logvar[key] = torch.log(metadata_std[key]**2)

    def __call__(self, data):
        self.assert_processed(data['metadata'])
        metadata = super().transform_data(data)
        # Add the logvariances of the FEE parameters. Some may come from the metadata_std
        # and some may come from the the data from this frame if it varies over time
        # A porition of these uncertainties will be overwritten by the network estimates
        for param_name in self.metadata_FEE_param_names:
            param_logvar_name = param_name + '_logvar'
            if param_name in self.metadata_logvar.keys():
                metadata[param_logvar_name] = self.metadata_logvar[param_name]
            else:
                metadata[param_logvar_name] = None
            
        # Override any logvars here that we want to be a function of the data (variable over time)
        # Don't override here anymore because we are switching to having the model predict
        # the force at each point in time given a varying vx, vz, Q, and d. i.e. no averaging
        # min_v_std = 0.001 # 0.1 cm/s
        # vx_std = np.clip(np.std(data['velocity'][-self.avg_window:,0]), a_min=min_v_std, a_max=None)
        # vz_std = np.clip(np.std(data['velocity'][-self.avg_window:,2]), a_min=min_v_std, a_max=None)
        # metadata['FEE_params_logvars'][self.metadata_FEE_param_names.index('vx')] = np.log(vx_std**2)
        # metadata['FEE_params_logvars'][self.metadata_FEE_param_names.index('vz')] = np.log(vz_std**2)
        # # TODO: Consider adding logvars for d, Q, etc.

        # Set metadata_processed to true
        metadata['metadata_processed'] = True

        return metadata

class CorrectDataset(object):
    """Apply any corrections required to the non-metadata portion of the dataset
    """

    def __init__(self, remove_gravity=False):
        # CTLREVIEW - Could put transforms here, but will probably just make a new class
        self.remove_gravity = remove_gravity
        self.mass = 400 # kg

    def __call__(self, sample):
        # Remove gravity from z force if requested
        if self.remove_gravity:
            # Hardcode mass. Gravity is now being removed before data collection so this won't be needed
            sample['cuttingForce'][:,1] -= self.mass * 9.81

        return sample

class NormalizeDozerSoil(object):
    """Normalize the dataset to have zero mean and unit variance
    """

    def __init__(self, mean, std, ranges, metadata_FEE_param_names, FEE_metadata_norm_method, same_norm_keys_dict, accelerator='gpu'):
        self.mean = mean
        self.std = std
        self.gauss_keys = list(self.mean.keys())
        self.gauss_metadata_keys = list(self.mean['metadata'].keys())
        self.ranges = ranges # Ranges dictionary. Includes individual fee param ranges and param logvar ranges
        self.rng_keys = list(self.ranges.keys())
        self.metadata_FEE_param_names = metadata_FEE_param_names
        self.FEE_metadata_norm_method = FEE_metadata_norm_method # 'range' or 'gaussian' # I don't think gaussain is working right now
        # Has the following format: {'new_key_name': {'same_norm_key': 'existing_norm_key', 'scale': scalar}}
        # e.g. {'end2end': {'same_norm_key': 'cuttingForce', 'scale': 0.1} means use the same normalization as cuttingForce but scale it by 0.1
        self.same_norm_keys_dict = same_norm_keys_dict 
        self.same_norm_keys = list(self.same_norm_keys_dict.keys())
        # translation between pytorch lightning accelerator and device nomenclature
        if accelerator == 'gpu':
            self.device = 'cuda'
    
    def can_normalize(self, key):
        return key in self.gauss_keys or key in self.rng_keys or key in self.same_norm_keys

    def __call__(self, sample, scale_only=False):
        # the Scale only param is useful for derivatives of parameters i.e. the jacobian
        # It doesn't offset the value an insead just scales it
        nkey = 'normalized'
        # Check if the sample has already been normalized
        # if the key 'normalized' is in the metadata and any are True
        # If it isn't in the metadata assume that it is unnormalized
        if nkey in sample['metadata'] and torch.any(sample['metadata'][nkey]):
            raise Exception("Sample already normalized")
        
        norm_sample = {'metadata': {}}
        
        keys = list(sample.keys())
        for key in keys:
            if key == 'metadata':
                metadata = self.normalize_metadata(sample[key], scale_only=scale_only)
                if metadata is not None:
                    norm_sample[key] = metadata
                else:
                    # No FEE params to normalize. Skip normalizing the metadata
                    continue
            elif key in self.gauss_keys: # Default to gaussian normalization for non-metadata keys
                norm_sample[key] = self.apply_gaussian_normalization(sample[key], self.mean[key], self.std[key], scale_only=scale_only)
            elif key in self.rng_keys: # For all non-FEE parameters that are in the ranges dict, e.g. N_gamma_beta
                norm_sample[key] = self.apply_range_normalization(sample[key], self.ranges[key], scale_only=scale_only)
            elif key in self.same_norm_keys: # This same norm keys won't support metadata currently
                norm_key = self.same_norm_keys_dict[key]['same_norm_key']
                scale = self.same_norm_keys_dict[key]['scale']
                if norm_key in self.gauss_keys:
                    norm_sample[key] = self.apply_gaussian_normalization(sample[key], self.mean[norm_key], self.std[norm_key], scale=scale, scale_only=scale_only)
                elif norm_key in self.rng_keys:
                    norm_sample[key] = self.apply_range_normalization(sample[key], self.ranges[norm_key], scale=scale, scale_only=scale_only)
                else:
                    raise Exception("Invalid same norm key")
            else:
                # Don't normalize this key
                norm_sample[key] = sample[key]
        
        # Set normalized to true
        if nkey in norm_sample['metadata']:
            norm_sample['metadata'][nkey] = torch.ones_like(norm_sample['metadata'][nkey], dtype=torch.bool, device=norm_sample['metadata'][nkey].device)
        else:
            norm_sample['metadata'][nkey] = torch.tensor(1,device=self.device, dtype=torch.bool)
        return norm_sample
    
    def apply_gaussian_normalization(self, samp, mean, std, scale=1.0, scale_only=False):
        # This is a bit hacky as prior to training the model the validation sample passed in are on the CPU
        # after training begins I believe that the sample is on the GPU, but not sure
        if type(samp) is not torch.Tensor:
            samp = torch.tensor(samp, dtype=torch.float32)
        # Move all values to the accelerator device
        if samp.device.type != self.device:
            samp = samp.to(self.device)
        if mean.device.type != self.device:
            mean = mean.to(self.device)
            std = std.to(self.device)
        if scale_only:
            norm_samp = samp / (std*scale)
        else:
            norm_samp = (samp - mean*scale)/(std*scale)
        return norm_samp
    
    # Can be called independently of the __call__ method for normalizaiong of individual parameters
    # This could include params that are not part of metadata_FEE_param_names
    # Normalize the FEE Params to be within the range [-1,1] instead of mean and std from dataset
    def apply_range_normalization(self, samp, v_range, scale=1.0, scale_only=False):
        if type(samp) is not torch.Tensor:
            samp = torch.tensor(samp, dtype=torch.float32)
        # Move all values to the accelerator device
        if samp.device.type != self.device:
            samp = samp.to(self.device)
        if v_range.device.type != self.device:
            v_range = v_range.to(self.device)
        Vrange = v_range*scale # Don't modify the original range
        if scale_only:
            norm_samp = samp / (Vrange[1] - Vrange[0])
        else:
            norm_samp = (samp - Vrange[0]) / (Vrange[1] - Vrange[0]) * 2 - 1
        return norm_samp
    
    def apply_range_normalization_by_key(self, samp, key, scale=1.0, scale_only=False):
        if key not in self.rng_keys:
            raise Exception("Invalid key")
        return self.apply_range_normalization(samp, self.ranges[key], scale=scale, scale_only=scale_only)
    
    def apply_gaussian_normalization_by_key(self, samp, key, scale=1.0, scale_only=False):
        if key not in self.gauss_keys:
            raise Exception("Invalid key")
        return self.apply_gaussian_normalization(samp, self.mean[key], self.std[key], scale=scale, scale_only=scale_only)
    
    def normalize_metadata(self, metadata, scale_only=False):
        norm_metadata = {}
        # Possibly add in if statement to see if we are even attempting to normalize fEE params
        if [self.can_normalize(mkey) for mkey in metadata.keys()].count(True) == 0:
            # No FEE params to normalize. Skip normalizing the metadata
            return None
        elif 'metadata_processed' not in metadata:
            raise Exception("Metadata has not been processed yet")
        for metadata_key in metadata.keys():
            # Now normalize the FEE_params 
            if self.FEE_metadata_norm_method == 'range' and metadata_key in self.ranges.keys():
                norm_metadata[metadata_key] = self.apply_range_normalization(metadata[metadata_key], self.ranges[metadata_key], scale_only=scale_only)
            elif self.FEE_metadata_norm_method == 'gaussian' and metadata_key in self.mean['metadata'].keys():
                norm_metadata[metadata_key] = self.apply_gaussian_normalization(metadata[metadata_key], self.mean['metadata'][metadata_key], self.std['metadata'][metadata_key], scale_only=scale_only)
            else:
                # Don't normalize this key
                norm_metadata[metadata_key] = metadata[metadata_key]
        return norm_metadata

class InverseNormalize(object):
    """Apply the Inverse of the Normalization for getting value in real units
    """

    def __init__(self, mean, std, ranges, FEE_metadata_norm_method, same_norm_keys_dict, accelerator='cuda'):
        self.mean = mean
        self.std = std
        self.gauss_keys = list(mean.keys())
        self.gauss_metadata_keys = list(mean['metadata'].keys())
        self.ranges = ranges # Ranges dictionary.Only includes individual fee param ranges and param logvar ranges
        self.rng_keys = list(ranges.keys())
        self.FEE_metadata_norm_method = FEE_metadata_norm_method # 'range' or 'gaussian'
        # Has the following format: {'new_key_name': {'same_norm_key': 'existing_norm_key', 'scale': scalar}}
        # e.g. {'end2end': {'same_norm_key': 'cuttingForce', 'scale': 0.1} means use the same normalization as cuttingForce but scale it by 0.1
        self.same_norm_keys_dict = same_norm_keys_dict 
        self.same_norm_keys = list(self.same_norm_keys_dict.keys())
        # translation between pytorch lightning accelerator and device nomenclature
        if accelerator == 'gpu':
            self.device = 'cuda'

    def __call__(self, sample, scale_only=False):
        nkey = 'normalized'
        # If any element in the sample is not normalized then raise an exception
        if torch.any(torch.logical_not(sample['metadata'][nkey])):
            raise Exception("Sample not normalized")
        
        inv_sample = {'metadata': {}}
        
        keys = list(sample.keys())
        # if 'metadata' in keys:
        #     keys.remove('metadata')
        for key in keys:
            if key == 'metadata':
                inv_sample[key] = self.inverse_normalize_metadata(sample[key], scale_only=scale_only)
            elif key in self.gauss_keys: # Default to gaussian normalization for non-metadata keys
                inv_sample[key] = self.apply_inverse_gaussian_normalization(sample[key], self.mean[key], self.std[key], scale_only=scale_only)
            elif key in self.rng_keys: # For all non-FEE parameters that are in the ranges dict, e.g. N_gamma_beta
                inv_sample[key] = self.apply_inverse_range_normalization(sample[key], self.ranges[key], scale_only=scale_only)
            elif key in self.same_norm_keys:
                norm_key = self.same_norm_keys_dict[key]['same_norm_key']
                scale = self.same_norm_keys_dict[key]['scale']
                if norm_key in self.gauss_keys:
                    inv_sample[key] = self.apply_inverse_gaussian_normalization(sample[key], self.mean[norm_key], self.std[norm_key], scale=scale, scale_only=scale_only)
                elif norm_key in self.rng_keys:
                    inv_sample[key] = self.apply_inverse_range_normalization(sample[key], self.ranges[norm_key], scale=scale, scale_only=scale_only)
                else:
                    raise Exception("Invalid same norm key")    
            else:
                # Don't inverse normalize this key
                inv_sample[key] = sample[key]
        
        # Set normalized to false
        if nkey in inv_sample['metadata']:
            inv_sample['metadata'][nkey] = torch.zeros_like(inv_sample['metadata'][nkey], dtype=torch.bool, device=inv_sample['metadata'][nkey].device)
        else:
            inv_sample['metadata'][nkey] = False
            # TODO: Possibly return elementwise normalization status... how to figure out size...
            # sample['metadata'][nkey] = torch.zeros_like(sample['metadata'][nkey], dtype=torch.bool, device=sample['metadata'][nkey].device)
        return inv_sample
    
    def apply_inverse_gaussian_normalization(self, samp, mean, std, scale=1.0, scale_only=False):
        # This is a bit hacky as prior to training the model the validation sample passed in are on the CPU
        # after training begins I believe that the sample is on the GPU, but not sure
        if type(samp) is not torch.Tensor:
            samp = torch.tensor(samp, dtype=torch.float32)
        # Move all values to the accelerator device
        if samp.device.type != self.device:
            samp = samp.to(self.device)
        if mean.device.type != self.device:
            mean = mean.to(self.device)
            std = std.to(self.device)
        stds = std*scale
        means = mean*scale
        if scale_only:
            inv_samp = samp*stds
        else:
            inv_samp = (samp*stds)+means
        return inv_samp
    
    # Can be called independently of the __call__ method for normalizaiong of individual parameters
    # This could include params that are not part of metadata_FEE_param_names
    # Inverse Normalize the FEE Params using ranges instead of mean and std from dataset
    def apply_inverse_range_normalization(self, samp, v_range, scale=1.0, scale_only=False):
        if type(samp) is not torch.Tensor:
            # Move to the accelerator. This will cause the range to be moved as well
            samp = torch.tensor(samp, dtype=torch.float32).to(self.device)
        # Move all values to the accelerator device
        if samp.device.type != self.device:
            samp = samp.to(self.device)
        if v_range.device.type != self.device:
            v_range = v_range.to(self.device)
        Vrange = v_range*scale
        if scale_only:
            inv_samp = samp*(Vrange[1] - Vrange[0])
        else:
            inv_samp = ((samp +1)*(Vrange[1] - Vrange[0])/2) + Vrange[0]
        return inv_samp
    
    def inverse_normalize_metadata(self, metadata, scale_only=False):
        inv_metadata = {}
        for metadata_key in metadata.keys():
            # Now Inverse normalize the FEE_params
            if self.FEE_metadata_norm_method == 'range' and metadata_key in self.ranges.keys():
                inv_metadata[metadata_key] = self.apply_inverse_range_normalization(metadata[metadata_key], self.ranges[metadata_key], scale_only=scale_only)
            elif self.FEE_metadata_norm_method == 'gaussian' and metadata_key in self.mean.keys():
                inv_metadata[metadata_key] = self.apply_inverse_gaussian_normalization(metadata[metadata_key], self.mean[key][metadata_key], self.std[key][metadata_key], scale_only=scale_only)
            else:
                # Don't inverse normalize this key
                inv_metadata[metadata_key] = metadata[metadata_key]
        return inv_metadata

class RemoveEMMetadata(object):
    """
    Remove the EM metadata from the sample as it is merged with the metadata
    in the TransformMetadata class
    """
    def __init__(self, EM_data=False):
        self.EM_data = EM_data
        return

    def __call__(self, sample):
        if self.EM_data:
            del sample['em_metadata']
        return sample
    
class MakePositionRelative(object):
    """Transform to make the position relative to the first position
    """
    # CTLREVIEW - Make a new version of this class that is for transforming all the CTL data that is not EM data
    def __init__(self, old_pos=True):
        self.old_pos = old_pos
        return

    def __call__(self, sample):
        # Store starting position in metadata
        if 'starting_position' in sample['metadata']:
            raise Exception('Starting position already in metadata. Cannot make position relative')
        
        start_pos = sample['position'][0,:]
        if self.old_pos:
            # only offset x position not z {x, z chassis, z blade}
            start_pos[1:3] = 0.0
        # else: # Offset all positions [blade x position, blade z position (bottom of blade), chassis x position, chassis z position]
            
        sample['metadata']['starting_position'] = start_pos
        sample['position'] = sample['position'] - start_pos
        return sample

class MakePositionAbsolute(object):
    """Transform to make the position absolute using the starting position stored in the metadata
    """
    def __init__(self):
        pass

    def __call__(self, sample):
        # Only do anything if position is in the sample
        if 'posistion' in sample:
            if 'starting_position' not in sample['metadata']:
                raise Exception('Starting position not in metadata. Cannot make position absolute')
            sample['position'] = sample['position'] + sample['metadata']['starting_position']
            # Remove starting position from metadata so that we aren't confused about if the resulting data is relative or absolute
            del sample['metadata']['starting_position']
        return sample

class TransformCTLData(object):
    """Currently just transform all of the chassis data to be relative to the first position and orientation
    Could extend for blade data as well, but not planning on including as features
    """
    def __init__(self):
        return

    def transform_orientation(self, R_C0M, eulers):
        # TODO: Revisit this, but I think this is overkill and we may be able to just subract the initial yaw and get the same result
        # eulers[:,2] -= eulers[0,2] # Subtract the initial yaw from the yaw of the rest of the sequence
        # Euler angles are assumed to be expressed in radians wrt a fixed axis world frame
        # and are in the order of roll, pitch, yaw (i.e. x, y, z)
        # Assume eulers is an Nx3 array of angles in radias
        rotations = Rotation.from_euler('xyz', eulers, degrees=False)

        # Get the initial rotation matrix from the T_C0M transform which inverts the yaw
        # and rotates the x axis to be aligned with the world x axis
        initial_inv = Rotation.from_matrix(R_C0M)

        # Apply to the whole sequence
        relative_rotations = initial_inv * rotations

        # Convert back to Euler angles
        relative_eulers = relative_rotations.as_euler('xyz', degrees=False)

        return relative_eulers

    def __call__(self, sample):
        if 'T_C0M' in sample['metadata']:
            raise Exception('Chassis start frame transform T_C0M already in metadata. CTL Data already transformed')
        
        # NOTE: This data is transformed with respect to the pose at the beginning of the sample_len not the beginning of the sweep...
        #       The velocity in the metadata is transformed with respect to the start of the sweep. AND if the sweep has been padded
        # We need to transform these chassis observations into a coordinate frame with the z axis aligned with the world z axis
        # and the x axis aligned with the projection of the chassis x axis at the start of the sweep onto the world xy plane. Let us refer to this new frame
        # as the chassis start frame C0.
        # We select the first pose of the chassis in the sample_len sequence to be the starting position and orientation of the chassis
        # This is somewhat arbitrary as any index would work as long as it is the same for all data. We don't choose to use the valid_pred_len index
        # as this will vary depending on the sweep in the case that some sweeps are padded.
        T_C0M = get_FEE_transform(sample['chassis_position'][0,:], sample['chassis_orientation'][0,:])[0]
        R_C0M = T_C0M[0:3, 0:3]

        # Had to flatten this due to bad handling of multi-dimensional tensors in the metadata dict processing downstream
        sample['metadata']['T_C0M'] = T_C0M.flatten()
        # Data to transform
        # "chassis_position", # Transformed into frame aligning with starting yaw of the vehicle then made relative to that starting postion (i.e. chassis start frame C0)
        # "chassis_orientation", # Relative to starting yaw of the vehicle (i.e. chassis start frame C0) (don't pull out roll and pitch)
        # "chassis_linear_velocity", # Rotated into frame aligning with starting yaw of the vehicle (i.e. chassis start frame C0)
        # "chassis_angular_velocity", # Rotated into frame aligning with starting yaw of the vehicle (i.e. chassis start frame C0)

        # TODO: Clean this up and use library to do the rotation and translation - Also verify that the get_FEE_transform function is removing the yaw correctly
        # I think this is correct and that these are all expressed in the world frame, but need to verify again
        sample['chassis_position'] = np.einsum('ij,kj->ki', R_C0M, sample['chassis_position']) + T_C0M[0:3, 3]
        sample['chassis_orientation'] = self.transform_orientation(R_C0M, sample['chassis_orientation'])
        sample['chassis_linear_velocity'] = np.einsum('ij,kj->ki', R_C0M, sample['chassis_linear_velocity'])
        sample['chassis_angular_velocity'] = np.einsum('ij,kj->ki', R_C0M, sample['chassis_angular_velocity'])

        # Rename the cutting_force to cuttingForce
        # TODO: need to transform the cutting force too! and it shoudl be with respect to the prediciton start
        cutting_force = sample.pop('cutting_force', None)
        if cutting_force is not None:
            # Extract just the x and z
            sample['cuttingForce'] = np.einsum('ij,kj->ki', R_C0M, cutting_force)[:,[0,2]]
        return sample

class InverseTransformCTLData(object):
    """Currently just transform all of the chassis data to be absolute using the starting position and orientation
    Could extend for blade data as well, but not planning on including as features
    """
    def __init__(self):
        self.transform_keys = ['chassis_position', 'chassis_orientation', 'chassis_linear_velocity', 'chassis_angular_velocity']
        return

    def inverse_transform_orientation(self, R_MC0, relative_eulers):
        # TODO: Revisit this, but I think this is overkill and we may be able to just add the initial yaw and get the same result
        # eulers[:,2] += eulers_start_yaw # Add the initial yaw from the yaw to the rest of the sequence
        # Euler angles are assumed to be expressed in radians wrt a fixed axis world frame
        # and are in the order of roll, pitch, yaw (i.e. x, y, z)
        # Assume eulers is an Nx3 array of angles in radias
        relative_rotations = Rotation.from_euler('xyz', relative_eulers, degrees=False)

        # Get the initial rotation matrix from the T_C0M transform which inverts the yaw
        # and rotates the x axis to be aligned with the world x axis
        initial = Rotation.from_matrix(R_MC0)

        # Apply to the whole sequence
        rotations = initial * relative_rotations

        # Convert back to Euler angles
        eulers = rotations.as_euler('xyz', degrees=False)

        return eulers

    def __call__(self, sample):
        if any(key in sample for key in self.transform_keys):
            if 'T_C0M' not in sample['metadata']:
                raise Exception('Chassis start frame transform T_C0M not in metadata. Cannot make data absolute')
            device=sample['chassis_position'].device
            n_sweeps = sample['metadata']['T_C0M'].numel() // 16  # Number of sweeps in the T_C0M matrix
            if n_sweeps > 1:
                # If there are multiple sweeps, we need to apply to each
                # TODO: This is tricky when called from generate_plots() as I would have to deal with all of the indexing to correct the positions
                # using the logic where things where the data was un_chunked. Throwing a warning for now and will deal with if I need to later, but
                # I dont' think this data actually gets used, so maybe could just remove it
                # T_C0M = sample['metadata']['T_C0M'].view(n_sweeps, 4, 4)
                warnings.warn("Multiple sweeps in T_C0M. This is not supported yet. CTLData NOT re-transformed!")
                return sample
            T_C0M = torch.tensor(sample['metadata']['T_C0M'], dtype=torch.float32, device=device)  # Convert the single (4,4) matrix to a tensor and move it to the same device as the data
            T_C0M = T_C0M.view(4, 4)  # Reshape to (4,4)
            R_C0M = T_C0M[0:3, 0:3]  # Extract the rotation matrix (3,3)
            R_C0M_inv = torch.linalg.inv(R_C0M)  # Invert the rotation matrix
            L_C0M = T_C0M[0:3, 3]  # Extract the translation vector (3,)

            # Data to transform
            # Apply the single transform to all (n,3) data
            sample['chassis_position'] = torch.einsum('ij,kj->ki', R_C0M_inv, sample['chassis_position'] - L_C0M)
            # TODO: Clean this up. This conversion stuff is ugly, but I don't have the time to fix it right now.
            # Convert to numpy for transformation
            chassis_orientation_np = sample['chassis_orientation'].cpu().numpy()
            # Perform the inverse transformation
            chassis_orientation_np = self.inverse_transform_orientation(R_C0M_inv.cpu().numpy(), chassis_orientation_np)
            # Convert back to tensor and move to the original device
            sample['chassis_orientation'] = torch.tensor(chassis_orientation_np, dtype=torch.float32, device=sample['chassis_orientation'].device)
            sample['chassis_linear_velocity'] = torch.einsum('ij,kj->ki', R_C0M_inv, sample['chassis_linear_velocity'])
            sample['chassis_angular_velocity'] = torch.einsum('ij,kj->ki', R_C0M_inv, sample['chassis_angular_velocity'])
            # Don't transform cuttingForce back as it isn't needed downstream
            # Remove the T_C0M transform from the metadata so that we aren't confused about if the resulting data is relative or absolute
            del sample['metadata']['T_C0M']

        return sample

class DozerSoilDataset(Dataset):
    def __init__(self, dataset, sample_len=60, metadata_transform=None, data_transform=None, pred_len=10, EM_data=False, extra_EM_metadata_keys=[]):
        # TODO: Consider moving dataset to tensor and put of GPU to speed up training
        self.EM_data = EM_data
        if self.EM_data:
            # List of keys we want to process for the EM data
            # will have to change if EM estimates other parameters
            em_metadata_keys = ['d', 'rho', 'alpha', 'w', 'Q'] + extra_EM_metadata_keys
            self.dataset = self.chunk_em_data(dataset, sample_len, pred_len, em_keys=em_metadata_keys)
        else:
            self.dataset = self.chunk_data(dataset, sample_len, pred_len)
        self.metadata_transform = metadata_transform
        self.data_transform = data_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        data = copy.deepcopy(self.dataset[idx])
        # Apply Transforms
        if self.metadata_transform:
            data['metadata'] = self.metadata_transform(data)
        if self.data_transform:
            data = self.data_transform(data)
        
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
    
    # This function will chunk data into samples of maximum length sample_len.
    # The input dataset is a numpy array of dictionaries. Each dictionary contains
    # the data for a single recording along with metadata. The metadata is also a dictionary
    # containing scalar values that apply to the entire recording.
    # The output is a numpy array of dictionaries where each sample from the original dataset
    # is split into multiple samples of length sample_len. The metadata is copied to each sample.
    def chunk_data(self, data, sample_len, pred_len):
        keys = list(data[0].keys())
        keys.remove('metadata')
        data_new = np.array([])
        for i in range(len(data)):
            key = 'position' # CTLREVIEW - Will need to select a key that actually exists in the data
            N = ceildiv(len(data[i][key]),sample_len)
            if N != len(data[i][key])/sample_len:
                # TODO: Handle this case by changing the start step and valid_pred_len
                warnings.warn("Data length is not a multiple of sample length. Will need to use collate_fn in DataLoader")
            L = len(data_new)
            data_new = np.append(data_new, np.asarray([{} for _ in range(N)]))
            for key in keys:
                arrs = np.array_split(data[i][key], N)
                n_chunks = len(arrs)
                for j, arr in enumerate(arrs):
                    ind = L+j
                    metadata = data[i]['metadata'].copy()
                    metadata['chunk'] = j
                    if j == n_chunks-1 and len(arr) < sample_len:
                        # If the last chunk is shorter than sample_len then mask the last pred_len samples
                        # TODO: The below code has not been tested, but should work
                        data_new[ind][key] = data[i][key][-sample_len:]
                        start_step = len(data[i][key])-sample_len
                        valid_pred_len = pred_len - (sample_len - len(arr))
                    else:
                        data_new[ind][key] = arr
                        start_step = j*sample_len
                        valid_pred_len = pred_len
                    # Insert the start step of the chunk
                    metadata['start_step'] = start_step
                    # The valid_pred_len is equal to the pred_len unless the last chunk is shorter
                    metadata['valid_pred_len'] = valid_pred_len
                    data_new[ind]['metadata'] = metadata
        return data_new
    # This function will chunk data into samples of maximum length sample_len handling the fact that
    # the FEE parameters are not the same length as the other data and are instead orgznized in terms of
    # sweeps of the blade over a short distance/period of time. Sweeps are variable length and may be 
    # shorter than the pred_len. They can be longer as well, but in that case some data in the sweep will
    # be discarded. The start_step can be used to determine the extent of the sweep
    def chunk_em_data(self, data, sample_len, pred_len, em_keys):
        data_keys = list(data[0].keys())
        data_keys.remove('metadata')
        data_keys.remove('em_metadata')
        data_new = np.array([])
        # Loop through each recording
        N = 0
        for r, rec in enumerate(data):
            n_sweeps = len(rec['em_metadata'])
            # data_new = np.append(data_new, np.asarray([{} for _ in range(n_sweeps)]))
            sweeps_skipped = 0
            for s, sweep in enumerate(rec['em_metadata']):
                step_sweep = sweep['step']
                n_steps = len(step_sweep)
                # Make sure that the sweep starts far enough into the recording to have sample_len samples
                if step_sweep[-1]+1 - sample_len < 0:
                    # TODO: Could pad the sweep data with edge values, but for now just skip the sweep
                    # This shouldn't occur given how data is recorded with the startup period
                    warnings.warn("Not enough data prior to the sweep to feed the network. Skipping sweep {}/{} of recording {}".format(s,n_sweeps, r))
                    if s != sweeps_skipped:
                        # Putting this here for now, but it may not be a big problem. I just want the chance to debug this if it does occur
                        raise Exception("Can only skip beginning sweeps.")
                    # This could mess up the reconstruction for plotting.... Might need to fix this on the recording level
                    sweeps_skipped += 1
                    continue
                # Only append if the sweep is long enough to be useful
                data_new = np.append(data_new, np.asarray([{}]))
                em_metadata = {}
                for key in em_keys:
                    # TODO: Consider modifying this to allow padding using prior sweep values if we have them 
                    em_metadata[key] = self.expand_em_metadata(sweep[key], pred_len, n_steps)
                data_new[N]['em_metadata'] = em_metadata.copy()
                # metadata = self.expand_metadata(rec['metadata'], pred_len, step_sweep[-1])
                metadata = rec['metadata'].copy()
                metadata['chunk'] = s - sweeps_skipped # Set the chunk number to the sweep number, but account for skipped sweeps
                start_step = step_sweep[-1] - sample_len + 1 # start of the input observation data
                end_step = step_sweep[-1] + 1
                metadata['start_step'] = start_step
                metadata['valid_pred_len'] = np.min([pred_len, n_steps]) # This is needed because it is used as a mask for predictions during training
                data_new[N]['metadata'] = metadata
                for key in data_keys:
                    # TODO: Double check range here
                    data_new[N][key] = rec[key][start_step:end_step]
                # The 'valid_pred_len' can be used to obtain the data at the begining of the real sweep data to properly transform the velocity
                # into the blade frame of reference. This is done in the TransformMetadata class
                # rec['chassis_position'][step_sweep[0]] == data_new[N]['chassis_position'][-data_new[N]['metadata']['valid_pred_len']]
                N += 1
            debug=1
            if not data_new[- 1]:
                raise Exception("Data not appended correctly")
        return data_new

    # def expand_metadata(self, metadata, pred_len, end_step):
    #     metadata_new = {}
    #     # TODO: Handle non-numpy data-types
    #     for key, val in metadata.items():
    #         if val.shape == (): # If the value is a scalar
    #             metadata_new[key] = val
    #         else:
    #             # truncate to pre_len
    #             # TODO: Double check range here
    #             start_step = end_step-pred_len
    #             metadata_new[key] = val[start_step:end_step]
    #     return metadata_new
    
    def expand_em_metadata(self, sweep_param, pred_len, n_steps):
        if sweep_param.shape == ():
            # Also use np.broadcast_to to save data
            # sweep_param = np.repeat(sweep_param, pred_len)
            # Leave the scalar as a scalar. The network can handle this case and it is more efficient
            pass
            # sweep_param = np.broadcast_to(sweep_param, pred_len)
        else:
            n_sweep_param = sweep_param.shape[0]
            assert n_steps == n_sweep_param, "Number of steps in sweep param does not match the number of steps in the sweep {} != {}".format(n_steps, n_sweep_param)
            if n_sweep_param > pred_len:
                sweep_param = sweep_param[-pred_len:]
                warnings.warn("Sweep parameter longer than pred_len. {} > {} Truncating sweep data.".format(n_sweep_param, pred_len))
            elif n_sweep_param < pred_len:
                # TODO: Debug this and check datatypes too, could pad with edge values
                # Make sure that this is padded from the left not the rigth
                # TODO: Consider filling using the previous sweep values if we have them
                warnings.warn("Sweep parameter shorter than pred_len. {} < {} Padding sweep data.".format(n_sweep_param, pred_len))
                sweep_param = np.pad(sweep_param, (pred_len-n_sweep_param, 0), 'edge')
            # else: # No change needed
        return sweep_param

if __name__ == '__main__':
    # CTLREVIEW - Might be a good idea to start out here instead of in train_model
    hparams = {
        # Required hparams
        # Data Parameters
        "data_dir": './data_mapping_ctl1_sweep_fix_raw_fix_debug',
        'correct_friction_angles': False,
        's_q_default': 1.0,
        'vel_filter_window': 5,
        'remove_gravity': False,
        'EM_data': True,
        'old_pos': False,
        'dataset_shorthand': None,
        'test_fraction': 0.3,
        'val_fraction_of_train': 0.3,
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
        'feat_keys': [
                "q1", # Regular scaling
                "q2", # Regular scaling
                "q3", # Regular scaling
                "q4", # Regular scaling
                "q1_dot", # Regular scaling
                "q2_dot", # Regular scaling
                "q3_dot", # Regular scaling
                "q4_dot", # Regular scaling
                "track_vel", # Regular scaling
                "chassis_position", # Transformed into frame aligning with starting yaw of the vehicle then made relative to that starting postion (i.e. chassis start frame C0)
                # "chassis_orientation", # Relative to starting yaw of the vehicle (i.e. chassis start frame C0) (don't pull out roll and pitch)
                "chassis_linear_velocity", # Rotated into frame aligning with starting yaw of the vehicle (i.e. chassis start frame C0)
                # "chassis_angular_velocity", # Rotated into frame aligning with starting yaw of the vehicle (i.e. chassis start frame C0)
                "chassis_relative_linear_velocity",  # Regular scaling
                "chassis_relative_angular_velocity", # Regular scaling
                # Not including blade data because it is implicit in the q1-4 and q1_dot-4_dot data when combined with the chassis data and vehicle kinematics
                # However, do need this data to obtain the velocity of the blade for the FEE scaling. See FEE.py for example of how to do this. Should
                # Be able to reproduce this for chassis data as well to get chassis start frame C0
                # "blade_position",
                # "blade_orientation",
                # "blade_linear_velocity", # Part of known data, but Transform into blade FEE frame using blade_position and blade_orientation measurements (see FEE.py)
                # "blade_angular_velocity",
                # "blade_relative_linear_velocity",  # Regular scaling
                # "blade_relative_angular_velocity",  # Regular scaling
                "engine_speed",  # Regular scaling
                # "cutting_force", # part of known data
                # "soil_weight", # part of known data
                # These are already relative to the surface of the soil
                "blade_map_roll",  # Regular scaling
                "blade_map_pitch", # Regular scaling
                "blade_map_height", # Regular scaling
                "blade_height" # Regular scaling
            ],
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
        'loss_weights': None,
        'loss_type': 'mae-nll', # 'mae' or 'mse' or 'nll' or 'mae-nll'
        'notes' : [ "Testing out modifications to model for CTL data",
                    ]
    }

    train, val, test, full = create_splits(data_dir=hparams.get("data_dir",'./data/debug_dataset_loader'),
                                    test_fraction = hparams.get("test_fraction", 0.3),
                                    val_fraction_of_train = hparams.get("val_fraction_of_train", 0.1),
                                    soil_type_test_holdout=hparams['soil_type_test_holdout'],
                                    EM_data=hparams.get("EM_data", False))
    
    # Code here mostly taken from _build_transforms(self, data=None, mean=None, std=None, ranges=None, FEE_Metadata_std=None):
    # and working through details here
    # Test with training data for now
    data = train
    mean=None
    std=None
    ranges=None
    FEE_Metadata_std = None

    # CTLREVIEW - Will need to change these transforms to use new classes for CTL
    removeEMMetadata = RemoveEMMetadata(EM_data=hparams.get("EM_data", False))
    #corrDataset = CorrectDataset(remove_gravity=hparams.get("remove_gravity", False)) # should not be inverted later
    #posRel = MakePositionRelative(hparams.get("old_pos", True))
    CTLTransform = TransformCTLData()
    #data_transform = transforms.Compose([removeEMMetadata, corrDataset, posRel])
    data_transform = transforms.Compose([removeEMMetadata, CTLTransform])
    metadata_FEE_param_names = get_metadata_FEE_param_names()
    # For extr integration network parameters use data to compute normalization
    extra_int_net_FEE_params = hparams.get("extra_int_net_FEE_params", [])

    if data is None:
        if hparams.get("add_uncertainty", False):
            assert FEE_Metadata_std is not None, "FEE_Metadata_std must be provided if add_uncertainty is True and no data is provided"
            metadata_transform = TransformMetadataWithVariances(metadata_FEE_param_names, FEE_Metadata_std, correct_friction_angles=hparams.get("correct_friction_angles", False), pred_len=hparams["pred_len"], vel_filter_window=hparams.get("vel_filter_window", 5), s_q_default=self.hparams.get("s_q_default", 0.5), EM_data=hparams.get("EM_data", False), old_pos=hparams.get("old_pos", True), extra_EM_metadata_keys=extra_int_net_FEE_params, apply_extra_em_transform=hparams.get("apply_extra_em_transform", False))
    else:
        # Create temporary datasets and dataloders to compute the mean and std of the data if 
        FEEClipBounds, FEERegBounds, FEERanges = build_FEELimits(metadata_FEE_param_names)
        # Should maybe consider not filtering velocity here if using it for std calcs... but not worrying about for now
        metadata_transform = TransformMetadata(metadata_FEE_param_names, correct_friction_angles=hparams.get("correct_friction_angles", False), pred_len=hparams["pred_len"], vel_filter_window=hparams.get("vel_filter_window", 5), s_q_default=hparams.get("s_q_default", 0.5), EM_data=hparams.get("EM_data", False), old_pos=hparams.get("old_pos", True), extra_EM_metadata_keys=hparams.get("extra_int_net_FEE_params", []), apply_extra_em_transform=hparams.get("apply_extra_em_transform", False))
        train_data_unnorm = DozerSoilDataset(data, sample_len=hparams['sample_len'], pred_len=hparams['pred_len'], metadata_transform=metadata_transform, data_transform=data_transform, EM_data=hparams.get("EM_data", False), extra_EM_metadata_keys=extra_int_net_FEE_params)
        train_dataloader = DataLoader(train_data_unnorm, batch_size=hparams.get("batch_size", 100))
        params_to_compute_stats = metadata_FEE_param_names.copy()

        ranges = FEERanges
        if extra_int_net_FEE_params != []:
            params_to_compute_stats += extra_int_net_FEE_params
        std, mean, range = batch_std_mean_rng(train_dataloader, params_to_compute_stats)
        for param in extra_int_net_FEE_params:
            ranges[param] = range['metadata'][param]

        # If we are estimating the uncertainty of the FEE parameters then we need to build the metadata transform with the variances
        # This doesn't affect the normalization of the input data (it may affect normalization of the metadata, but assuming range is used this should be fine)
        if hparams.get("add_uncertainty", False):
            FEE_Metadata_std = build_FEE_Metadata_std(FEERanges, metadata_FEE_param_names)
            metadata_transform = TransformMetadataWithVariances(metadata_FEE_param_names, FEE_Metadata_std, correct_friction_angles=hparams.get("correct_friction_angles", False), pred_len=hparams["pred_len"], vel_filter_window=hparams.get("vel_filter_window", 5), s_q_default=hparams.get("s_q_default", 0.5), EM_data=hparams.get("EM_data", False), old_pos=hparams.get("old_pos", True), extra_EM_metadata_keys=extra_int_net_FEE_params, apply_extra_em_transform=hparams.get("apply_extra_em_transform", False))
            force_covar_ranges = build_force_covar_ranges(std, physics_infused=hparams.get("physics_infused", False))
            ranges = {**ranges, **force_covar_ranges}
        # Add in the end2end parameter normalizations if we are using them
        if hparams.get("add_end2end", False):
            std, mean, end2end_covar_ranges = build_end2end_norms(std, mean, add_end2end_uncertainty=hparams.get("add_end2end_uncertainty", False))
            ranges = {**ranges, **end2end_covar_ranges}


    same_norm_keys_dict = build_same_norm_keys_dict()

    # Now build the transforms
    normalize_transform = NormalizeDozerSoil(mean, std, ranges, get_metadata_FEE_param_names(), hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict, accelerator=hparams.get("accelerator", "auto"))
    inverse_normalize_transform = InverseNormalize(mean, std, ranges, hparams.get("metadata_norm_method", "range"), same_norm_keys_dict=same_norm_keys_dict, accelerator=hparams.get("accelerator", "auto"))
    #data_transform = transforms.Compose([removeEMMetadata, corrDataset, posRel, normalize_transform])
    data_transform = transforms.Compose([removeEMMetadata, CTLTransform, normalize_transform])
    inverse_data_transform = transforms.Compose([inverse_normalize_transform, InverseTransformCTLData()])
    # if data is None:
    #     return metadata_transform, metadata_FEE_param_names, data_transform, inverse_data_transform, normalize_transform, inverse_normalize_transform
    # else:
    #     return metadata_transform, metadata_FEE_param_names, data_transform, inverse_data_transform, normalize_transform, inverse_normalize_transform, FEEClipBounds, FEERegBounds, ranges, mean, std, FEE_Metadata_std
    debug=1
    # Test out inverse transform
    samp_ind = 0
    noctltf = transforms.Compose([removeEMMetadata])
    debug_data_notransform = DozerSoilDataset(data, sample_len=hparams['sample_len'], pred_len=hparams['pred_len'], metadata_transform=metadata_transform, data_transform=noctltf, EM_data=hparams.get("EM_data", False), extra_EM_metadata_keys=extra_int_net_FEE_params)
    debug_data_samp = debug_data_notransform[samp_ind]
    debug_data_t_dataset = DozerSoilDataset(data, sample_len=hparams['sample_len'], pred_len=hparams['pred_len'], metadata_transform=metadata_transform, data_transform=data_transform, EM_data=hparams.get("EM_data", False), extra_EM_metadata_keys=extra_int_net_FEE_params)
    debug_data_t_samp = debug_data_t_dataset[samp_ind]
    debug_data_t_inv = inverse_data_transform(debug_data_t_samp)
    # Check that some of the data is close
    keys = ['chassis_position', 'chassis_orientation', 'chassis_linear_velocity', 'chassis_angular_velocity']
    for key in keys:
        same_val = np.allclose(debug_data_samp[key], debug_data_t_inv[key].cpu().numpy(), atol=1e-6)
        if not same_val:
            warnings.warn("Data not close for key {}".format(key))





    # Test out the transforms
    # metadata_transform = TransformMetadata(correct_friction_angles=True)
    # data_transform = TransformDozerSoil()
    # train_data = DozerSoilDataset(train, metadata_transform=metadata_transform, data_transform=data_transform)
    # ind = 0
    # train_dataloader = DataLoader(train_data, batch_size=len(train_data))
    # train_dataloader_batch = DataLoader(train_data, batch_size=len(train_data)//4)
    # # train_dataloader_batch = DataLoader(train_data, batch_size=len(train_data))
    # std, mean = std_mean(train_dataloader)
    # std_b, mean_b, rng_b = batch_std_mean_rng(train_dataloader_batch)
    # print("Full and Batch methods return the same Normalization: {}".format(np.all(np.equal(std['position'],std_b['position']))))
    # data_transform_n = transforms.Compose([TransformDozerSoil(),
    #                                     NormalizeDozerSoil(mean, std)])
    # train_data_tfd = DozerSoilDataset(train, metadata_transform=metadata_transform, data_transform=data_transform_n)
    # train_dataloader_tfd = DataLoader(train_data_tfd, batch_size=len(train_data_tfd))
    
    # std_tfd, mean_tfd = std_mean(train_dataloader_tfd)

    # for key in std_tfd.keys():
    #     print("Key: {}".format(key))
    #     print("Unnormalized std: {}, Normalized std: {}".format(std[key], std_tfd[key]))
    #     print("Unnormalized mean: {}, Normalized mean: {}".format(mean[key], mean_tfd[key]))

    # td = train_data[10]['position']

    # tdt = train_data_tfd[10]['position']
    # np.all(np.equal(td,tdt))

    debug = True
