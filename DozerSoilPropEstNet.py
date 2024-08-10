from typing import Optional, Any
import math
import copy

import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn.modules import MultiheadAttention, Linear, Dropout, BatchNorm1d, TransformerEncoderLayer
import warnings

from Jacobians import FEE_jacobian

''' 
Much of this code was copied from the mvts_transformers repository and modified:
https://github.com/gzerveas/mvts_transformer
which is based on the paper:
George Zerveas et al. A Transformer-based Framework for Multivariate Time Series Representation Learning,
in Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '21),
August 14-18, 2021. ArXiV version: https://arxiv.org/abs/2010.02803
'''
def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    raise ValueError("activation should be relu/gelu, not {}".format(activation))

def _get_activation_layer(activation):
    if activation == "relu":
        return nn.ReLU
    elif activation == "gelu":
        return nn.GELU
    raise ValueError("activation should be relu/gelu, not {}".format(activation))

def _get_norm_layer(norm):
    if norm == "BatchNorm":
        return nn.BatchNorm1d
    elif norm == "LayerNorm":
        return nn.LayerNorm
    raise ValueError("norm should be BatchNorm/LayerNorm, not {}".format(norm))

# From https://github.com/pytorch/examples/blob/master/word_language_model/model.py
class FixedPositionalEncoding(nn.Module):
    r"""Inject some information about the relative or absolute position of the tokens
        in the sequence. The positional encodings have the same dimension as
        the embeddings, so that the two can be summed. Here, we use sine and cosine
        functions of different frequencies.
    .. math::
        \text{PosEncoder}(pos, 2i) = sin(pos/10000^(2i/d_model))
        \text{PosEncoder}(pos, 2i+1) = cos(pos/10000^(2i/d_model))
        \text{where pos is the word position and i is the embed idx)
    Args:
        d_model: the embed dim (required).
        dropout: the dropout value (default=0.1).
        max_len: the max. length of the incoming sequence (default=1024).
    """

    def __init__(self, d_model, dropout=0.1, max_len=1024, scale_factor=1.0):
        super(FixedPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)  # positional encoding
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = scale_factor * pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)  # this stores the variable in the state_dict (used for non-trainable variables)

    def forward(self, x):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        """

        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

# TODO: Consider adding a positional encoding that works for 
# sequences sampled at different possibly irregular intervals

class LearnablePositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=1024):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        # Each position gets its own embedding
        # Since indices are always 0 ... max_len, we don't have to do a look-up
        self.pe = nn.Parameter(torch.empty(max_len, 1, d_model))  # requires_grad automatically set to True
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        """

        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


def get_pos_encoder(pos_encoding):
    if pos_encoding == "learnable":
        return LearnablePositionalEncoding
    elif pos_encoding == "fixed":
        return FixedPositionalEncoding

    raise NotImplementedError("pos_encoding should be 'learnable'/'fixed', not '{}'".format(pos_encoding))

class TransformerBatchNormEncoderLayer(nn.modules.Module):
    r"""This transformer encoder layer block is made up of self-attn and feedforward network.
    It differs from TransformerEncoderLayer in torch/nn/modules/transformer.py in that it replaces LayerNorm
    with BatchNorm.
    Args:
        d_model: the number of expected features in the input (required).
        nhead: the number of heads in the multiheadattention models (required).
        dim_feedforward: the dimension of the feedforward network model (default=2048).
        dropout: the dropout value (default=0.1).
        activation: the activation function of intermediate layer, relu or gelu (default=relu).
    """

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"):
        super(TransformerBatchNormEncoderLayer, self).__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)

        self.norm1 = BatchNorm1d(d_model, eps=1e-5)  # normalizes each feature across batch samples and time steps
        self.norm2 = BatchNorm1d(d_model, eps=1e-5)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)

        self.activation = _get_activation_fn(activation)

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super(TransformerBatchNormEncoderLayer, self).__setstate__(state)

    def forward(self, src: Tensor, src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None) -> Tensor:
        r"""Pass the input through the encoder layer.
        Args:
            src: the sequence to the encoder layer (required).
            src_mask: the mask for the src sequence (optional).
            src_key_padding_mask: the mask for the src keys per batch (optional).
        Shape:
            see the docs in Transformer class.
        """
        src2 = self.self_attn(src, src, src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)  # (seq_len, batch_size, d_model)
        src = src.permute(1, 2, 0)  # (batch_size, d_model, seq_len)
        # src = src.reshape([src.shape[0], -1])  # (batch_size, seq_length * d_model)
        src = self.norm1(src)
        src = src.permute(2, 0, 1)  # restore (seq_len, batch_size, d_model)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)  # (seq_len, batch_size, d_model)
        src = src.permute(1, 2, 0)  # (batch_size, d_model, seq_len)
        src = self.norm2(src)
        src = src.permute(2, 0, 1)  # restore (seq_len, batch_size, d_model)
        return src

class TSTransformerEncoderClassiregressor(nn.Module):
    """
    Simplest classifier/regressor. Can be either regressor or classifier because the output does not include
    softmax. Concatenates final layer embeddings and uses 0s to ignore padding embeddings in final output layer.
    """

    def __init__(self, max_len, d_model, n_heads, num_layers, dim_feedforward,
                 dropout=0.1, pos_encoding='fixed', activation='gelu', norm='BatchNorm', freeze=False):
        super(TSTransformerEncoderClassiregressor, self).__init__()

        self.max_len = max_len
        self.d_model = d_model
        self.n_heads = n_heads

        # self.project_inp = nn.Linear(feat_dim, d_model)
        self.pos_enc = get_pos_encoder(pos_encoding)(d_model, dropout=dropout*(1.0 - freeze), max_len=max_len)

        if norm == 'LayerNorm':
            encoder_layer = TransformerEncoderLayer(d_model, self.n_heads, dim_feedforward, dropout*(1.0 - freeze), activation=activation)
        else:
            encoder_layer = TransformerBatchNormEncoderLayer(d_model, self.n_heads, dim_feedforward, dropout*(1.0 - freeze), activation=activation)

        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        self.act = _get_activation_fn(activation)

        self.dropout1 = nn.Dropout(dropout)


    def forward(self, X):#, padding_masks):
        """
        Args:
            X: (batch_size, seq_length, feat_dim) torch tensor of masked features (input)
            padding_masks: (batch_size, seq_length) boolean tensor, 1 means keep vector at this position, 0 means padding
        Returns:
            output: (batch_size, seq_length * d_model)
        """

        # permute because pytorch convention for transformers is [seq_length, batch_size, feat_dim]. padding_masks [batch_size, feat_dim]
        inp = X.permute(1, 0, 2)
        # Not sure why this sqrt is here, but it's in the original code for MTVS paper.
        # I have moved the projection out of this network and into the dozer network
        # inp = self.project_inp(inp) * math.sqrt(
        #     self.d_model)  # [seq_length, batch_size, d_model] project input vectors to d_model dimensional space
        inp = self.pos_enc(inp)  # add positional encoding
        # NOTE: logic for padding masks is reversed to comply with definition in MultiHeadAttention, TransformerEncoderLayer
        output = self.transformer_encoder(inp)#, src_key_padding_mask=~padding_masks)  # (seq_length, batch_size, d_model)
        output = self.act(output)  # the output transformer encoder/decoder embeddings don't include non-linearity
        output = output.permute(1, 0, 2)  # (batch_size, seq_length, d_model)
        output = self.dropout1(output) # TODO: should there be dropout at the output or just before the final layer?

        # Output
        # output = output * padding_masks.unsqueeze(-1)  # zero-out padding embeddings
        # output = output.reshape(output.shape[0], -1)  # (batch_size, seq_length * d_model)

        return output

def clone_dict(dict):
    new_dict = {}
    for key in dict.keys():
            if type(dict[key]) == type({}):
                # Warning: This is a recursive call. Can't make this into one line or it overwrites new_dict
                recursive_result = clone_dict(dict[key])
                new_dict[key] = recursive_result
            else:
                if type(dict[key]) != type(torch.tensor([0])):
                    # Should only be here for metadata strings...
                    new_dict[key] = dict[key].copy()
                else:
                    new_dict[key] = torch.clone(dict[key])
    return new_dict

def get_norm_unnorm(out, normalize_fn, inverse_normalize_fn):
    # Perform the normalization/inverse normalization as needed
    all_normalized = torch.all(out['metadata']['normalized'])
    some_unnormalized = torch.any(torch.logical_not(out['metadata']['normalized']))
    if not all_normalized and some_unnormalized:
        raise ValueError('Cannot have a mix of normalized and unnormalized data in the same batch')
    elif all_normalized:
        out_n = out
        out_un = inverse_normalize_fn(clone_dict(out_n))
    else:
        out_un = out
        out_n = normalize_fn(clone_dict(out_un))
    return out_n, out_un
    
class FEE(nn.Module):

    # TODO: Add model configuration parameters
    def __init__(self, FEE_bounds):
        # FEE_bounds should be FEEClipBounds here as that is how it is used by the FEE model
        # this is the place where you instantiate all your modules
        # you can later access them using the same names you've given them in
        # here
        super(FEE, self).__init__()
        self.FEE_bounds = FEE_bounds
        # ## Parameters
        # # Soil properties
        # phi = 30/180*math.pi    # soil internal friction angle
        # c = 52.5                # soil cohesion
        # gamma = 19.5            # specific weight of the soil

        # # Soil/Tool properties
        # delta = 17/180*math.pi  # tool/soil friction angle
        # c_a = c/2               # tool/soil adhesion

        # # Geometric parameters
        # d = 0.4                 # tool penetration depth
        # alpha = 0/180 * math.pi # soil slope inclination angle
        # rho = 10/180*math.pi    # tool/soil angle

        # # Outside Forces
        # Q = 10                   # surcharge force per tool width

    def forward(self, FEE_params_dict):

        phi = FEE_params_dict['phi'] # soil internal friction angle
        c = FEE_params_dict['c'] # soil cohesion
        gamma = FEE_params_dict['gamma'] # specific weight of the soil
        delta = FEE_params_dict['delta'] # tool/soil friction angle
        c_a = FEE_params_dict['c_a'] # tool/soil adhesion
        alpha = FEE_params_dict['alpha'] # soil slope inclination angle
        rho = FEE_params_dict['rho'] # tool/soil angle
        beta = FEE_params_dict['beta'] # soil/blade angle
        w = FEE_params_dict['w'] # tool width
        Q = FEE_params_dict['Q'] # surcharge force NOT surcharge force per tool width
        s_q = FEE_params_dict['s_q'] # surcharge contribution factor
        d = FEE_params_dict['d']  # tool penetration depth
        vx = FEE_params_dict['vx'] # Velocity in x direction (ideally of blade, but this is actually the chassis right now)
        vz = FEE_params_dict['vz'] # Velocity in z direction (of the blade)

        # TODO: Determine if these values should be different than the bounds
        # The bounds may be useful for regularization and these could be for when the model is actually valid.
        # Conditions for when the FEE model is valid
        # Only use FEE model for depths that are positive
        # Need to make sure this doesn't affect the loss as it is not a function of the model... it is based on the data
        # c1 = (d > self.FEE_bounds['d'][0]) & (d < self.FEE_bounds['d'][1]) 
        # TODO: Possibly add rho bound here and remove d bound.... rho could cause singularity
        # Only use FEE model when beta is in bounds
        # This is based on the geometry of the soil wedge in the alpha=0 case, but may need to be adjusted for other cases
        # c2 = (beta > self.FEE_bounds['beta'][0]) & (beta < self.FEE_bounds['beta'][1])
        # Only use FEE model when the sum of the angles is between 0 and 180 degrees (avoids singularity in denominator)
        # c3 = (angsum > self.FEE_bounds['angsum'][0]) & (angsum < self.FEE_bounds['angsum'][1]) # Might get rid of this and just leave as regularization
        # Possibly add a condition for F > 0 as well
        # valid = c1 & c2 & c3
        # valid = c1 & c3
        # valid = c2 & c3
        # TODO: Add back in after we get the loss working properly

        # Clip the values to be within the range of the model
        phi = torch.clamp(phi, min=self.FEE_bounds['phi'][0], max=self.FEE_bounds['phi'][1])
        c = torch.clamp(c, min=self.FEE_bounds['c'][0], max=self.FEE_bounds['c'][1])
        gamma = torch.clamp(gamma, min=self.FEE_bounds['gamma'][0], max=self.FEE_bounds['gamma'][1])
        delta = torch.clamp(delta, min=self.FEE_bounds['delta'][0], max=self.FEE_bounds['delta'][1])
        c_a = torch.clamp(c_a, min=self.FEE_bounds['c_a'][0], max=self.FEE_bounds['c_a'][1])
        alpha = torch.clamp(alpha, min=self.FEE_bounds['alpha'][0], max=self.FEE_bounds['alpha'][1])
        rho = torch.clamp(rho, min=self.FEE_bounds['rho'][0], max=self.FEE_bounds['rho'][1])
        w = torch.clamp(w, min=self.FEE_bounds['w'][0], max=self.FEE_bounds['w'][1])
        Q = torch.clamp(Q, min=self.FEE_bounds['Q'][0], max=self.FEE_bounds['Q'][1])
        s_q = torch.clamp(s_q, min=self.FEE_bounds['s_q'][0], max=self.FEE_bounds['s_q'][1])
        # Note: Not clamping res_d or any residual parameters here
        #       We actually may want them to be bigger than its bounds sometimes (see build_FEELimits())
        d = torch.clamp(d, min=self.FEE_bounds['d'][0], max=self.FEE_bounds['d'][1])
        # Adding clamping here for completeness, but they shouldn't be clamped as they are not being estimated
        vx = torch.clamp(vx, min=self.FEE_bounds['vx'][0], max=self.FEE_bounds['vx'][1])
        vz = torch.clamp(vz, min=self.FEE_bounds['vz'][0], max=self.FEE_bounds['vz'][1])
        beta = torch.clamp(beta, min=self.FEE_bounds['beta'][0], max=self.FEE_bounds['beta'][1])

        ###### angsum and scaling of delta and c_a should be after the clamps on the params that are used to compute them ######
        # Scale the delta and c_a coeff with the relative velocity as the sign flips when the direction
        # of relative movement changes
        # TODO: Probably make this a parameter of the model
        C1 = 10.0
        ib = torch.vstack((-torch.cos(rho-alpha), torch.sin(rho-alpha)))
        # This is the chassis x vel and blade z vel. Technically we should be using the blade x and z vel
        # This may cause issues because the blade is not terribly stiffly connected to the chassis
        v = torch.vstack((vx, vz))
        vbw = torch.sum(ib*v, dim=0)
        s = torch.tanh(-C1*vbw)

        delta_prime = s*delta
        c_a_prime = s*c_a

        beta_det = beta.detach()
        angsum = delta_prime + rho + phi + beta_det # TODO: Possibly move to before clipping of individual params...
        angsum_no_limits = angsum.clone()
        angsum_beta = delta_prime.detach() + rho.detach() + phi.detach() + beta # used for minimization of N_gamma wrt beta

        angsum = torch.clamp(angsum, min=self.FEE_bounds['angsum'][0], max=self.FEE_bounds['angsum'][1])
        angsum_beta = torch.clamp(angsum_beta, min=self.FEE_bounds['angsum'][0], max=self.FEE_bounds['angsum'][1])

        delta_leq_phi = phi - delta

        # Clean up the math below
        def cot(x):
            return 1/torch.tan(x)
        
        def csc(x):
            return 1/torch.sin(x)

        D = torch.sin(angsum) # Partial deominator to make the below code faster
        A = 1/D # Useful for derivative simplification
        # Weight of soil wedge coeficient
        N_gamma = ( (cot(rho) + cot(beta_det)) * torch.sin(alpha + phi + beta_det) ) / (2 *  D )
        # Also compute N_gamma where all gradients will only flow through beta.
        # This will enable minimization of N_gamma wrt Beta
        N_gamma_beta = ( (cot(rho.detach()) + cot(beta)) * torch.sin(alpha.detach() + phi.detach() + beta) ) / (2 *  torch.sin(angsum_beta) )
        # dN_gamma_beta = torch.autograd.grad(N_gamma_beta, beta, torch.ones_like(N_gamma_beta), create_graph=True)[0]
        ngb_num = (cot(rho.detach()) + cot(beta)) * torch.sin(alpha.detach() + phi.detach() + beta)
        dngb_num = -csc(beta).pow(2)*torch.sin(alpha.detach() + phi.detach() + beta)+(cot(rho.detach()) + cot(beta)) * torch.cos(alpha.detach() + phi.detach() + beta)
        ngb_den = 2 *  torch.sin(angsum_beta)
        dngb_den = 2 * torch.cos(angsum_beta)
        # Quotient Rule
        dN_gamma_beta = (dngb_num*ngb_den - ngb_num*dngb_den) / ngb_den.pow(2)
        # Surcharge force coeficient
        N_Q = ( torch.sin(alpha + phi + beta_det)) / ( D )
        # Cohesive/Normal forces?
        N_c = ( torch.cos(phi) ) / ( torch.sin(beta_det) * D )
        # Adhesive force coeficient
        N_a = ( - torch.cos(rho + phi + beta_det)) / ( torch.sin(rho) * D )

        C_gamma = w * (gamma * d.pow(2) * N_gamma)
        C_c = w * (c * d * N_c)
        C_q = s_q*(Q * N_Q) # Since Q is surcharge force not surcharge force per unit width we don't want w here
        C_a = w * (c_a_prime * d * N_a)
        F = C_gamma + C_q + C_c + C_a

        # TODO: Determine if these values should be different than the bounds
        # The bounds may be useful for regularization and these could be for when the model is actually valid.
        # Conditions for when the FEE model is valid
        # Only use FEE model for depths that are positive
        # Need to make sure this doesn't affect the loss as it is not a function of the model... it is based on the data
        # c1 = (d > self.FEE_bounds['d'][0]) & (d < self.FEE_bounds['d'][1]) 
        c1 = (d > self.FEE_bounds['d'][0]) # N_Q doesn't get zeroed when d is negative so we need to enforce that
        # TODO: Possibly add rho bound here and remove d bound.... rho could cause singularity
        # Only use FEE model when beta is in bounds
        # This is based on the geometry of the soil wedge in the alpha=0 case, but may need to be adjusted for other cases
        # c2 = (beta > self.FEE_bounds['beta'][0]) & (beta < self.FEE_bounds['beta'][1])
        # Only use FEE model when the sum of the angles is between 0 and 180 degrees (avoids singularity in denominator)
        # c3 = (angsum > self.FEE_bounds['angsum'][0]) & (angsum < self.FEE_bounds['angsum'][1]) # Might get rid of this and just leave as regularization
        # Possibly add a condition for F > 0 as well
        # valid = c1 & c2 & c3
        # valid = c1 & c3
        # valid = c2 & c3
        valid = c1
        # Mask out invalid values
        F = F * valid

        # Break up the Force into X and Z components
        ang = torch.pi/2-rho-delta_prime+alpha
        fxz_ = torch.stack((torch.cos(ang), torch.sin(ang)), dim=1)
        F_ = torch.unsqueeze(F,dim=1)*fxz_
        
        J = FEE_jacobian(phi, c, gamma, delta, c_a, d, alpha, rho, beta_det, w, Q, s_q, vx, vz, C1, N_gamma, N_c, N_Q, N_a, fxz_, delta_prime, c_a_prime, s, angsum, D, A, F)
        #   Also add the normalization before the ouput layer possibly or add it at the loss, but maybe add a flag that says whether to normalize or not
        return F_, N_gamma_beta, dN_gamma_beta, N_c, angsum_no_limits, delta_leq_phi, J # TODO: Consider returning params here instead of directly from transformer and include limits...

    def get_beta_from_phi(self, phi):
        # Compute beta from phi with some assumptions about the other soil properties
        # see: https://eng.libretexts.org/Bookshelves/Civil_Engineering/Book%3A_The_Delft_Sand_Clay_and_Rock_Cutting_Model_(Miedema)/02%3A_Basic_Soil_Mechanics/2.10%3A_Passive_Soil_Failure
        beta = torch.pi/4 - 0.5*phi
        return beta
    
def expand_and_flatten(Dict, pred_len, valid_pred_len=None, keys=None):
    # Expand the tensor to be pred_len long for each batch if it is 1D
    # If valid_pred_len is not None, then expand the tensor to be valid_pred_len long for each batch
    # and pull out the last valid_pred_len values for each batch for already pred_len long tensors
    # Then Flatten the tensor to be 1D

    if keys is None:
        keys = Dict.keys()
    if type(keys) is not list:
        keys = list(keys)
    
    batch_sz = Dict[keys[0]].shape[0]
    device = Dict[keys[0]].device

    if valid_pred_len is None:
        valid_pred_bool_inds = torch.ones((batch_sz,pred_len), dtype=torch.bool, device=device)
    else:
        # Make sure that valid_pred_len is a long type tensor
        valid_pred_len = valid_pred_len.to(torch.long)
        # TODO: This indexing is a mess, but IDK how to do it better
        valid_pred_bool_inds = torch.zeros((batch_sz,pred_len), dtype=torch.bool, device=device)
        for i in range(batch_sz):
            valid_pred_bool_inds[i,-valid_pred_len[i]:] = True
    
    for key in keys:
        if key not in Dict:
            raise Exception('Key {} not found in params'.format(key))
        # Make sure that the element has a shape
        if not hasattr(Dict[key], 'shape'):
            warnings.warn('Key {} does not have a shape attribute. Skipping expansion'.format(key))
            continue

        shp = Dict[key].shape
        if len(shp) == 1:
            # Repeat the tensor to be pred_len long for each batch if it is 1D
            Dict[key] = Dict[key][:,None].expand(shp[0], pred_len) # TODO: This is a view style operation. Beware of modifying params after this operation
            
            # Flatten the tensor to be 1D extracting the last valid_pred_len values for each batch
            Dict[key] = Dict[key][valid_pred_bool_inds]
        else:
            # Assume this means that we just need to flatten the tensor and pull out the last valid_pred_len values
            if shp[1] == pred_len:
                Dict[key] = Dict[key][valid_pred_bool_inds]
            elif len(shp) == 2: # otherwise lets keep all remaining dimensions, expanding the second dimension to pred_len, and then flattening that dimension
                Dict[key] = Dict[key][:,None].expand(shp[0], pred_len, shp[1]) #.reshape(-1, shp[1])
                Dict[key] = Dict[key][valid_pred_bool_inds]
            else:
                # Probably need to add support here for covariance matricies. e.g. for end2end uncertainty
                raise ValueError('Cannot handle tensor of shape {}'.format(shp))
    return Dict

class DozerSoilPropEstNet(nn.Module):

    # TODO: Add model configuration parameters
    def __init__(self, feat_keys, sample_dataloader, sample_len, t_reduction, pred_len, d_model, n_heads, num_layers, dim_feedforward,
                 dropout=0.1, pos_encoding='fixed', activation='gelu', norm='BatchNorm', freeze=False, 
                 physics_infused = False, metadata_FEE_param_names= [], unknown_FEE_params=['phi', 'delta', 'beta'], fixed_learnable_FEE_params=[],
                 extra_int_net_FEE_params=[], residual_FEE_params=['d','beta'], unknown_FEE_params_logvars=['phi', 'delta', 'beta'],
                 NormalizeTransform=None, InvNormalizeTransform=None, FEE_bounds=None, add_end2end=True,
                 add_uncertainty=False, add_end2end_uncertainty=False, beta_from_phi=False):
        # FEE_bounds should be FEEClipBounds here as that is how it is used by the FEE model
        # this is the place where you instantiate all your modules
        # you can later access them using the same names you've given them in
        # here
        super(DozerSoilPropEstNet, self).__init__()
        # max_seq_len = config['data_window_len'] if config['data_window_len'] is not None else config['max_seq_len']
        # num_labels = data.labels_df.shape[1]  # dimensionality of labels
        # feat_dim = data.X_train.shape[2]  # dimensionality of features
        # Parameters of the model:
        # feat_keys = ['position', 'velocity', 'action'] #, 'depth'] # Keys to access features to feed to the model
        # unknown_FEE_params = ['alpha', 'rho', ...] # List of FEE params to have model estimate
        # feat_dim = 9 # dimensionality of the features
        # l_in = 60 # length of the input sequence
        # t_reduction = 1 # temporal reduction factor should be integer. Controls convolutional layer stride and kernel size
        # l_model # length of the sequence fed to the transformer
        # d_model # dimensonaliity of the features fed to the transformer
        # TODO: Modules to add:
        # 1. 1D convolutional layer for reucing the temporal dimensionality of the input and projecting to the correct feature dimensionality
        # 2. CNN for depth image (before or after 1D conv?)
        # 3. Transformer encoder
        # 4. FEE Physics model

        self.dim_out = 2 # Dimensionality of the output of the model (should be 2 for x and z forces)

        self.feat_keys = feat_keys
        self.physics_infused = physics_infused
        self.add_end2end = add_end2end
        self.add_uncertainty = add_uncertainty
        self.add_end2end_uncertainty = add_end2end_uncertainty
        self.beta_from_phi = beta_from_phi
        if self.beta_from_phi:
            assert 'phi' in unknown_FEE_params, 'Cannot have beta_from_phi without phi in unknown_FEE_params'
            assert 'beta' in unknown_FEE_params, 'If beta is being estimated from phi, it must be in unknown_FEE_params'
        for param in residual_FEE_params:
            assert param in unknown_FEE_params, 'Cannot have residual_FEE_params that are not in unknown_FEE_params'
        for param in fixed_learnable_FEE_params:
            assert param in metadata_FEE_param_names, 'Cannot have fixed_learnable_FEE_params that are not in metadata_FEE_param_names'
        assert not (self.add_end2end_uncertainty and not self.add_end2end), 'Cannot add end2end uncertainty without adding end2end forces'
        assert not (not self.physics_infused and self.add_end2end), 'Cannot add end2end forces without physics infused model'
        for param in extra_int_net_FEE_params:
            assert param not in metadata_FEE_param_names, 'Cannot have extra_int_net_FEE_params in metadata_FEE_param_names'
        self.normalize = NormalizeTransform # For rescaling output forces
        self.inverse_normalize = InvNormalizeTransform # For rescaling fee_params prior to feeding to FEE model
        self.FEE_bounds = FEE_bounds # For limiting values of the params in the network i.e. FEEClipBounds!!!!
        # Get feat dim from sample loader
        self.example_input = next(iter(sample_dataloader))
        inp = self.pack_input(self.example_input)
        self.device = inp.device
        self.feat_dim = inp.shape[2]
        self.pred_len = pred_len

        max_len = math.ceil(sample_len/t_reduction)

        # Providing FEE params to the model if we are doing physics infused or not
        # This will make the comparison between the two models more fair
        self.metadata_FEE_param_names = metadata_FEE_param_names
        self.metadata_FEE_param_names.sort() # ensures that the order of the params is the same every time (already should be sorted though)
        self.unknown_FEE_params = unknown_FEE_params
        self.unknown_FEE_params.sort() # ensures that the order of the unknown params is the same every time
        self.fixed_learnable_FEE_params = fixed_learnable_FEE_params
        self.fixed_learnable_FEE_params.sort() # ensures that the order of the fixed learnable params is the same every time
        self.extra_int_net_FEE_params = extra_int_net_FEE_params
        self.extra_int_net_FEE_params.sort()
        self.residual_FEE_params = residual_FEE_params
        self.residual_FEE_params.sort() # ensures that the order of the residual params is the same every time
        # Inludes fee params that are being estimated independentlt, i.e. the network actually produces a value for this parameter
        # that is independent of any other estimated parameters.
        # For now all this means is that beta is not included in the independent unknown params if it is being estimated from phi
        # and no residual beta is added to its value
        self.independent_unknown_FEE_params = self.unknown_FEE_params.copy()
        if self.beta_from_phi and 'beta' not in self.residual_FEE_params:
            self.independent_unknown_FEE_params.remove('beta')
        self.fixed_learnable_FEE_params_values_n = torch.nn.ParameterDict()
        for param in self.fixed_learnable_FEE_params:
            if param not in self.residual_FEE_params:
                # Remove fixed learnable params from the independent unknown params list as they are not estimated by the network
                # and are instead fixed values that are learned during training.
                self.independent_unknown_FEE_params.remove(param)
            # Add the normalized fixed learnable params to the model as learnable parameters and organize into dictionary
            self.fixed_learnable_FEE_params_values_n[param] = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float32, device=self.device), requires_grad=True)
        self.independent_unknown_FEE_params.sort() # ensures that the order of the independent unknown params is the same every time
        # This set logic for computing known_FEE_params is a bit convoluted, but it ensures that the known params includes
        # all of the params that are not in the unknown params unless they are in the residual params.
        # The fixed_learnable_FEE_params are not included either as we don't want to bias the network assuming that they are known
        self.known_FEE_params = list((set(self.metadata_FEE_param_names) - (set(self.unknown_FEE_params)-set(self.residual_FEE_params)) - set(self.fixed_learnable_FEE_params)))
        # However, if beta is estimated from phi then we don't want to provide it to the network as a known param regardless of if it is residual or not
        if self.beta_from_phi and 'beta' in self.known_FEE_params:
            self.known_FEE_params.remove('beta')
        self.known_FEE_params.sort() # ensures that the order of the known params is the same every time
        if self.physics_infused:
            # Est. FEE params are fixed across param_len # D
            self.n_independent_unknown_fee = len(self.independent_unknown_FEE_params)
            # Number of known FEE params depends on which known FEE params have varied values within the param_len
            _, known_FEE_pack_inds = self.pack_fee_params(self.example_input['metadata'], self.known_FEE_params)
            # Take the end index for the last known param as the size of the compressed tensor. Should be same as _.shape[1]
            n_known_fee = known_FEE_pack_inds[-1][1]  # Note that we don't have beta in our known params
            n_extra_int_net_fee = len(self.extra_int_net_FEE_params)
        else:
            n_known_fee = 0
            self.n_independent_unknown_fee = 0
            n_extra_int_net_fee = 0

        n_known_fee_uncertainty = 0
        if self.add_uncertainty:
            # Double check that these are set properly too
            self.unknown_FEE_params_logvars = unknown_FEE_params_logvars
            self.unknown_FEE_params_logvars.sort() # ensures that the order of the unknown params is the same every time
            self.known_FEE_params_logvars = list(set(self.metadata_FEE_param_names) - set(self.unknown_FEE_params_logvars))
            self.known_FEE_params_logvars.sort() # ensures that the order of the known params is the same every time
            # Allows for varying number of known FEE params with varied values within the param_len
            _, known_FEE_logvars_pack_inds = self.pack_fee_params(self.example_input['metadata'], self.known_FEE_params_logvars, is_logvar=True)
            n_known_fee_uncertainty = known_FEE_logvars_pack_inds[-1][1] 
            self.n_unknown_fee_logvars = len(self.unknown_FEE_params_logvars)
            # Define a small value to add to the diagonal of the covariance matrix to ensure it is positive definite
            self.chol_eps_n = 1.0e-6 # For adding to normalized force
            self.chol_eps_un = 10.0 # For adding to unnormalized force
        
        if self.add_end2end_uncertainty or (self.add_uncertainty and not self.physics_infused):
            self.n_F_covar = int(self.dim_out + self.dim_out*(self.dim_out-1.0)/2.0) # Triangle rule used to get number of unique elements in a symmetric matrix


        if self.physics_infused:
            self.FEE = FEE(self.FEE_bounds)
            n_out = self.n_independent_unknown_fee
            if self.add_end2end: # Add an additional force that sums with FEE force
                n_out += self.dim_out
            if self.add_uncertainty:
                n_out += self.n_unknown_fee_logvars
            if self.add_end2end_uncertainty: # Add uncertainty for the additional force that sums with FEE force
                n_out += self.n_F_covar
        else:
            n_out = self.dim_out
            if self.add_uncertainty:
                n_out += self.n_F_covar

        self.conv_proj_inp = torch.nn.Conv1d(self.feat_dim, d_model, t_reduction, stride=t_reduction, bias=True)
        self.transformer = TSTransformerEncoderClassiregressor(max_len, d_model,
                                                    n_heads,
                                                    num_layers, dim_feedforward,
                                                    dropout=dropout, pos_encoding=pos_encoding,
                                                    activation=activation,
                                                    norm=norm, freeze=freeze)
        act_layer = _get_activation_layer(activation)
        norm_layer = _get_norm_layer(norm)
        
        # This is the integration network
        self.fc = nn.Sequential(
            nn.Linear(d_model * max_len + n_known_fee + n_known_fee_uncertainty + n_extra_int_net_fee, dim_feedforward),
            act_layer(),
            # nn.Dropout(dropout*(1.0 - freeze)),
            norm_layer(dim_feedforward, eps=1e-5),
            nn.Linear(dim_feedforward, dim_feedforward), # TODO: Using 2 layers here, but maybe should test with how many are needed
            act_layer(),
            # nn.Dropout(dropout*(1.0 - freeze)),
            norm_layer(dim_feedforward, eps=1e-5), # TODO: IDK where norm layers should go
            nn.Linear(dim_feedforward, n_out))
        
        
        # self.fc = nn.Linear(d_model * max_len + n_known_fee, n_out)

    def forward(self, input):
        # Pull relevant data out of dictionary
        inp = self.pack_input(input)
        batch_sz = inp.shape[0]
        inp_device = inp.device
        # permute because pytorch convention for 1D conv is [batch_size, feat_dim, seq_len] but input is [batch_size, seq_len, feat_dim]
        inp = inp.permute(0, 2, 1)
        out = self.conv_proj_inp(inp)
        # Flip back to [batch_size, reduced_seq_len, d_model]
        out = out.permute(0, 2, 1)
        out = self.transformer(out)
        if self.physics_infused:
            # Concatenate the known FEE metadata params to the output of the transformer
            # TODO: Determine if we need a clone here
            known_param_subset,_ = self.pack_fee_params(input['metadata'], self.known_FEE_params + self.extra_int_net_FEE_params)
            # Also concatenate the known FEE metadata params uncertainties to the output of the transformer
            if self.add_uncertainty:
                known_param_subset_logvars, _ = self.pack_fee_params(input['metadata'], self.known_FEE_params_logvars, is_logvar=True)
                known_param_subset = torch.cat((known_param_subset, known_param_subset_logvars), dim=1)
            out = torch.cat((torch.flatten(out, start_dim=1), known_param_subset), dim=1)
        out = self.fc(out)

        # TODO: Consider moving all of this normalization logic into the FEE model
         # Define dict that we will construct for normalization purposes
        _norm_dict = {'metadata': {'normalized': torch.ones(batch_sz, dtype=torch.bool, device=inp_device)}}
        _unnorm_dict = {'metadata': {'normalized': torch.zeros(batch_sz, dtype=torch.bool, device=inp_device), 'metadata_processed': torch.tensor([True], dtype=torch.bool, device=inp_device)}}
        estimates_n = copy.deepcopy(_norm_dict)
        if self.physics_infused:
            # Making est_params out of fc net be normalized param values.
            # This may make learning the params a little easier as the scale is already correct
            if self.add_end2end:
                if self.add_uncertainty:
                    start_ind = 0
                    end_ind = self.n_independent_unknown_fee
                    est_params_n = torch.clone(out[:, start_ind:end_ind])
                    estimates_n['metadata'].update(self.unpack_fee_params(est_params_n, self.independent_unknown_FEE_params))

                    start_ind = end_ind
                    end_ind += self.n_unknown_fee_logvars
                    est_params_logvars_n = torch.clone(out[:, start_ind:end_ind])
                    estimates_n['metadata'].update(self.unpack_fee_params(est_params_logvars_n, self.unknown_FEE_params_logvars, is_logvar=True))
                else:
                    start_ind = 0
                    end_ind = self.n_independent_unknown_fee
                    est_params_n = torch.clone(out[:, start_ind:end_ind])
                    estimates_n['metadata'].update(self.unpack_fee_params(est_params_n, self.independent_unknown_FEE_params))
                
                start_ind = end_ind
                end_ind += self.dim_out
                f_end2end_n = torch.clone(out[:, start_ind:end_ind])
                estimates_n['end2end'] = f_end2end_n

                if self.add_end2end_uncertainty:
                    start_ind = end_ind
                    end_ind += self.n_F_covar
                    # TODO: Double check end_ind is same as final size of out
                    # This is the the lower triangular matrix L that represents the
                    # cholesky decomposition of the covariance matrix of the end2end force
                    # We will use this to compute the covariance matrix of the FEE force
                    f_end2end_chol_n = torch.clone(out[:, start_ind:end_ind])
                    Lt = torch.zeros(batch_sz, self.dim_out, self.dim_out, device=inp_device)
                    row_inds, col_inds = torch.triu_indices(self.dim_out, self.dim_out)
                    Lt[:,row_inds, col_inds] = f_end2end_chol_n
                    L = torch.transpose(Lt, 1, 2) # Make L lower triangular
                    estimates_n['end2end_covar'] = L@Lt + self.chol_eps_n*torch.eye(self.dim_out, device=inp_device).repeat((batch_sz,1,1))
            else:
                if self.add_uncertainty:
                    start_ind = 0
                    end_ind = self.n_independent_unknown_fee
                    est_params_n = torch.clone(out[:, start_ind:end_ind])
                    estimates_n['metadata'].update(self.unpack_fee_params(est_params_n, self.independent_unknown_FEE_params))

                    start_ind = end_ind
                    end_ind += self.n_unknown_fee_logvars
                    est_params_logvars_n = torch.clone(out[:, start_ind:end_ind])
                    estimates_n['metadata'].update(self.unpack_fee_params(est_params_logvars_n, self.unknown_FEE_params_logvars, is_logvar=True))
                else:
                    est_params_n = torch.clone(out)
                    estimates_n['metadata'].update(self.unpack_fee_params(est_params_n, self.independent_unknown_FEE_params))

            # Add in the fixed learnable FEE params here, prior to un-normalizing to make learning them easier
            # TODO: See if we can do the un-normalization on the lower dim representaiton and then expand it
            for key in self.fixed_learnable_FEE_params:
                if inp_device != self.fixed_learnable_FEE_params_values_n[key].device:
                    self.fixed_learnable_FEE_params_values_n[key] = self.fixed_learnable_FEE_params_values_n[key].to(inp_device)
                estimates_n['metadata'][key] = self.fixed_learnable_FEE_params_values_n[key].repeat(batch_sz)
            # Instead of making this dict might just be able to call this function directly
            # self.inverse_normalize.apply_inverse_normalization(est_params_n, 'metadata*FEE_params', FEE_params_partial=self.FEE_params_partial)
            estimates_un = self.inverse_normalize(estimates_n)
            # Clip the logvar ranges to be within the range of the model
            # for key in self.unknown_FEE_params_logvars:
            #     estimates_un['metadata'][key+'_logvar'] = torch.clamp(estimates_un['metadata'][key+'_logvar'], min=self.FEE_bounds[key+'_logvar'][0], max=self.FEE_bounds[key+'_logvar'][1])
            # This is a bit repetitive (could use metadata portion of input), but I don't want to rewrite right now
            fee_inp_dict_n = {}
            fee_inp_dict_n['metadata'] = copy.deepcopy(input['metadata'])
            fee_inp_dict_un = self.inverse_normalize(fee_inp_dict_n)
            combined_fee_params = self.combine_known_and_est_FEE_params(fee_inp_dict_un['metadata'], estimates_un['metadata'], beta_from_phi=self.beta_from_phi)
            
            # Add full FEE params computed from the residuals to the combined FEE params that are output from the network
            # This is necessary because the residuals are added to the base params in the combine_known_and_est_FEE_params function after
            # being un-normalized. Therefore the normalized values for the full parameters e.g. d for d_res, are not included in the estimates_n dict yet
            full_fee_keys = self.residual_FEE_params.copy()
            # Additionally include beta if we are estimating it from phi
            if self.beta_from_phi and 'beta' not in full_fee_keys:
                full_fee_keys.append('beta')
            res_dict_un = copy.deepcopy(_unnorm_dict)
            for key in full_fee_keys:
                res_dict_un['metadata'][key] = combined_fee_params[key].clone()

            # Normalize and add to estimates_n
            res_dict_n = self.normalize(res_dict_un)
            for key in full_fee_keys:
                estimates_n['metadata'][key] = res_dict_n['metadata'][key]

            combined_fee_params = self.expand_and_flatten_FEE_params(combined_fee_params)
            f_fee_un, N_gamma_beta, dN_gamma_beta, N_c, angsum, delta_leq_phi, J_dict = self.FEE(combined_fee_params)

            if self.add_uncertainty:

                # Now formulate the Jacobian vector taking care to ensure the ordering of the keys is the same as the ordering of the params in the FEE_params_vars
                J_keys = self.metadata_FEE_param_names.copy()
                # Remove s_q as we don't currently have it in the Jacobian math because it wasn't used previously.
                # TODO: Consider adding s_q to the jacobian math to enable use of s_q_logvars. Right now can use Q_logvars instead and it should be fine.
                J_keys.remove('s_q')
                J = torch.stack([J_dict[key] for key in J_keys], dim=2) # This will ensure the ordering of the keys is the same as the ordering of the params in the FEE_params_vars
                # TODO: Consider detatching J here so that FEE param estimates don't get affected by the goal of estimating uncertainties...
                J = J.detach()

                # Only apply nullspace uncertainty estimation to the FEE params that are estimated and have logvars
                J_est_keys = list(set(self.unknown_FEE_params_logvars.copy()).intersection(set(self.unknown_FEE_params.copy())))
                if 'beta' in J_est_keys:
                    # remove beta from J_est_keys as we have other constraints on beta (arg min N_gamma_beta via min |dN_gamma_beta|)
                    J_est_keys.remove('beta')
                n_null_est = len(J_est_keys)
                J_est_keys.sort()
                J_est_keys_unmod = J_est_keys.copy() # Useful for combining with estimated FEE params logvars
                # Do we scale by the parameters or the logvars for the parameters?
                J_dict_fx = {key: J_dict[key][:,0] for key in J_est_keys}
                J_dict_fz = {key: J_dict[key][:,1] for key in J_est_keys}
                J_dict_fx_scaled = self.inverse_normalize.inverse_normalize_metadata(J_dict_fx, scale_only=True)
                J_dict_fz_scaled = self.inverse_normalize.inverse_normalize_metadata(J_dict_fz, scale_only=True)
                # Recombine the scaled Jacobians
                J_dict_scaled = {key: torch.stack((J_dict_fx_scaled[key], J_dict_fz_scaled[key]), dim=1) for key in J_est_keys}
                J_est_scaled = torch.stack([J_dict_scaled[key] for key in J_est_keys], dim=2)
                J_est_scaled = J_est_scaled.reshape(batch_sz, self.pred_len*self.dim_out, n_null_est)
                J_est = torch.stack([J_dict[key] for key in J_est_keys], dim=2)
                J_est = J_est.reshape(batch_sz, self.pred_len*self.dim_out, n_null_est)

                # TODO: All of this should be the same for each run. Move into init
                # Also, think about if this is what we wnat to use for null_std or if we want something else
                null_std_dict_n = copy.deepcopy(_norm_dict)
                null_logvar_dict_n = copy.deepcopy(_norm_dict)
                null_scale = 1.0 # TODO: Should be a parmaeter of the network that can change after training
                null_std_n = null_scale*torch.ones(n_null_est,1, device=inp_device)
                for key in J_est_keys:
                    # Give the normalized std a value of 1.0 to back out the scaled std
                    null_std_dict_n['metadata'][key] = null_scale*torch.ones(1, device=inp_device)
                    null_logvar_dict_n['metadata'][key+'_logvar'] = null_scale*torch.ones(1, device=inp_device)
                null_std_dict_un = self.inverse_normalize(null_std_dict_n, scale_only=True)
                null_logvar_dict_un_old = self.inverse_normalize(null_logvar_dict_n, scale_only=False)
                null_std_un = torch.stack([ null_std_dict_un['metadata'][key].abs() for key in J_est_keys])
                null_std_un_old = torch.sqrt(torch.stack([ null_logvar_dict_un_old['metadata'][key+'_logvar'] for key in J_est_keys]).exp())
                null_var_un_old = torch.stack([ null_logvar_dict_un_old['metadata'][key+'_logvar'] for key in J_est_keys]).exp()

                rtol = 0.05 # TODO: Should be a parameter of the network that can change after training
                atol = None
                atol_scaled = 30000.0 * 0.2
                batch_eye = torch.eye(n_null_est,device=inp_device).repeat((batch_sz,1,1))
                # Nullspace projection Math: https://robotics.stackexchange.com/questions/23600/redundancy-and-null-space-projection
                # The use of linalg.lstsq is supposedly more stable than the inverse method i.e. J_est.pinv(rcond=rcond)@J_est
                # But it doesn't support use of rtol on GPU so we will use the inverse method for now
                # FEE_params_std_null = (batch_eye - torch.linalg.lstsq(J_est, J_est, rcond=rcond).solution)@null_std_un
                # TODO: Resume Here and double check that it works with the normal dataset
                # batch_eye_64 = batch_eye.double()
                # J_est_64 = J_est.double()
                # null_std_un_64 = null_std_un.double()
                # FEE_params_std_null_64 = ((batch_eye_64 - torch.linalg.pinv(J_est_64)@J_est_64)@null_std_un_64).squeeze(dim=2)
                # The individual projection is necessarily smaller
                # FEE_params_std_null = (torch.diagonal(batch_eye - torch.linalg.pinv(J_est, atol=atol_scaled, rtol=rtol)@J_est, dim1=1, dim2=2)*null_std_un.T).abs()
                # FEE_params_std_null = (((batch_eye - torch.linalg.pinv(J_est, atol=atol_scaled, rtol=rtol)@J_est)@torch.diag(null_std_un[:,0])).abs()).sum(dim=2)
                FEE_params_var_null = torch.diagonal(((batch_eye - torch.linalg.pinv(J_est, atol=atol_scaled, rtol=rtol)@J_est)@torch.diag(null_var_un_old[:,0])).abs(),dim1=1,dim2=2)
                # FEE_params_std_null_scaled = (torch.diagonal(batch_eye - torch.linalg.pinv(J_est_scaled, atol=atol_scaled, rtol=rtol)@J_est_scaled, dim1=1, dim2=2)*null_std_n.T).abs()
                FEE_params_std_null_scaled_n = (((batch_eye - torch.linalg.pinv(J_est_scaled, atol=atol_scaled, rtol=rtol)@J_est_scaled)@torch.diag(null_std_n[:,0])).abs()).sum(dim=2)
                FEE_params_std_null_scaled_n_metadata = self.unpack_fee_params(FEE_params_std_null_scaled_n, J_est_keys_unmod, is_logvar=False)
                # Get back in the unnormalized space
                FEE_params_std_null_scaled_un_metadata = self.inverse_normalize.inverse_normalize_metadata(FEE_params_std_null_scaled_n_metadata, scale_only=True)
                # Change to logvar keyword for now.
                FEE_params_std_null_scaled_metadata = {}
                for key in J_est_keys_unmod:
                    FEE_params_std_null_scaled_metadata[key+'_logvar'] = FEE_params_std_null_scaled_un_metadata[key].abs()
                #TODO: Try version of this where we use the a scaled version of J_est and set the rtol wrt that..
                # FEE_params_std_null = (((batch_eye - torch.linalg.pinv(J_est, atol=atol, rtol=rtol)@J_est)@null_std_un_old).squeeze(dim=2)).abs()
                # NOTE: this is still the std not the logvar. Keeping this way so we can add to the estimated std
                FEE_params_var_null_metadata = self.unpack_fee_params(FEE_params_var_null, J_est_keys_unmod, is_logvar=True) # Double check this works....
                # FEE_params_std_null_scaled_metadata = self.unpack_fee_params(FEE_params_std_null_scaled, J_est_keys_unmod, is_logvar=True) # TODO: Decide on logvar vs std
                # Now we need to convert the std back to logvars and then to normalized logvars
                full_logvars_dict_un = copy.deepcopy(_unnorm_dict)
                for key in J_est_keys_unmod:
                    full_logvars_dict_un['metadata'][key+'_logvar_nn'] = estimates_un['metadata'][key+'_logvar'].clone()
                    # NOTE: FEE_params_std_null_metadata uses param name, but contains std here
                    # param_std = FEE_params_std_null_metadata[key+'_logvar'].abs()
                    param_var = FEE_params_var_null_metadata[key+'_logvar'].abs() # Shouldn't need abs here as it is above
                    # param_std = FEE_params_std_null_scaled_metadata[key+'_logvar']
                    # Clip the unc to be within the bounds
                    # param_logvar = torch.clamp(pow(param_std, 2).log(), min=self.FEE_bounds[key+'_logvar'][0], max=self.FEE_bounds[key+'_logvar'][1])
                    # param_std = torch.sqrt(param_logvar.exp())
                    # Disabling clipping for now
                    # param_logvar = pow(param_std, 2).log()
                    param_logvar = param_var.log()
                    full_logvars_dict_un['metadata'][key+'_logvar_null'] = param_logvar
                    # Take the maximum of the null std and force propogation std. Idea is that the null std is the minimum std for estimatabiilty
                    full_logvars_dict_un['metadata'][key+'_logvar'] = torch.maximum(param_logvar, estimates_un['metadata'][key+'_logvar'])
                    # full_logvars_dict_un['metadata'][key+'_logvar'] = estimates_un['metadata'][key+'_logvar'] # DEBUGGING no nulll now
                    # full_logvars_dict_un['metadata'][key+'_logvar'] = param_logvar # Debugging no force unc
                    # full_logvars_dict_un['metadata'][key+'_logvar'] = pow(FEE_params_std_null_metadata[key+'_logvar'].abs() + torch.sqrt(estimates_un['metadata'][key+'_logvar'].exp()), 2).log()
                    # Overwrite the std of the estimated FEE params with the combined uncertainties to encourage reducing the null space unc. 
                    # estimates_un['metadata'][key+'_logvar'] = full_logvars_dict_un['metadata'][key+'_logvar']
                    # Add the std of the estimated FEE params to the std of the null FEE params then square and take the log to get the logvar
                    # full_logvars_dict_un['metadata'][key+'_logvar'] = pow(FEE_params_std_null_metadata[key+'_logvar'].abs() + torch.sqrt(estimates_un['metadata'][key+'_logvar'].exp()), 2).log()
                full_logvars_dict_n = self.normalize(full_logvars_dict_un)
                # TODO: Resume here trying to figure out if gamma std null is always bigger than gamma std nn
                # Now add back into the estimates_n dict
                for key in J_est_keys_unmod:
                    estimates_n['metadata'][key+'_logvar'] = full_logvars_dict_n['metadata'][key+'_logvar']
                    estimates_n['metadata'][key+'_logvar_nn'] = full_logvars_dict_n['metadata'][key+'_logvar_nn']
                    estimates_n['metadata'][key+'_logvar_null'] = full_logvars_dict_n['metadata'][key+'_logvar_null']
                # FEE_params_std_null = FEE_params_std_null.permute(0,2,1).repeat(1,self.pred_len*self.dim_out,1)
                # FEE_params_vars_null = pow(FEE_params_std_null, 2)
                # FEE_params_vars_null = FEE_params_vars_null.repeat((self.pred_len,1))
                    
                # Combine the known and unknown FEE params logvars
                combined_fee_params_logvars = self.combine_known_and_est_FEE_logvars(fee_inp_dict_un['metadata'], estimates_un['metadata'])
                combined_fee_params_logvars = self.expand_and_flatten_FEE_params(combined_fee_params_logvars, is_logvar=True)
                FEE_params_logvars = self.extract_FEE_params_logvars_tensor(combined_fee_params_logvars)

                # Compute the variance of the FEE force propogated from the variance of the FEE params
                # TODO: Document this math from my photo and add to paper
                Jx = J[:,0,:]
                Jz = J[:,1,:]
                FEE_params_vars = FEE_params_logvars.exp() # Reverse the log to get the variances
                Sigma_Fxx_fee_contrib = pow(Jx, 2)*FEE_params_vars
                Sigma_Fxx = torch.sum(Sigma_Fxx_fee_contrib, dim=1)
                Sigma_Fzz_fee_contrib = pow(Jz, 2)*FEE_params_vars
                Sigma_Fzz = torch.sum(Sigma_Fzz_fee_contrib, dim=1)
                Sigma_Fxz_fee_contrib = Jx * Jz * FEE_params_vars
                Sigma_Fxz = torch.sum(Sigma_Fxz_fee_contrib, dim=1)
                # If the determinant is negative then the matrix is not positive definite
                # This can happen due to numerical errors I think...
                # We will just add a small value to the diagonal to make sure it is positive definite
                Sigma_F_FEE = self.chol_eps_un*torch.eye(self.dim_out, device=inp_device).repeat((batch_sz*self.pred_len,1,1))
                Sigma_F_FEE[:,0,0] += Sigma_Fxx
                Sigma_F_FEE[:,1,1] += Sigma_Fzz
                Sigma_F_FEE[:,0,1] += Sigma_Fxz
                Sigma_F_FEE[:,1,0] += Sigma_Fxz
                Sigma_F_fee_contrib = torch.zeros(batch_sz*self.pred_len, len(J_keys), self.dim_out, self.dim_out, device=inp_device)
                Sigma_F_fee_contrib[:,:,0,0] = Sigma_Fxx_fee_contrib
                Sigma_F_fee_contrib[:,:,1,1] = Sigma_Fzz_fee_contrib
                Sigma_F_fee_contrib[:,:,0,1] = Sigma_Fxz_fee_contrib
                Sigma_F_fee_contrib[:,:,1,0] = Sigma_Fxz_fee_contrib
                # if torch.any(torch.linalg.det(Sigma_F_FEE) < 0):
                #     print('WARNING: Sigma_F_FEE is not positive definite. Adding small value to diagonal to make it positive definite.')


                Sigma_F = Sigma_F_FEE.clone()

            f_un = f_fee_un.clone()
            if self.add_end2end:
                end2end_expanded = {}
                end2end_expanded['end2end'] = estimates_un['end2end']
                if self.add_end2end_uncertainty:
                    end2end_expanded['end2end_covar'] = estimates_un['end2end_covar']
                end2end_expanded = expand_and_flatten(end2end_expanded, self.pred_len)
                f_un += end2end_expanded['end2end']
                if self.add_end2end_uncertainty:
                    Sigma_F_end2end = end2end_expanded['end2end_covar']
                    # Assume that the end2end force is independent of the FEE force
                    # This is probably not true, but is a good approximation for now
                    # Assuming independence, we can just add the variances: https://en.wikipedia.org/wiki/Sum_of_normally_distributed_random_variables
                    Sigma_F += Sigma_F_end2end
            
            # Normalize the output forces
            f_dict_un = copy.deepcopy(_unnorm_dict)
            f_dict_un['cuttingForce'] = f_un
            f_dict_un['cuttingForce_FEE'] = f_fee_un
            if self.add_uncertainty:
                f_dict_un['cuttingForce_FEE_covar'] = Sigma_F_FEE
                # end2end_covar is already in estimates_n so we don't need to add it here
                # It is actually normalized, and uses a slightly different naming convention
                f_dict_un['cuttingForce_covar'] = Sigma_F
                f_dict_un['Sigma_F_fee_contrib'] = Sigma_F_fee_contrib
                f_dict_un['J'] = J # NOTE: This is not normalized and the below call to normalize will not normalize it
            f_dict_un['N_gamma_beta'] = N_gamma_beta
            f_dict_un['dN_gamma_beta'] = dN_gamma_beta
            f_dict_un['N_c'] = N_c
            f_dict_un['angsum'] = angsum
            f_dict_un['delta_leq_phi'] = delta_leq_phi
            # THis is ugly, but works for now
            # Use the expanded end2end forces to pass back pred_len long forces
            if self.add_end2end:
                f_dict_un.update(end2end_expanded)
            f_dict_n = self.normalize(f_dict_un)
            f_dict_n = self.refactor_FEE_preds_to_pred_len(f_dict_n)

            # estimates_n only have one value per sample (1 per pred_len) so they don't need refactored
            f_dict_n['metadata'].update(estimates_n['metadata'])


        else:
            if self.add_uncertainty:
                start_ind = 0
                end_ind = self.dim_out
                F_n = torch.clone(out[:, start_ind:end_ind])
                estimates_n['cuttingForce'] = F_n

                start_ind = end_ind
                end_ind += self.n_F_covar
                F_chol_n = torch.clone(out[:, start_ind:end_ind])
                Lt = torch.zeros(batch_sz, self.dim_out, self.dim_out, device=inp_device)
                row_inds, col_inds = torch.triu_indices(self.dim_out, self.dim_out)
                Lt[row_inds, col_inds] = F_chol_n
                L = torch.transpose(Lt, 1, 2) # Make L lower triangular
                estimates_n['cuttingForce_covar'] = L@Lt + self.chol_eps_n*torch.eye(self.dim_out, device=inp_device).repeat((batch_sz,1,1))
            else:
                F_n = torch.clone(out)
                estimates_n['cuttingForce'] = F_n

            f_dict_n = estimates_n
    
        return f_dict_n
    
    def get_fixed_learnable_FEE_param(self, key):
        assert key in self.fixed_learnable_FEE_params, 'Key {} is not a fixed learnable FEE param'.format(key)
        # Un-normalize the fixed learnable param before returning it
        param_n = self.fixed_learnable_FEE_params_values_n[key].clone()
        device = param_n.device
        param_norm_dict = {'metadata': {'normalized': torch.ones(1, dtype=torch.bool, device=device), key: param_n}}
        param_un_dict = self.inverse_normalize(param_norm_dict)
        return param_un_dict['metadata'][key].cpu().detach().item()
    
    # Will return a dictionary with all FEE params where residuals are added to the estimated params
    # and beta is computed from phi if beta_from_phi is True
    def combine_known_and_est_FEE_params(self, known_fee_params_dict, est_FEE_params_dict, beta_from_phi=False):
        # It is important to ensure that the known and estimated FEE params are un-normalized before combining them
        # because we also add residual components here that may have a different normalization scale and because
        # we may calculate beta from phi here which needs to be un-normalzied due to the formula used to calculate it
        # TODO: Could add in un-normalization here to ensure that it is done
        assert torch.all(known_fee_params_dict['normalized'] == False), 'Known FEE params must be un-normalized before combining with estimated FEE params'
        assert torch.all(est_FEE_params_dict['normalized'] == False), 'Estimated FEE params must be un-normalized before combining with known FEE params'
        combined_fee_params_dict = {}
        params = self.metadata_FEE_param_names.copy()
        params.remove('beta') # We will add beta back in after this loop to simplify logic
        for key in params:
            if key in self.residual_FEE_params:
                est_res_params = est_FEE_params_dict[key+'_res'].clone()
                # Use the estimated params as the base params if they are available
                # This should only occur if the param is a fixed learnable param
                if key in est_FEE_params_dict.keys():
                    assert key in self.fixed_learnable_FEE_params, 'Residual param {} should not be in estimated FEE params'.format(key)
                    base_params = est_FEE_params_dict[key].clone()
                else:
                    base_params = known_fee_params_dict[key].clone()
                if est_res_params.shape != base_params.shape:
                    # Assumption is that base_params is size (batch_sz,pred_len), where as base_params is only (batch_sz)
                    # so we need to unsqueeze it to add them together
                    est_res_params = est_res_params.unsqueeze(dim=1)
                # Now combine the base with the residual
                combined_fee_params_dict[key] = base_params + est_res_params
            elif key in self.unknown_FEE_params: # and not a residual param
                combined_fee_params_dict[key] = est_FEE_params_dict[key].clone()
            elif key in self.known_FEE_params: # and not a residual param or unknown param
                combined_fee_params_dict[key] = known_fee_params_dict[key].clone()
            else:
                # Should never occur if we did our set math right in the init
                raise Exception('Key {} not found in either known or estimated FEE params'.format(key))
        
        # Now add beta back in accounting for fact that it may additionally be computed from phi
        # I don't like how there is so much repition here, but it ensures that beta could be computed from phi
        # even in the case that phi is a residual param
        if beta_from_phi:
            # TODO: Think about detatching here to keep estimation of beta separte from that of phi even if it is a residual param
            phi_for_beta = combined_fee_params_dict['phi'].clone().detach()
        if 'beta' in self.residual_FEE_params:
            est_res_params = est_FEE_params_dict['beta_res'].clone()
            if beta_from_phi:
                # beta was computed from phi above and placed in the combined dict
                base_params = self.FEE.get_beta_from_phi(phi_for_beta)
            else:
                base_params = known_fee_params_dict['beta'].clone()
            if est_res_params.shape != base_params.shape:
                # Assumption is that base_params is size (batch_sz,pred_len), where as base_params is only (batch_sz)
                # so we need to unsqueeze it to add them together
                est_res_params = est_res_params.unsqueeze(dim=1)
            # Now combine the base with the residual
            combined_fee_params_dict['beta'] = base_params + est_res_params
        elif 'beta' in self.unknown_FEE_params: # and not a residual param
            if beta_from_phi: # beta is unknown, but not residual, and computed from phi, therefore it is not independent
                # beta was computed from phi above and placed in the combined dict
                combined_fee_params_dict['beta'] = self.FEE.get_beta_from_phi(phi_for_beta)
            else: # beta is unknown, but not residual, and not computed from phi, therefore it is independently estimated
                combined_fee_params_dict['beta'] = est_FEE_params_dict['beta'].clone()
        elif 'beta' in self.known_FEE_params: # and not a residual param or unknown param
            # beta_from_phi cannot be true if beta is a known param
            combined_fee_params_dict['beta'] = known_fee_params_dict['beta'].clone()
        else:
            # Should never occur if we did our set math right in the init
            raise Exception('Key {} not found in either known or estimated FEE params'.format('beta'))
        
        combined_fee_params_dict['normalized'] = known_fee_params_dict['normalized'].clone()
        return combined_fee_params_dict
    

    # Will return a dictionary with all FEE param logvars
    def combine_known_and_est_FEE_logvars(self, known_fee_params_dict, est_FEE_params_dict):
        assert torch.all(known_fee_params_dict['normalized'] == est_FEE_params_dict['normalized']), 'Known and estimated FEE params must have the same normalization status'
        combined_fee_params_dict = {}
        for key in self.metadata_FEE_param_names:
            key_logvar = key + '_logvar'
            if key in self.known_FEE_params_logvars:
                combined_fee_params_dict[key_logvar] = known_fee_params_dict[key_logvar].clone()
            elif key in self.unknown_FEE_params_logvars:
                combined_fee_params_dict[key_logvar] = est_FEE_params_dict[key_logvar].clone()
            else:
                raise Exception('Key {} not found in either known or estimated FEE params logvars'.format(key))
        
        combined_fee_params_dict['normalized'] = known_fee_params_dict['normalized'].clone()
        return combined_fee_params_dict
    
    

    def expand_and_flatten_FEE_params(self, params, is_logvar=False):
        # Expand the tensor to be pred_len long for each batch if it is 1D
        # Then Flatten the tensor to be 1D
        # Only use override keys if you are trying to expand and flatten a subset of the params
        keys = self.metadata_FEE_param_names.copy()
        if is_logvar:
            keys = [key + '_logvar' for key in keys]
        params = expand_and_flatten(params, self.pred_len, keys=keys)
        return params

    def refactor_FEE_preds_to_pred_len(self, preds):
        for key in preds:
            if key == 'metadata': # Ignoring metadata for now
                continue
            shp = preds[key].shape
            if len(shp) == 4: # Jacobian FEE contirbution
                assert shp[0] % self.pred_len == 0, 'First dimension of tensor must be divisible by pred_len'
                batch_sz = shp[0] // self.pred_len
                preds_reshaped = torch.zeros(batch_sz, self.pred_len, shp[1], shp[2], shp[3], device=preds[key].device)
                for i in range(batch_sz):
                    for j in range(self.pred_len):
                        preds_reshaped[i,j] = preds[key][i*self.pred_len + j]
                preds[key] = preds_reshaped
            elif len(shp) == 3: # Force Covariance matrix or Jacobians
                # ensure that shp[0] is divisible by pred_len
                assert shp[0] % self.pred_len == 0, 'First dimension of tensor must be divisible by pred_len'
                batch_sz = shp[0] // self.pred_len
                preds_reshaped = torch.zeros(batch_sz, self.pred_len, shp[1], shp[2], device=preds[key].device)
                for i in range(batch_sz):
                    for j in range(self.pred_len):
                        preds_reshaped[i,j] = preds[key][i*self.pred_len + j]
                preds[key] = preds_reshaped
            elif len(shp) == 2: # 2D tensor e.g Forces
                px = preds[key][:,0].reshape(-1, self.pred_len)
                pz = preds[key][:,1].reshape(-1, self.pred_len)
                # Produces tensor with [batch_sz, pred_len, 2]
                preds[key] = torch.stack((px, pz), dim=2)
            elif len(shp) == 1:
                preds[key] = preds[key].view(-1, self.pred_len)
            else:
                raise Exception('Key {} has shape {} which is not 2D'.format(key, shp))
        return preds

    
    # Packs dictionary of tensors into a single tensor for use in the network
    # Used for compressing features for consumption by integration network
    def pack_fee_params(self, metadata, keys, is_logvar=False):
        first = True
        # pack_inds includes the indicies of the packed tensor for each key
        # where the order of the indicies is the same as the order of the keys
        # e.g. pack_inds[4] is the start and end indicies of the 5th key
        for i, key in enumerate(keys):
            if is_logvar:
                key = key + '_logvar'
            if key not in metadata:
                raise Exception('Key {} not found in metadata'.format(key))
            else:
                add_m = metadata[key].clone()
                if len(add_m.shape) == 1:
                    add_m = torch.unsqueeze(add_m, dim=1)
                if first:
                    out = add_m
                    pack_inds = [[0,add_m.shape[1]]]
                    first = False
                else:
                    out = torch.hstack((out, add_m))
                    start = pack_inds[i-1][1]
                    end = start + add_m.shape[1]
                    pack_inds.append([start, end])

        return out, pack_inds
    
    # TODO: If needed we can make this work with pack_inds instead of assuming the order of the keys
    def unpack_fee_params(self, packed_params, param_names, is_logvar=False):
        params_dict = {}
        param_names_copy = param_names.copy()
        for i, name in enumerate(param_names_copy):
            if is_logvar:
                name = name + '_logvar'
            # Note that even if a param is also in the fixed learnable FEE params, we only ever want to unpack the residual
            # because the fixed learnable params are not estimated by the network outputs and are instead independent
            elif name in self.residual_FEE_params: 
                name = name + '_res'
            params_dict[name] = packed_params[:, i]
        return params_dict


    # Used for compressing features into vector for Jacobain calculation
    def extract_FEE_params_logvars_tensor(self, fee_params_logvars):
        logvar_keys = self.metadata_FEE_param_names.copy() # This should ensure the apropriate order of the combined tensor
        logvar_keys.remove('s_q') # We don't currently estimate s_q or take its derivative
        FEE_params_logvars = None
        for key in logvar_keys:
            key = key + '_logvar'
            if FEE_params_logvars is None:
                FEE_params_logvars = fee_params_logvars[key].clone()
            else:
                FEE_params_logvars = torch.vstack((FEE_params_logvars, fee_params_logvars[key].clone()))
        return FEE_params_logvars.T # So format is [batch_sz, n_params]

    
    def get_example_input(self):
        return self.example_input, self.feat_dim
    
    # Pack input features dict into tensor
    def pack_input(self, input_dict):
        inp_list = []
        for feat_key in self.feat_keys:
            inp_list.append(input_dict[feat_key])
        inp = torch.cat((inp_list),2)
        return inp
    
#### Loss Functions and Metrics ####
class ReLU_bound(nn.Module):
    def __init__(self, lower_bound=None, upper_bound=None, weight=1.0):
        super(ReLU_bound, self).__init__()
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.weight = weight
        self.relu = nn.ReLU()
    
    def forward(self, x):
        l = torch.zeros(x.shape, device=x.device)
        if self.lower_bound is not None:
            l += self.relu(self.lower_bound - x)*self.weight
        if self.upper_bound is not None:
            l += self.relu(x - self.upper_bound)*self.weight
        valid = (l == 0)
        out = torch.mean(l)
        return out, valid
    
class MSE_reg(nn.Module):
    def __init__(self, setpoint=0.0, weight=1.0, max=None):
        super(MSE_reg, self).__init__()
        self.weight = weight
        self.setpoint = setpoint
        self.max = max
    
    def forward(self, x, no_mean=False):
        if type(self.setpoint) is type(torch.tensor(0.0)):
            self.setpoint = self.setpoint.to(x.device)
        # TODO: Decide if we want our losses to return means or not.
        out = (x - self.setpoint).pow(2) * self.weight
        if self.max is not None:
            out = torch.clamp(out, max=self.max)
        if not no_mean:
            out = torch.mean(out)
        return out

    def forward_subtraction(self, x, y, no_mean=False):
        z = x - y
        out = self.forward(z, no_mean=no_mean)
        return out
    

# XZ here refers to the fact that the data is inherently 2d and we want to weight the x and z dimensions differently
class MSE_reg_invalidate_xzweight(MSE_reg):
    def __init__(self, setpoint=0.0, weight=1.0, xz_weight=[1.0,1.0], max=None):
        super(MSE_reg_invalidate_xzweight, self).__init__(setpoint, weight, max)
        self.xz_weight = torch.tensor(xz_weight)
    
    def forward_valid(self, x, valid):
        valid_frac = torch.mean(valid.float())
        if valid_frac == 0:
            out = torch.tensor(0, dtype=torch.float, device=x.device)
        else:
            out = super(MSE_reg_invalidate_xzweight, self).forward(x[valid], no_mean=True)
            if self.xz_weight.device != out.device:
                self.xz_weight = self.xz_weight.to(out.device)
            # get mean of all the dimensions
            out = torch.mean(out * self.xz_weight, dim=[0,1])
        return out
    
    # Overload the forward function to include a y argument for a subtraction argument MAE(x-y)
    def forward_valid_subtraction(self, x, y, valid):
        # setpoint should be 0.0 for difference MAE
        assert self.setpoint == 0.0, 'Subtraction argument MSE_reg_invalidate_xzweight does not support setpoint other than 0.0'
        valid_frac = torch.mean(valid.float())
        if valid_frac == 0:
            out = torch.tensor(0, dtype=torch.float, device=x.device)
        else:
            z = x[valid] - y[valid]
            all_valid = torch.ones(z.shape[0], dtype=torch.bool, device=z[0].device)
            out = self.forward_valid(z, all_valid)
        return out
    
class MAE_reg(nn.Module):
    def __init__(self, setpoint=0.0, weight=1.0, max=None):
        super(MAE_reg, self).__init__()
        self.weight = weight
        self.setpoint = setpoint
        self.max = max
    
    # pass no_mean = True to get the elementwise MAE instead of the mean MAE
    def forward(self, x, no_mean=False):
        if type(self.setpoint) is type(torch.tensor(0.0)):
            self.setpoint = self.setpoint.to(x.device)
        # TODO: Decide if we want our losses to return means or not.
        out = torch.abs(x - self.setpoint) * self.weight
        if self.max is not None:
            out = torch.clamp(out, max=self.max)
        if not no_mean:
            out = torch.mean(out)
        return out
    
    # Overload the forward function to include a y argument for a subtraction argument MAE(x-y)
    def forward_subtraction(self, x, y, no_mean=False):
        z = x - y
        out = self.forward(z, no_mean=no_mean)
        return out

# XZ here refers to the fact that the data is inherently 2d and we want to weight the x and z dimensions differently
class MAE_reg_invalidate_xzweight(MAE_reg):
    def __init__(self, setpoint=0.0, weight=1.0, xz_weight=[1.0,1.0], max=None):
        super(MAE_reg_invalidate_xzweight, self).__init__(setpoint, weight, max)
        self.xz_weight = torch.tensor(xz_weight)
    
    def forward_valid(self, x, valid):
        valid_frac = torch.mean(valid.float())
        if valid_frac == 0:
            out = torch.tensor(0, dtype=torch.float, device=x.device)
        else:
            out = super(MAE_reg_invalidate_xzweight, self).forward(x[valid], no_mean=True)
            if self.xz_weight.device != out.device:
                self.xz_weight = self.xz_weight.to(out.device)
            # get mean of all the dimensions
            out = torch.mean(out * self.xz_weight)
        return out
    
    # Overload the forward function to include a y argument for a subtraction argument MAE(x-y)
    def forward_valid_subtraction(self, x, y, valid):
        # setpoint should be 0.0 for difference MAE
        assert self.setpoint == 0.0, 'Subtraction argument MAE_reg_invalidate_xzweight does not support setpoint other than 0.0'
        valid_frac = torch.mean(valid.float())
        if valid_frac == 0:
            out = torch.tensor(0, dtype=torch.float, device=x.device)
        else:
            z = x[valid] - y[valid]
            all_valid = torch.ones(z.shape[0], dtype=torch.bool, device=z[0].device)
            out = self.forward_valid(z, all_valid)
        return out

# Multivariate Gaussian Negative Log Likelihood loss ( for Maximum Likelihood Estimation)
class MVGaussianNLLLoss(nn.Module):
    def __init__(self, weight, xz_weight, scale=1000, loss_limit=1e1):
        """
        Initializes the MVGaussianNLLLoss module.

        Args:
            weight (float): The weight to multiply the loss by.
            xz_weight (float): The weight to multiply the x and z dimensions of the loss by.
            scale (float, optional): The scaling factor for computing NLL in different units (e.g kN instead of N)
                                     to improve numerical accuracy. Defaults to 1000.
            loss_limit (float, optional): The maximum value for the loss to avoid numerical issues. Defaults to 1e2.
        """
        self.weight = weight
        self.xz_weight = torch.tensor(xz_weight)
        self.scale = scale
        self.loss_limit = loss_limit
    
    def forward(self, mean, covar, target, no_mean=False):
        if self.xz_weight.device != mean.device:
            self.xz_weight = self.xz_weight.to(mean.device)
        F_cent = (target - mean)* self.xz_weight/self.scale # row vector
        F_cent = torch.unsqueeze(F_cent, dim=1)
        F_cent_t = torch.transpose(F_cent, 1, 2) # column vector
        covar_copy = covar.clone()/self.scale**2 # Make a copy of the covariance matrix and scale it to avoid numerical issues
        # TODO: Possibly enforce that covar is PSD here.... clamp to small value? or compute eigenvalues
        out = 1/2*((F_cent.bmm(covar_copy.inverse())@F_cent_t).squeeze() + torch.logdet(covar_copy))*self.weight
        if torch.any(out > self.loss_limit):
            print('Large value in MVGaussianNLLLoss')
            warnings.warn('Large value in MVGaussianNLLLoss')
            out = torch.clamp(out, max=self.loss_limit)
        if torch.isnan(out).any():
            print('Nan in MVGaussianNLLLoss')
            warnings.warn('!!!!!!!!!!!!!!!!!!!!!!Nan in MVGaussianNLLLoss!!!!!!!!!!!!!!!!!!!!!!')
            # raise Exception('Nan in MVGaussianNLLLoss')
            # Remove the nan values
            out = out[~torch.isnan(out)] # Add back in once I figure out hwat is calling this
        if not no_mean:
            out = torch.mean(out)
        return out
    
class MVGaussianNLLLoss_invalidate(MVGaussianNLLLoss):
    def __init__(self, weight, xz_weight, scale=1000, loss_limit=1e1):
        super(MVGaussianNLLLoss_invalidate, self).__init__(weight, xz_weight, scale, loss_limit)
    
    def forward_valid(self, mean, covar, target, valid, no_mean=False):
        valid_frac = torch.mean(valid.float())
        if valid_frac == 0:
            out = torch.tensor(0, dtype=torch.float, device=mean.device)
        else:
            out = super(MVGaussianNLLLoss_invalidate, self).forward(mean[valid], covar[valid], target[valid], no_mean=no_mean)
        return out
        


# Could use torchmetrics library, but it seems less flexible without the reduction='none' option
class CuttingForceLoss(nn.Module):
    # TODO: Make loss configurable here with params
    def __init__(self, physics_infused, add_end2end, add_uncertainty, normalize_fn, inverse_normalize_fn, FEE_bounds, metadata_FEE_param_names, unknown_FEE_params, residual_FEE_params, unknown_FEE_params_logvars, loss_type, loss_weights, pred_len):
        super(CuttingForceLoss, self).__init__()
        self.physics_infused = physics_infused
        self.add_end2end = add_end2end
        self.add_uncertainty = add_uncertainty
        self.normalize = normalize_fn
        self.inverse_normalize = inverse_normalize_fn
        self.l1_loss = nn.L1Loss(reduction='none')
        self.loss_type = loss_type
        self.pred_len = pred_len
        self.FEE_losses = {}
        # FEE_bounds should be FEERegBounds here

        
        # Mean Absolute Error loss
        # Add main MAE loss component for the cutting force
        weight = loss_weights['F_mag_mae_loss']
        xz_weight = loss_weights['Fxz_mae_loss']
        self.FEE_losses['F_loss_mae'] = MAE_reg_invalidate_xzweight(weight=weight, xz_weight=xz_weight)
        # Mean Squared Error loss
        weight = loss_weights['F_mag_mse_loss']
        xz_weight = loss_weights['Fxz_mse_loss']
        self.FEE_losses['F_loss_mse'] = MSE_reg_invalidate_xzweight(weight=weight, xz_weight=xz_weight)
        # Negative Log Likelihood loss (Maximum Likelihood Estimation)
        weight = loss_weights['F_mag_nll_loss']
        xz_weight = loss_weights['Fxz_nll_loss']
        self.FEE_losses['F_loss_nll'] = MVGaussianNLLLoss_invalidate(weight=weight, xz_weight=xz_weight)
        if self.loss_type not in ['mae', 'mse', 'nll', 'mae-nll']:
            raise Exception('Invalid loss type: ' + self.loss_type)

        # Build regularization terms for FEE
        if self.physics_infused:
            self.FEE_bounds_un = FEE_bounds
            self.metadata_FEE_param_names = metadata_FEE_param_names
            self.unknown_FEE_params = unknown_FEE_params
            self.residual_FEE_params = residual_FEE_params
            self.unknown_FEE_params_logvars = unknown_FEE_params_logvars
            # These are the parameters for which we want to invalidate the MSE Loss if their bounds are voilated
            # This is because if these bounds are violated then that means that we are approaching a singularity of the FEE model
            # and this singularity will break gradient descent.
            unk_param = self.unknown_FEE_params.copy()
            unk_param.append('angsum') # Add angsum to the list of params to invalidate if it is violated
            self.invalidate_mse_params = list(set(unk_param).intersection(set(['angsum', 'beta', 'rho'])))
            # TODO: Consider adding "d_gre_0" to this list to not penalize any errors in the 
            #       predicted force when the blade is not in the soil.
            # Get the normalized bounds for the FEE params
            # We want to use the normalized bounds for regularization to figure out
            # the weights fore each regularization term
            self.FEE_bounds_n = {}
            for param in self.FEE_bounds_un.keys():
                p_un_min = self.FEE_bounds_un[param][0]
                p_un_max = self.FEE_bounds_un[param][1]
                # Can't have a tensor with None
                if p_un_min != None:
                    # TODO: Figure out how to make this work for gaussian normalization too. This will break if gaussian normalization is used
                    p_n_min = self.normalize.apply_range_normalization_by_key(p_un_min, param)
                else:
                    p_n_min = None
                if p_un_max != None:
                    p_n_max = self.normalize.apply_range_normalization_by_key(p_un_max, param)
                else:
                    p_n_max = None
                self.FEE_bounds_n[param] = [p_n_min, p_n_max]

            def get_range_reg_weight(param):
                if param in self.invalidate_mse_params:
                    weight = loss_weights['fee_param_range_reg_invalidate']
                else:
                    weight = loss_weights['fee_param_range_reg']
                return weight
            for param in self.unknown_FEE_params:
                range_reg_weight = get_range_reg_weight(param)
                self.FEE_losses[param] = ReLU_bound(self.FEE_bounds_n[param][0], self.FEE_bounds_n[param][1], weight=range_reg_weight)
                # If we are estimating residual parameters we want to add regularization for d as well
                if param in self.residual_FEE_params:
                    param = param + '_res'
                    range_reg_weight = get_range_reg_weight(param)
                    self.FEE_losses[param] = ReLU_bound(self.FEE_bounds_n[param][0], self.FEE_bounds_n[param][1], weight=range_reg_weight)
                    # Optionally add mse or mae loss to keep residual small
                    if param + '_mse_reg' in loss_weights:
                        setpoint_un = 0.0
                        setpoint_n = self.normalize.apply_range_normalization_by_key(setpoint_un, param)
                        weight = loss_weights[param + '_mse_reg']
                        self.FEE_losses[param+'_mse'] = MSE_reg(setpoint=setpoint_n, weight=weight)
                    elif param + '_mae_reg' in loss_weights:
                        setpoint_un = 0.0
                        setpoint_n = self.normalize.apply_range_normalization_by_key(setpoint_un, param)
                        weight = loss_weights[param + '_mae_reg']
                        self.FEE_losses[param+'_mae'] = MAE_reg(setpoint=setpoint_n, weight=weight)
            
            for param in self.unknown_FEE_params_logvars:
                param = param + '_logvar'
                range_reg_weight = loss_weights['fee_param_logvar_range_reg']
                self.FEE_losses[param] = ReLU_bound(self.FEE_bounds_n[param][0], self.FEE_bounds_n[param][1], weight=range_reg_weight)
            # Add regularization for delta being smaller and phi
            if 'phi' in self.unknown_FEE_params or 'delta' in self.unknown_FEE_params:
                param = 'delta_leq_phi'
                range_reg_weight = get_range_reg_weight(param)
                # phi - delta >= 0
                self.FEE_losses[param] = ReLU_bound(self.FEE_bounds_n[param][0], self.FEE_bounds_n[param][1], weight=range_reg_weight)

            # Also add loss for angsum
            # TODO: make angsum computed as part of output so we don't have to do it here
            self.angsum_keys = ['delta', 'rho', 'phi', 'beta']
            param = 'angsum'
            range_reg_weight = get_range_reg_weight(param)
            self.FEE_losses[param] = ReLU_bound(self.FEE_bounds_n[param][0], self.FEE_bounds_n[param][1], weight=range_reg_weight)

            # Add loss for beta based on minimizing N_gamma
            # TODO: This should actually be based on having the derivative of N_gamma wrt beta be zero
            # Not just N_gamma being small. 
            # Not actually using this loss, but keeping around for use as a metric
            param = 'N_gamma_beta'
            weight = loss_weights['N_gamma_beta_mae_reg']
            setpoint_un = 0.0
            setpoint_n = self.normalize.apply_range_normalization_by_key(setpoint_un, param)
            self.FEE_losses[param + '_mae'] = MAE_reg(setpoint=setpoint_n, weight=weight)

            # Add loss for dN_gamma_beta
            param = 'dN_gamma_beta'
            weight = loss_weights['dN_gamma_beta_mae_reg']
            setpoint_un = 0.0
            setpoint_n = self.normalize.apply_range_normalization_by_key(setpoint_un, param)
            max_n = 1.0 # Should correspond to the limits of the derivative of N_gamma wrt beta
            self.FEE_losses[param + '_mae'] = MAE_reg(setpoint=setpoint_n, weight=weight, max=max_n)

            # Add loss for FEE contributions to the covariance matrix
            param = 'Sigma_F_fee_contrib'
            weight = loss_weights['Sigma_F_fee_contrib_mae_reg']
            xz_weight = loss_weights['Sigma_F_fee_contribxz_mae_reg']
            self.FEE_losses[param + '_mae'] = MAE_reg_invalidate_xzweight(weight=weight, xz_weight=xz_weight)
            self.J_keys = self.metadata_FEE_param_names.copy()
            del self.J_keys[self.J_keys.index('s_q')]
            unknown_FEE_params_logvars_copy = unknown_FEE_params_logvars.copy()
            self.sig_contrib_inds = []
            for key in self.J_keys:
                if key in unknown_FEE_params_logvars_copy:
                    self.sig_contrib_inds.append(self.J_keys.index(key))
            assert len(self.sig_contrib_inds) != 0, 'No unknown FEE params found in J_keys'

            if self.add_end2end:
                # Add loss for end2end
                param = 'end2end'
                weight = loss_weights['end2end_mae_reg']
                setpoint_un = 0.0
                setpoint_n = self.normalize.apply_gaussian_normalization_by_key(setpoint_un, param)
                xz_weight = loss_weights['end2endxz_mae_reg']
                self.FEE_losses[param + '_mae'] = MAE_reg_invalidate_xzweight(setpoint=setpoint_n, weight=weight, xz_weight=xz_weight)

    def forward(self, out, target):
        loss_key = 'cuttingForce'
        # Perform the normalization/inverse normalization as needed
        out_n, out_un = get_norm_unnorm(out, self.normalize, self.inverse_normalize)
        # Expand and flatten the predictions and FEE params so we can compute the loss like the pred_len samples are combined into a large batch size
        valid_pred_len = target['metadata']['valid_pred_len']
        out_n = self.expand_and_flatten(out_n, valid_pred_len)
        out_un = self.expand_and_flatten(out_un, valid_pred_len)

        # Use pred_len target measurements from the end of the sequence.
        target_force = target[loss_key][:,-self.pred_len:]
        truth = {loss_key: target_force, 'metadata': target['metadata']}
        truth_n, truth_un = get_norm_unnorm(truth, self.normalize, self.inverse_normalize)
                
        # # Exclude keys that are not used by the loss function from the metadata
        # mkeys_1 = set(mkeys).intersection(set(self.metadata_FEE_param_names))
        # logvar_keys = set([key for key in mkeys if 'logvar' in key])
        # misc_keys = set([key for key in mkeys if key in ['normalized', 'metadata_processed']])
        # mkeys = list(mkeys_1.union(logvar_keys).union(misc_keys))
        # WARNING: The metadata in truth_n and truth_un is only expanded and flattened for the parmeters in metadata_keys_to_expand
        #          however, the other parameters are still in the metadata. So if you need to access them you will need to add them 
        #          to the metadata_keys_to_expand
        mkeys = self.unknown_FEE_params.copy()
        truth_n = self.expand_and_flatten(truth_n, valid_pred_len, metadata_keys_to_expand=mkeys)
        truth_un = self.expand_and_flatten(truth_un, valid_pred_len, metadata_keys_to_expand=mkeys)

        valid = torch.ones(out_n[loss_key].shape[0], dtype=torch.bool, device=out_n[loss_key].device)
        reg_loss_sum = 0
        if self.physics_infused:
            # Compute the regularization loss for each FEE param
            # TODO: May not need metadata_FEE_param_names if we know that the order of the unkown_FEE_params is the same as the partial FEE params
            reg_loss = {}
            for param in out_n['metadata'].keys():
                if 'logvar' in param:
                    unk_logvar_params = [p+'_logvar' for p in self.unknown_FEE_params_logvars]
                    if param not in unk_logvar_params:
                        # logvar_nn and logvar_null are not used in the loss right now
                        # warnings.warn('Skipping unknown logvar param in loss: ' + param)
                        continue
                elif param not in self.unknown_FEE_params and '_res' not in param:
                    # Should just be normalization state
                    if param != 'normalized':
                        warnings.warn('Skipping unknown param in loss: ' + param)
                    continue
                reg_loss_fn =  self.FEE_losses[param]
                rl, v = reg_loss_fn.forward(out_n['metadata'][param])
                if param in self.invalidate_mse_params:
                    valid = torch.logical_and(valid, v)
                # Log the un-weighted loss to help debugging. (still normalized though)
                reg_loss['FEE/reg/'+param] = rl/reg_loss_fn.weight
                if 'logvar' in param:
                    continue # Don't add the logvar loss to the total loss for now. debugging
                reg_loss_sum += rl
                if param == 'd':
                    # define d_un for the invalidation of the force loss later
                    d_un = out_un['metadata'][param]
                # Add in residual mae or mse regularization if desired
                elif '_res' in param:
                    mse_loss_name = param+'_mse'
                    mae_loss_name = param+'_mae'
                    if mse_loss_name in self.FEE_losses:
                        reg_loss_fn =  self.FEE_losses[mse_loss_name]
                        rl = reg_loss_fn.forward(out_n['metadata'][param])
                        # Log the un-weighted loss to help debugging. (still normalized though)
                        reg_loss['FEE/reg/'+mse_loss_name] = rl/reg_loss_fn.weight
                        reg_loss_sum += rl 
                    elif mae_loss_name in self.FEE_losses:
                        reg_loss_fn =  self.FEE_losses[mae_loss_name]
                        rl = reg_loss_fn.forward(out_n['metadata'][param])
                        # Log the un-weighted loss to help debugging. (still normalized though)
                        reg_loss['FEE/reg/'+mae_loss_name] = rl/reg_loss_fn.weight
                        reg_loss_sum += rl

            # if d_un is undefined then use the truth d but throw a warning
            if 'd' not in self.unknown_FEE_params:
                d_un = truth_un['metadata']['d']
                # Should be ok as we in this case we assume knowledge of d and want to not penalize the model for when the blade
                # is not in the soil. Throw a warning just in case
                warnings.warn('d is not an unknown parameter, but is being used for regularization.')
            # For end2end regularization we want to invalidate the residual force regularization loss if d is less than a threshold,
            # but only invalidate the FEE force if d is less than 0
            d_un_truth = truth_un['metadata']['d']
            
            # Want d to be regularized to be within the specified range [None, .6ish]
            # However we want to invalidate the residual Force regularization loss if d is less than 0
            # as this indicates the blade is not in the soil and therefore the FEE is invalid
            # so we allow for the residual force to be large in this case to make up for the FEE being invalid.
            # So don't include 'd_gre_0' in the list of params to invalidate the residual force loss as the 
            # FEE force in this case will be 0 and we want the residula force to compensate without having a
            # regularization penalty for it.
            param = 'd_gre_0'
            d_valid = d_un > 0
            if param in self.invalidate_mse_params:
                valid = torch.logical_and(valid, d_valid)
            
            # TODO: have FEE model return this value instead of computing it here. that would be cleaner
            # Add regularization for delta being smaller and phi
            if 'phi' in self.unknown_FEE_params or 'delta' in self.unknown_FEE_params:
                param = 'delta_leq_phi'
                reg_loss_fn =  self.FEE_losses[param]
                rl, v = reg_loss_fn.forward(out_n[param])
                if param in self.invalidate_mse_params:
                    valid = torch.logical_and(valid, v)
                reg_loss['FEE/reg/'+param] = rl/reg_loss_fn.weight
                # reg_loss_sum += rl # Disable delta_leq_phi as we set delta to .5 in sim... so this is violated for low rd for true values

            # Add the angsum regularization loss
            if len(set(self.angsum_keys)-set(self.unknown_FEE_params)) == len(self.angsum_keys):
                raise Exception('Shouldn\'t add angsum regularization if all params are from pseudo-ground truth')
            # Normalize the sum before regularization
            param = 'angsum'
            reg_loss_fn =  self.FEE_losses[param]
            rl, v = reg_loss_fn.forward(out_n[param])
            if param in self.invalidate_mse_params:
                    valid = torch.logical_and(valid, v)
            reg_loss['FEE/reg/'+param] = rl/reg_loss_fn.weight
            reg_loss_sum += rl

            # # Add the N_gamma_beta regularization loss
            # param = 'N_gamma_beta'
            # reg_loss_fn =  self.FEE_losses[param+'_mae']
            # rl = reg_loss_fn.forward(out_n[param])
            # reg_loss['FEE/reg/'+param] = rl/reg_loss_fn.weight
            # # reg_loss_sum += rl # Disable for now to use dN_gamma_beta instead

            # Add the dN_gamma_beta regularization loss
            param = 'dN_gamma_beta'
            reg_loss_fn =  self.FEE_losses[param+'_mae']
            rl = reg_loss_fn.forward(out_n[param])
            reg_loss['FEE/reg/'+param] = rl/reg_loss_fn.weight
            reg_loss_sum += rl # Comment to disable

            if self.add_end2end:
                # Add the end2end regularization loss
                param = 'end2end'
                reg_loss_fn =  self.FEE_losses[param+'_mae']
                # Only apply regularization when d is valid, i.e. blade in soil
                # However, for high RD the simulation is buggy and the blade barely penetrates the soil but the resulting
                # forces are still very large. So we want to allow the end2end to compensate without penalty even though d is technically valid
                # So compute another valid mask for when d is greater than a threshold
                end2end_d_thresh = 0.05
                d_end2end_valid = d_un_truth > end2end_d_thresh
                # When blade isn't in the soil we don't want to penalize the model for the end2end force being large
                rl = reg_loss_fn.forward_valid(out_n[param], d_end2end_valid)
                reg_loss['FEE/reg/'+param] = rl/reg_loss_fn.weight
                reg_loss_sum += rl

            valid_fee = torch.logical_and(valid, d_valid)
            if self.add_end2end:
                # If we do have end2end then we want the end2end force to account for the entire force when the blade is not in the soil
                # Therefore we want to compute the MAE loss for the end2end force when d is invalid and when the FEE params are invalid
                invalid = ~valid_fee
            else:
                # If we don't have end2end then we don't want to penalize the model when the blade is above the soil
                # because this indicates that we are not able to estimate FEE parameters at this point.
                # i.e. even if we knew the correct soil parameters we wouldn't be able to generate the correct force because d<=0
                invalid = ~valid
            
            metrics = self.compute_metrics(out_un, truth_un, valid_fee)
            
            valid_frac = torch.mean(valid.float())
            metrics['FEE/valid_frac'] = valid_frac
            d_valid_frac = torch.mean(d_valid.float())
            metrics['FEE/d_valid_frac'] = d_valid_frac

            # Add the FEE contributions to the covariance matrix regularization loss
            if self.add_uncertainty:
                param = 'Sigma_F_fee_contrib'
                reg_loss_fn =  self.FEE_losses[param+'_mae']
                sig_contrib = out_n[param][:,self.sig_contrib_inds].to(valid_fee.device)
                sig_contrib_mean = torch.mean(sig_contrib, dim=1, keepdim=True).expand(-1, sig_contrib.shape[1],-1,-1)
                # TODO: Possibly modify this to not penalize when any of the sig_contrib are 0 because J[param] is 0
                rl = reg_loss_fn.forward_valid_subtraction(sig_contrib, sig_contrib_mean , valid_fee)
                reg_loss['FEE/reg/'+param] = rl/reg_loss_fn.weight
                # reg_loss_sum += rl # Disabling for tuning uncertainty
            
            # ADD the regularization loss and mse loss to the metrics for logging
            metrics.update(reg_loss)
            
        else: # Not physics infused
            valid_fee = valid
            invalid = ~valid
        
        invalid_frac = torch.mean(invalid.float())
        metrics['FEE/invalid_frac'] = invalid_frac
        valid_fee_frac = torch.mean(valid_fee.float())
        metrics['FEE/valid_fee_frac'] = valid_fee_frac

        
        # Compute the loss for the cutting force
        if self.loss_type == 'nll': # ONly compute nll loss if we have the covariance matrix
            param = 'F_loss' + '_' + self.loss_type
            F_loss_fn = self.FEE_losses[param]
            # When d is invalid the FEE is invalid and most of the Jacobians will therefore be 0, but not all of them.
            # This means that computing the loss then encourage the non-zero parameters to be large to compensate for the
            # other Jacobians being invalidated. We do want to penalize the model for having a large force error though
            # to encourage the parameter estimates to become valid again. Therefore we add a secondary MAE loss for when d is invalid.
            F_loss_nll = F_loss_fn.forward_valid(out_un[loss_key], out_un['cuttingForce_covar'], truth_un[loss_key], valid_fee)
            metrics['FEE/weighted_F_nll'] = F_loss_nll/F_loss_fn.weight
            # if torch.isnan(F_loss_nll):
            #     print('NLL Loss is NaN')
            #     print('out_un[loss_key]: ' + str(out_un[loss_key]))
            #     print('out_un[\'cuttingForce_covar\']: ' + str(out_un['cuttingForce_covar']))
            #     print('truth_un[loss_key]: ' + str(truth_un[loss_key]))
            #     print('valid: ' + str(valid))
        elif self.loss_type == 'mae-nll':
            # This loss is a combination of the MAE and NLL loss where the mae loss is used to improve the force prediction and is always valid
            # And the NLL loss is only to regularize the fee uncertainties when the model is valid
            F_loss_fn = self.FEE_losses['F_loss_nll']
            # The FEE cutting force prediction is used for the mean here instead of the total force so that
            # the system can capture the uncertainty in the FEE parameters accurately without affecting the estimation
            # of the parameters themselves.
            # also using the covariance matrix for the FEE cutting force prediction not the total. Not sure this 
            # matters given we arent using end2end uncertainty
            # Should maybe detatch valid here?
            # Debugging using full force for unc estimation...
            # F_loss_nll = F_loss_fn.forward_valid(out_un['cuttingForce_FEE'].detach(), out_un['cuttingForce_FEE_covar'], truth_un[loss_key], valid_fee)
            F_loss_nll = F_loss_fn.forward_valid(out_un['cuttingForce'].detach(), out_un['cuttingForce_FEE_covar'], truth_un[loss_key], valid_fee) 
            metrics['FEE/weighted_F_nll'] = F_loss_nll/F_loss_fn.weight
            # Technically we are calling this a regularization loss as it shouldn't affect the force prediction
            reg_loss_sum += F_loss_nll

        # Compute the other losses for logging purposes even if they aren't used for backprop
        F_loss_fn = self.FEE_losses['F_loss_mae']
        F_loss_mae = F_loss_fn.forward_valid_subtraction(out_n[loss_key], truth_n[loss_key], valid_fee)
        metrics['FEE/weighted_F_mae'] = F_loss_mae/F_loss_fn.weight
        # Only look at the end2end force when the FEE model is invalid
        F_loss_mae_invalid = F_loss_fn.forward_valid_subtraction(out_n[loss_key] - out_n['cuttingForce_FEE'], truth_n[loss_key], invalid)
        metrics['FEE/weighted_F_mae_invalid'] = F_loss_mae_invalid/F_loss_fn.weight

        F_loss_fn = self.FEE_losses['F_loss_mse']
        F_loss_mse = F_loss_fn.forward_valid_subtraction(out_n[loss_key], truth_n[loss_key], valid_fee)
        metrics['FEE/weighted_F_mse'] = F_loss_mse/F_loss_fn.weight
        # Only look at the end2end force when the FEE model is invalid
        F_loss_mse_invalid = F_loss_fn.forward_valid_subtraction(out_n[loss_key] - out_n['cuttingForce_FEE'], truth_n[loss_key], invalid)
        metrics['FEE/weighted_F_mse_invalid'] = F_loss_mse_invalid/F_loss_fn.weight
        
        # Return loss and metrics separately. Loss is what should be used for backprop
        # Need to combine valid and invalid losses to get the total loss, but
        # must be careful to average them properly. The losses are averaged over the valid_fee
        # and invalid samples respectively. In most cases this will cover 100% of the samples,
        # but when using the NLL loss and no end2end force we will have some samples that are neither
        # because the blade is above the soil. If we average over all samples in the batch, but some samples
        # are not included in the loss then the loss will be smaller than it should be. Therefore we need to
        # compute the fraction of samples that are valid_fee and invalid and weight the losses accordingly.
        # If total_loss_valid_frac = 1 then we can just add the losses together weighted by their fractions, but if it is less than 1
        # then we need to divide the sum by the fraction to get the average loss over all samples.
        total_loss_valid_frac = valid_fee_frac + invalid_frac
        if self.loss_type == 'nll':
            F_loss = (F_loss_nll*valid_fee_frac + F_loss_mae_invalid*invalid_frac)/total_loss_valid_frac
        elif self.loss_type == 'mae-nll':
            # Noe that if end2end is disabled then this mae_full loss will not include points where d<0
            # This isn't necessarily desirable, but shouldn't have a big impact
            F_loss = (F_loss_mae*valid_fee_frac + F_loss_mae_invalid*invalid_frac)/total_loss_valid_frac
        elif self.loss_type == 'mae':
            F_loss = (F_loss_mae*valid_fee_frac + F_loss_mae_invalid*invalid_frac)/total_loss_valid_frac
        elif self.loss_type == 'mse':
            F_loss = (F_loss_mse*valid_fee_frac + F_loss_mse_invalid*invalid_frac)/total_loss_valid_frac
        loss = F_loss + reg_loss_sum
        metrics['FEE/F_loss'] = F_loss
        metrics['FEE/reg_loss'] = reg_loss_sum
        metrics['FEE/Total_loss'] = loss
        return loss, metrics
    
    def compute_metrics(self, pred, truth, valid_fee):
        metrics = {}
        loss_key = 'cuttingForce'
        loss_N = self.l1_loss(pred[loss_key], truth[loss_key])
        # TODO: Add some variance metrics
        loss_Nx = loss_N[:,0]
        loss_Nz = loss_N[:,1]
        # Compute the magnitude and direction of the force error
        # TODO: Probably need to have the std computed across the entire batch....
        loss_N_mag = torch.sqrt(loss_Nx**2 + loss_Nz**2)
        loss_N_mag_percent_std, loss_N_mag_percent_mean = torch.std_mean(loss_N_mag / torch.sqrt(truth[loss_key][:,0]**2 + truth[loss_key][:,1]**2)*100.0)
        loss_N_mag_std, loss_N_mag_mean = torch.std_mean(torch.sqrt(loss_Nx**2 + loss_Nz**2))
        loss_N_dir_std, loss_N_dir_mean = torch.std_mean(torch.atan2(loss_Nz, loss_Nx))
        loss_Nx_std, loss_Nx_mean = torch.std_mean(loss_Nx)
        loss_Nz_std, loss_Nz_mean = torch.std_mean(loss_Nz)
        if self.add_end2end:
            loss_end2endx_std, loss_end2endx_mean = torch.std_mean(torch.abs(pred['end2end'][:,0]))
            loss_end2endz_std, loss_end2endz_mean = torch.std_mean(torch.abs(pred['end2end'][:,1]))
            # TODO: consider adding end2end mag and maybe percent of total force?
        
        # Add metrics for the FEE parameters and uncertainty estimates, but don't add as loss to the network
        for param in self.unknown_FEE_params:
            metric_name = 'FEE/'+param+'_MAE'
            param_abs_error = torch.abs(truth['metadata'][param][valid_fee] - pred['metadata'][param][valid_fee])
            metrics[metric_name] = torch.mean(param_abs_error)
            if param in self.unknown_FEE_params_logvars:
                param_unc = param + '_logvar'
                metric_name = 'FEE/'+param+'_std_MAE'
                # Target truth std is actually the param_abs_error
                metrics[metric_name] = torch.mean(torch.abs(param_abs_error - torch.sqrt(pred['metadata'][param_unc][valid_fee].exp())))

        # metrics =  {'loss_N_mag_std': loss_N_mag_std, 'loss_N_mag_mean': loss_N_mag_mean,
        #     'loss_N_dir_std': loss_N_dir_std, 'loss_N_dir_mean': loss_N_dir_mean,
        #     'loss_Nx_std': loss_Nx_std, 'loss_Nx_mean': loss_Nx_mean,
        #     'loss_Nz_std': loss_Nz_std, 'loss_Nz_mean': loss_Nz_mean,
        #     'loss_N_mag_percent_std': loss_N_mag_percent_std, 'loss_N_mag_percent_mean': loss_N_mag_percent_mean}

        metrics.update({'N_mag_mean': loss_N_mag_mean,
            'N_dir_mean': loss_N_dir_mean,
            'Nx_mean': loss_Nx_mean,
            'Nz_mean': loss_Nz_mean,
            'N_mag_percent_mean': loss_N_mag_percent_mean})
        if self.add_end2end:
            metrics.update({'end2endx_mean': loss_end2endx_mean,
                'end2endz_mean': loss_end2endz_mean})
        
        return metrics
    
    def expand_and_flatten(self, Dict, valid_pred_len, metadata_keys_to_expand=None):
        keys = list(Dict.keys())
        if 'metadata' in keys:
            del keys[keys.index('metadata')]
            if metadata_keys_to_expand is None:
                mkeys = Dict['metadata'].keys()
            else:
                mkeys = metadata_keys_to_expand
            Dict['metadata'].update(expand_and_flatten(Dict['metadata'], self.pred_len, valid_pred_len=valid_pred_len, keys=mkeys))
        Dict.update(expand_and_flatten(Dict, self.pred_len, valid_pred_len=valid_pred_len, keys=keys))
        return Dict


if __name__ == "__main__":
    config = {
        'd_model': 128,
        'num_heads': 8,
        'num_layers': 4,
        'dim_feedforward': 512,
        'dropout': 0.1,
        'pos_encoding': 'fixed',
        'activation': 'gelu',
        'normalization_layer': 'LayerNorm',
        'freeze': False,
        'feat_keys': ['position', 'velocity', 'action'],
        'feat_dim': 9,
        'sample_len': 60,
        't_reduction': 1
    }
    dznet = DozerSoilPropEstNet(config['feat_keys'], config['feat_dim'], config['sample_len'],
                        config['t_reduction'], config['d_model'], config['num_heads'],
                        config['num_layers'], config['dim_feedforward'],
                        dropout=config['dropout'], pos_encoding=config['pos_encoding'],
                        activation=config['activation'], norm=config['normalization_layer'],
                        freeze=config['freeze'])