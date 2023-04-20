import torch
import torch.nn as nn

# TODO: Replace this model with our real model
class DozerSoilPropEstNet(nn.Module):

    # TODO: Add model configuration parameters
    def __init__(self):
        # this is the place where you instantiate all your modules
        # you can later access them using the same names you've given them in
        # here
        super(DozerSoilPropEstNet, self).__init__()
        self.encoder = nn.Sequential(nn.Linear(28 * 28, 64), nn.ReLU(), nn.Linear(64, 3))
        self.decoder = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 28 * 28))

    def forward(self, input):
        z = self.encoder(input)
        x_hat = self.decoder(z)

        return x_hat