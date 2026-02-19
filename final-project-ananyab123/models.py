import torch.nn as nn
import torch.nn.functional as F
import torch

def save_model(path: str, model):
    """
    Save model to a file
    Input:
        path: path to save model to
        model: Pytorch model to save
    """
    torch.save({
        'model_state_dict': model.state_dict(),
    }, path)

def load_model(path: str, model):
    """
    Load model from file

    Note: you still need to provide a model (with the same architecture as the saved model))

    Input:
        path: path to load model from
        model: Pytorch model to load
    Output:
        model: Pytorch model loaded from file
    """
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

class ValueNetwork(nn.Module):
    def __init__(self, input_size):
      super(ValueNetwork, self).__init__()

      # TODO: What should the output size of a Value function be?
      output_size = 1  

      # TODO: Add more layers, non-linear activation functions, etc.
      self.fc1 = nn.Linear(input_size, 144)  
      self.act1 = nn.ReLU()

      self.fc2 = nn.Linear(144, 72)
      self.act2 = nn.ReLU()

      self.drop = nn.Dropout(0.15)          

      self.fc3 = nn.Linear(72, 24)
      self.act3 = nn.ReLU()

      self.out = nn.Linear(24, output_size)

    def forward(self, x):
      """
      Run forward pass of network

      Input:
        x: input to network
      Output:
        output of network
      """
      # TODO: Update as more layers are added
      x = self.fc1(x)
      x = self.act1(x)
      x = self.fc2(x)
      x = self.act2(x)
      x = self.drop(x)

      x = self.fc3(x)
      x = self.act3(x)

      x = self.out(x)
      return torch.tanh(x)