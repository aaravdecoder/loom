import numpy as np

class Dense():
  "The Dense class acts as a standard linear layer."

  def __init__(self, neurons=None, activation=None):
    if not isinstance(neurons, int) or neurons <= 0:
      raise ValueError("# of neurons in dense layer must be a positive integer")
      
    self.neurons = neurons
    self.activation = activation
    
    self.parameters = {"weights": None, "bias": None}
    self.gradients = {"weights": None, "bias": None}

  def __call__(self, inputs):
    return np.dot(np.asarray(inputs), self.parameters["weights"]) + self.parameters["bias"]
    
class Input():
  "The Input class acts as the input layer of the network"

  def __init__(self, features):
    if not (isinstance(features, list) and all(isinstance(feature, str) for feature in features)) or not features:
      raise ValueError("Non-empty list of features (as strings) required")
      
    self.features = features