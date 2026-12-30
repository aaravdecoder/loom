import numpy as np

class Sequential():
  def __init__(self, network=None):
    self.network = []
    
    if network is not None:
      for dense in network:
        self.add(dense)
          
  def _build_layer(self, dense, previous_size): # currently only works for dense (linear) layers
    current_size = dense.neurons
    
    dense.parameters["weights"] = np.random.uniform(-0.5, 0.5, size=(current_size, previous_size))
    dense.parameters["bias"] = np.zeros((1, current_size))
    
    dense.gradients["weights"] = np.zeros_like(dense.parameters["weights"])
    dense.gradients["bias"] = np.zeros_like(dense.parameters["bias"])
    
  def add(self, layer):
    if len(self.network) > 0:
      previous_size = self.network[-1].neurons
      self._build_layer(layer, previous_size)
      self.network.append(layer)

  def forward(self, inputs):
    pass

  def backward(self):
    pass