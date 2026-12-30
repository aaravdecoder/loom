import numpy as np

class Optimizer():
  def __init__(self, learning_rate=0.01):
    self.learning_rate = learning_rate
    self.steps = 0

class SGD(Optimizer):
  def __init__(self, learning_rate):
    super().__init__(learning_rate)

  def step(self, network):
    for dense in network:
      dense.parameters["weights"] -= self.learning_rate * dense.gradients["weights"]
      dense.parameters["bias"] -= self.learning_rate * dense.gradients["bias"]
        
    self.steps += 1

class SGDM(Optimizer):
  def __init__(self, learning_rate):
    super().__init__(learning_rate)
    self.velocity_network = []

  def step(self, network, momentum=0.9):
    if self.steps == 0:
      for dense in network:
        self.velocity_network.append({"weights": np.zeros_like(dense.parameters["weights"]), "bias": np.zeros_like(dense.parameters["bias"])})
      
    for dense, velocity_dense in zip(network, self.velocity_network):
      velocity_dense["weights"] = (velocity_dense["weights"] * momentum) + dense.gradients["weights"]
      velocity_dense["bias"] = (velocity_dense["bias"] * momentum) + dense.gradients["bias"]

      dense.parameters["weights"] -= (self.learning_rate * velocity_dense["weights"])
      dense.parameters["bias"] -= (self.learning_rate * velocity_dense["bias"])
        
    self.steps += 1

class Adam(Optimizer):
  def __init__(self, learning_rate, momentum_decay=0.9, scale_decay=0.999):
    super().__init__(learning_rate)
    self.momentum_decay = momentum_decay
    self.scale_decay = scale_decay
    self.epsilon = 0.00000001

    self.m_est = []
    self.v_est = []

  def step(self, network):
    if self.steps == 0:
      for dense in network:
        self.m_est.append({"weights": np.zeros_like(dense.parameters["weights"]), "bias": np.zeros_like(dense.parameters["bias"])})
        self.v_est.append({"weights": np.zeros_like(dense.parameters["weights"]), "bias": np.zeros_like(dense.parameters["bias"])})

    self.steps += 1
    for dense, m_dense, v_dense in zip(network, self.m_est, self.v_est):
      for parameter in ("weights", "bias"):
        m_dense[parameter] = m_dense[parameter] * self.momentum_decay + (1 - self.momentum_decay) * dense.gradients[parameter]
        v_dense[parameter] = v_dense[parameter] * self.scale_decay + (1 - self.scale_decay) * (dense.gradients[parameter] ** 2)
        m_hat = m_dense[parameter] / (1 - self.momentum_decay ** self.steps)
        v_hat = v_dense[parameter] / (1 - self.scale_decay ** self.steps)
        step = self.learning_rate * m_hat / ((v_hat ** 0.5) + self.epsilon)

        dense.parameters[parameter] -= step

class RMSProp(Optimizer):
  def __init__(self, learning_rate=0.01, decay=0.9):
    super().__init__(learning_rate)
    self.decay = decay
    self.epsilon = 0.00000001

    self.cache = []

  def step(self, network):
    if self.steps == 0:
      for dense in network:
        self.cache.append({"weights": np.zeros_like(dense.parameters["weights"]), "bias": np.zeros_like(dense.parameters["bias"])})

    for dense, cache_dense in zip(network, self.cache):
      for parameter in ["weights", "bias"]:
        cache_dense[parameter] = (self.decay * cache_dense[parameter]) + ((1 - self.decay) * (dense.gradients[parameter] ** 2))
        dense.parameters[parameter] -= (self.learning_rate / ((cache_dense[parameter] ** 0.5) + self.epsilon)) * dense.gradients[parameter]

    self.steps += 1

  class AdaGrad(Optimizer):
    def __init__(self, learning_rate=0.01):
      super().__init__(learning_rate)

    def step(self, network):
      pass