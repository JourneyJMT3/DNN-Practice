import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # No GUI; draw to files only

np.random.seed(0) # To make the random information fixed, for increasing tracibility


# Definition of Dense Layer
class Dense:
  def __init__(self, in_feature, out_feature):
    # Each layer must be defined by number of its input and output features
    # He's Initialization: S.D. of the initial weight must = sqrt(2/num_of_in)
    # To prevent Explosion or Vanishing
    self.W = np.random.randn(in_feature, out_feature)   # Create random set of numbers with mean = 0, var = 1
    self.W = self.W * np.sqrt(2/in_feature)
    self.b = np.zeros(out_feature)

  def forward(self, x):
    self.x = x
    return x @ self.W + self.b   # Shape: (N-batches, in) @ (in, out) = (N-batches, out)

  def backward (self, dout):
    # Get the value of dout = dL/d(output)
    # We want delta_Wi = dL/dWi = dout * d(output)/dWi = x^T * dout
    # Similarly, delta_bi = dL/dbi = dout * d(output)/dbi = 1 * dout; 1 is a matrix
    self.dW = self.x.T @ dout   # (in, N) @ (N, out) = (in, out)
    self.db = dout.sum(axis=0)   # (N, out) ---> (out)

    # Note: ???.sum(axis=0) means summing in row direction (i.e., summing all elements in each column!)

    # return dL/dx for using in the lower layer
    # Shape of dL/dx: (N-batches, in) = (N, out) @ (in, out)^T
    return dout @ self.W.T


class ReLu:
  # No need __init__ in ReLu, since there is no W or b to be initialized.
  def forward(self, x):
    self.mask = (x > 0)   # A Boolean matrix, of which elements are true when xi > 0
    return x * self.mask
    # Note: "*" is for Element-wise multiplication, while "@" is for Matrix multiplication.

  def backward (self, dout):
    return dout * self.mask


def softmax_cross_entropy(logits, y):
  # logits is (N x K) matrix of raw score; K is number of class.
  # y, with N-shape, is integer class labels, composed of integers 0, 1, 2, ..., K-1.
  N = len(y)
  shifted = logits - logits.max(axis = 1, keepdims = True)
  # logits.max(axis = 1) is 1D N-shape vector, but logits.max(axis = 1, keepdims = True) is 2D (N x 1) array!
  # The dimension is kept, but the shape is changed!

  exp = np.exp(shifted)
  prob = exp / exp.sum(axis = 1, keepdims = True)   # Divide each row by its own sum.
  labelled = np.zeros(logits.shape)

  loss = 0
  for k in range(N):
      labelled[k, y[k]] = 1
      loss += -np.log(prob[k, y[k]] + 1e-12) / N   # Prevent -infinity value

  dlogits = prob - labelled
  dlogits = dlogits / N

  return loss, dlogits, prob


class MLP:
  def __init__(self, in_features, hidden1, hidden2, out_features):
    self.layers = [
      Dense(in_features, hidden1),
      ReLu(),
      Dense(hidden1, hidden2),
      ReLu(),
      Dense(hidden2, out_features),
    ]

  def forward(self, x):
    for l in self.layers:
      x = l.forward(x)
    return x   # output of each layer

  def backward(self, dlogits):
    d = dlogits
    for l in reversed(self.layers):
      d = l.backward(d)   # dout of the deeper layer is used in the lower layer, because of Chain Rule

  def update(self, lr):
    for l in self.layers:
      if hasattr(l, "W"):
        l.W = l.W - lr * l.dW
        l.b = l.b - lr * l.db


# Synthesize the data
def make_rings(points_per_class = 150, num_class = 4):
  N, K = points_per_class, num_class
  coor = np.zeros((N * K, 2))
  label = np.zeros(N * K, dtype = int)   # label each dot in group 0, 1, 2, or 3

  for k in range(K):
    # Create N dots per class
    idx = range(N * k, N * (k+1))
    radius = 1.0 * (k+1) + np.random.randn(N) * 0.15
    angle = np.linspace(start = 0.0, stop = 2 * np.pi, num = N) + np.random.randn(N) * 0.01

    coor[idx] = np.c_[radius * np.sin(angle), radius * np.cos(angle)]
    # np.c_[np.array([1,2,3]), np.array([4,5,6]) ---> array([[1, 4], [2, 5], [3, 6]])

    label[idx] = k

  return coor, label


def accuracy(model, coor, label):
  preds = model.forward(coor).argmax(axis = 1)
  # for example [1, 0, 0, 1, 0]; True = 1, False Prediction = 1 ---> return 0.2
  return (preds == label).mean() * 100


##### Training Loop #####
def main():
  N = int(300)   # If N = 15, underfitting.
  K = int(4)

  coor, label = make_rings(N, K)   # 1200 points in total, 840 points in training.

  colors = ["red", "blue", "green", "orange"]
  for k in range(K):
    K_coor = coor[k * N : (k+1) * N]
    x_coor = K_coor[:, 0]   # [x[0] for x in K_coor]
    y_coor = K_coor[:, 1]   # [y[1] for y in K_coor]
    plt.scatter(x_coor,y_coor,color=colors[k])
  plt.axis("equal")
  plt.savefig("rings.png", dpi = 150)

  model = MLP(in_features = 2, hidden1 = 32, hidden2 = 32, out_features = K)   # in_feature is x & y coordinates
  lr = 0.1
  iterations = 4000

  # Shuffling!   # Stratified split
  for k in range(K):
    # Note: "//" is integer (floor) division.
    idx = np.random.permutation(N) + k * N
    coor[k * N: (k+1) * N] = coor[idx]   # Shuffle Coordinates
    label[k * N: (k+1) * N] = label[idx]   # label_shuffled = label_old, the same!
  # You don't need to shuffle 'label' because label = [0, 0, ..., 0, 1, 1, ..., 1, 2, 2, ..., 2, 3, 3, ..., 3]

  n_train = int(N * 70 / 100)
  n_val = int(N * 15 / 100)
  # n_test = int(N * 15 / 100)

  train_index = [j for k in range(K) for j in range(k * N, k * N + n_train)]
  val_index = [j for k in range(K) for j in range(k * N + n_train, k * N + n_train + n_val)]
  test_index = [j for k in range(K) for j in range(k * N + n_train + n_val, (k+1) * N)]

  # Split data for training and testing
  coor_train, label_train = coor[train_index], label[train_index]
  coor_val, label_val = coor[val_index], label[val_index]
  coor_test, label_test = coor[test_index], label[test_index]

  # === Plot of train, val, test sets ===
  plt.figure()
  x_coor = coor_train[:, 0]   # [x[0] for x in K_coor]
  y_coor = coor_train[:, 1]   # [y[1] for y in K_coor]
  plt.scatter(x_coor, y_coor, color=colors[0], label="training_set")
  x_coor = coor_val[:, 0]   # [x[0] for x in K_coor]
  y_coor = coor_val[:, 1]   # [y[1] for y in K_coor]
  plt.scatter(x_coor, y_coor, color=colors[1], label="validation_set")
  x_coor = coor_test[:, 0]   # [x[0] for x in K_coor]
  y_coor = coor_test[:, 1]   # [y[1] for y in K_coor]
  plt.scatter(x_coor, y_coor, color=colors[2], label="testing_set")

  plt.legend()
  plt.axis("equal")
  plt.savefig("3set_rings.png", dpi = 150)


  print("Training MLP (from Scratch / NumPy only) for Ring Classifier\n")
  print("Before Training:")
  print(f"Train Accuracy = {accuracy(model, coor_train, label_train):5.1f}%")
  print(f"Test Accuracy = {accuracy(model, coor_test, label_test):5.1f}%")

  for it in range(iterations):
    logits = model.forward(coor_train)
    loss, dlogits, prob = softmax_cross_entropy(logits, label_train)
    model.backward(dlogits)
    model.update(lr)

    if it%100 == 0:
      print(f"Train Accuracy after {it} iterations = {accuracy(model, coor_train, label_train):5.1f}%")
      print(f"Test Accuracy after {it} iterations = {accuracy(model, coor_test, label_test):5.1f}%")

  print("==========")
  print(f"Final Train Accuracy = {accuracy(model, coor_train, label_train):5.1f}%")
  print(f"Final Test Accuracy = {accuracy(model, coor_test, label_test):5.1f}%")



if __name__ == "__main__":
  main()