import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # No GUI; draw to files only

np.random.seed(0) # To make the random information fixed, for increasing tracibility


# Definition of Dense Layer
class Dense:
  def __init__(self, in_feature, out_feature):
    # Each layer must be defined by number of its input and output features
    # Xavier's Initialization
    # To prevent Explosion or Vanishing
    '''
    He's Initialization: Using ReLu
    
    Proved by... 
    Var(A + B) = Var(A) + Var(B); A and B are independent, 
    Var(AB) = E(A^2) * Var(B); A and B are independent, and Mean(B) = 0, 
    E(ReLu(A)^2) ~ 1/2*Var(A), and E(A^2) = Var(A); A is symmetric around 0.

    Assumed that E(W) = 0, b = zeros, and W's are independent of each other and of X,
    and X is symmetric around 0.

    We want E(inputs^2) = E(outputs^2)...
    E(Z^2) = E(ReLu(Σ_in_[WX+b])^2) ~ 1/2 * Var(Σ_in_[WX+b]) 
    E(Z^2) = 1/2 * Σ_in_[X^2] * Var(W) = 1/2 * fan_in * E(X^2) * Var(W)   
    Therefore, Var(W) = 2/fan_in ### 
    
    ======================
    LeCun init: Using Tanh

    From Taylor's Expansion, tanh(x) ≈ tanh(0) + sech^2(0)*(x-0) = x.
    E(Tanh(X)^2) ~ Var(X)

    Assumed that E(W) = 0, b = zeros, and W's are independent of each other and of X,
    with small X; mean(X) = 0

    We want E(inputs^2) = E(outputs^2)...
    E(Z^2) = E(Tanh(Σ_in_[WX+b])^2) ~ Var(Σ_in_[WX+b]) 
    E(Z^2) = Σ_in_[X^2] * Var(W) = fan_in * E(X^2) * Var(W)   
    Therefore, Var(W) = 1/fan_in ### 

    ======================
    Xavier Initialization: Using Tanh, but with another Backward requirement
    - Gradient shouldn't grow or shrink as they flow backward! -

    In Backward, dZ = dout @ W^T, so dZ_i = Σ_out_[dout_j * w_ji]
    dX = dZ * (1-tanh^2(z)) ~ dZ; for small z
    We want E(dout^2) = E(dX^2)...
    E(dout^2) = E((dZ)^2) = E((Σ_out_[dout_j * w_ji])^2) ~ Var(Σ_out_[dout_j * w_ji]) 
    E(dout^2) = Σ_out_[dout_j^2] * Var(W) = fan_out * E(dout^2) * Var(W)
    So, Var(W) = 1/fan_out

    However, in Forward, Var(W) = 1/fan_in.

    Therefore, by using Harmonic Average...
    Var_total = 2/(1/Var_forward + 1/Var_backward) = 2/(fan_in + fan_out) ###

    {Note: Geometric mean would be another possible compromise, but not standard.}
    {Don't use Arithmetic mean, to prevent one extreme from dominating.}
    '''


    self.W = np.random.randn(in_feature, out_feature)   # Create random set of numbers with mean = 0, var = 1
    self.W = self.W * np.sqrt(2/(in_feature + out_feature))   # Xavier's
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

class Tanh:
  def forward(self, x):
    self.tanh = np.tanh(x)
    return self.tanh

  def backward (self, dout):
    return dout * (1 - (self.tanh)**2)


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
  def __init__(self, MLP_dim):
    self.layers = []
    for i in range(len(MLP_dim)-1):
        self.layers.append(Dense(MLP_dim[i], MLP_dim[i+1]))
        if i != len(MLP_dim)-2:
            self.layers.append(Tanh())
    
    '''self.layers = [
      Dense(in_features, hidden1),
      Tanh(),
      Dense(hidden1, hidden2),
      Tanh(),
      Dense(hidden2, out_features),
    ]'''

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


def grad_check(model, small_sample_coor, small_sample_label):
  # Check the model before training
  small_sample_logits = model.forward(small_sample_coor)
  loss, dlogits, prob = softmax_cross_entropy(small_sample_logits, small_sample_label)
  model.backward(dlogits)

  all_ok = True

  for l in model.layers:
    if hasattr(l, "W"):
        max1, max2 = l.W.shape
        eps = 1e-5
        for _ in range(5):
            rand_i = np.random.randint(0, max1)
            rand_j = np.random.randint(0, max2)

            check_dW = l.dW[rand_i][rand_j]
            check_db = l.db[rand_j]

            # ===== for W =======

            l.W[rand_i][rand_j] += eps   # Increase W[rand_i][rand_j] a bit
            small_sample_logits = model.forward(small_sample_coor)
            loss, dlogits, prob = softmax_cross_entropy(small_sample_logits, small_sample_label)
            loss_plus = loss

            l.W[rand_i][rand_j] -= 2*eps   # Wij = Wij_original - eps = (Wij + eps) - 2 * eps
            small_sample_logits = model.forward(small_sample_coor)
            loss, dlogits, prob = softmax_cross_entropy(small_sample_logits, small_sample_label)
            loss_minus = loss

            l.W[rand_i][rand_j] += eps   # Retrive to the original value

            numerical_grad_W = (loss_plus - loss_minus)/(2*eps)

            # ===== for b =======

            l.b[rand_j] += eps
            small_sample_logits = model.forward(small_sample_coor)
            loss, dlogits, prob = softmax_cross_entropy(small_sample_logits, small_sample_label)
            loss_plus = loss

            l.b[rand_j] -= 2*eps
            small_sample_logits = model.forward(small_sample_coor)
            loss, dlogits, prob = softmax_cross_entropy(small_sample_logits, small_sample_label)
            loss_minus = loss

            l.b[rand_j] += eps

            numerical_grad_b = (loss_plus - loss_minus)/(2*eps)

            print(f"Real Gradient Check for W, and b: {check_dW:.2e}, and {check_db:.2e}")
            print(f"Numerical Gradient Check for W, and b: {numerical_grad_W}, and {numerical_grad_b}")

            rel_err_W = abs(numerical_grad_W - check_dW) / max(abs(numerical_grad_W), abs(check_dW), 1e-8)
            rel_err_b = abs(numerical_grad_b - check_db) / max(abs(numerical_grad_b), abs(check_db), 1e-8)
            print(f"For W & b, rel_err = {rel_err_W:.2e}, and {rel_err_b:.2e}")

            # Pass of Failed
            # np.isclose(a,b,...) means "|a − b| ≤ atol + rtol · |b|"
            if not (np.isclose(check_dW, numerical_grad_W, rtol=1e-6, atol=1e-09, equal_nan=False) and np.isclose(check_db, numerical_grad_b, rtol=1e-6, atol=1e-09, equal_nan=False)):
              all_ok = False

    if all_ok:
      print("This model passes!")
    else:
      print("This model is failed!")


def xy_plot(X, Ys, X_name, Y_name, Graph_name, filename):   # for learning curve
  plt.figure()
  labels = ["Training", "Validation"]
  for i in range(len(Ys)):
    plt.plot(X, Ys[i], label = labels[i])
  plt.xlabel(X_name)
  plt.ylabel(Y_name)
  plt.title(Graph_name)
  plt.legend()
  plt.savefig(filename)
  plt.close()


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
    plt.scatter(x_coor,y_coor,color=colors[k], s=8)
  plt.axis("equal")
  plt.savefig("rings.png", dpi = 150)

  layer_sizes = [2, 32, 32, K]
  model = MLP(layer_sizes)   # in_feature is x & y coordinates

  grad_check(model=model, small_sample_coor=coor[0:15], small_sample_label=label[0:15])

  lr = 0.1
  epochs = 150

  # Shuffling!   # Stratified split
  for k in range(K):
    # Note: "//" is integer (floor) division.
    idx = np.random.permutation(N) + k * N
    coor[k * N: (k+1) * N] = coor[idx]   # Shuffle Coordinates
    label[k * N: (k+1) * N] = label[idx]   # label_shuffled = label_old, the same!
  # You don't need to shuffle 'label' because label = [0, 0, ..., 0, 1, 1, ..., 1, 2, 2, ..., 2, 3, 3, ..., 3]

  n_train = int(N * 70 / 100)
  n_val = int(N * 15 / 100)
  n_test = int(N * 15 / 100)

  train_index = [j for k in range(K) for j in range(k * N, k * N + n_train)]
  val_index = [j for k in range(K) for j in range(k * N + n_train, k * N + n_train + n_val)]
  test_index = [j for k in range(K) for j in range(k * N + n_train + n_val, (k+1) * N)]

  # Split data for training, validating, and testing
  coor_train, label_train = coor[train_index], label[train_index]
  coor_val, label_val = coor[val_index], label[val_index]
  coor_test, label_test = coor[test_index], label[test_index]

  # === Plot of train, val, test sets ===
  plt.figure()
  x_coor = coor_train[:, 0]   # [x[0] for x in K_coor]
  y_coor = coor_train[:, 1]   # [y[1] for y in K_coor]
  plt.scatter(x_coor, y_coor, color=colors[0], label="training_set", s=8)
  x_coor = coor_val[:, 0]   # [x[0] for x in K_coor]
  y_coor = coor_val[:, 1]   # [y[1] for y in K_coor]
  plt.scatter(x_coor, y_coor, color=colors[1], label="validation_set", s=8)
  x_coor = coor_test[:, 0]   # [x[0] for x in K_coor]
  y_coor = coor_test[:, 1]   # [y[1] for y in K_coor]
  plt.scatter(x_coor, y_coor, color=colors[2], label="testing_set", s=8)

  plt.legend()
  plt.axis("equal")
  plt.savefig("3set_rings.png", dpi = 150)


  print("Training MLP (from Scratch / NumPy only) for Ring Classifier\n")
  print("Before Training:")
  print(f"Train Accuracy = {accuracy(model, coor_train, label_train):5.1f}%")
  print(f"Test Accuracy = {accuracy(model, coor_val, label_val):5.1f}%")

  best_b, best_w = [], []
  train_losses, val_losses, train_accs, val_accs = [], [], [], []

  best_val_loss = float('inf')
  for l in model.layers:
    if hasattr(l, "W"):
      best_w.append(l.W)
      best_b.append(l.b)

  for epoch in range(epochs):
    reordered_idx = np.random.permutation(len(coor_train))
    coor_train, label_train = coor_train[reordered_idx], label_train[reordered_idx]

    for start in range(0, len(coor_train), 32):   # 4 * 210 / 32 ~ 26.25
      mini_batch_coor, mini_batch_label = coor_train[start : start+32], label_train[start : start+32]

      logits = model.forward(mini_batch_coor)
      loss, dlogits, prob = softmax_cross_entropy(logits, mini_batch_label)
      model.backward(dlogits)
      model.update(lr)

    train_acc = accuracy(model, coor_train, label_train)
    logits = model.forward(coor_train)
    train_loss, dl, prob = softmax_cross_entropy(logits, label_train)

    val_acc = accuracy(model, coor_val, label_val)
    logits = model.forward(coor_val)
    val_loss, dl, prob = softmax_cross_entropy(logits, label_val)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    if epoch % 10 == 0:
      print(f"Train Loss = {train_loss:5.4f}")
      print(f"Train Accuracy after {epoch} epochs = {train_acc:5.1f}%")

      print(f"Validation Loss = {val_loss:5.4f}")
      print(f"Validation Accuracy after {epoch} epochs = {val_acc:5.1f}%")

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_b, best_w = [], []
      for l in model.layers:
        if hasattr(l, "W"):
            best_w.append(l.W.copy())
            best_b.append(l.b.copy())

  # ===== Learning Curve Plot =======
  xy_plot(range(epochs), [train_losses, val_losses], "Epochs", "Loss", "Graph of Epochs vs. Loss", "Loss_Graph.png")
  xy_plot(range(epochs), [train_accs, val_accs], "Epochs", "Accuracy (%)", "Graph of Epochs vs. Accuracy", "Accuracy_Graph.png")

      
  print("==========")
  print(f"Final Train Accuracy = {accuracy(model, coor_train, label_train):5.1f}%")
  print(f"Final Test Accuracy = {accuracy(model, coor_test, label_test):5.1f}%")


  model1 = MLP(layer_sizes)
  i = 0
  for l in model1.layers:
      if hasattr(l, "W"):
        l.W = best_w[i].copy()
        l.b = best_b[i].copy()
        i += 1
  logits = model1.forward(coor_val)
  best_val_loss1, dl, prob = softmax_cross_entropy(logits, label_val)
  print(f"Best Validation Loss = {best_val_loss1:.6f} (must be = {best_val_loss:.6f})")
  print(f"Best Test Accuracy = {accuracy(model1, coor_test, label_test):5.1f}%")

  # ===== Prediction Boundary Plot =======
  x = np.linspace(-5, 5, num=300)
  y = np.linspace(-5, 5, num=300)
  xx, yy = np.meshgrid(x, y)
  all_coor = np.c_[xx.ravel(), yy.ravel()]
  preds = model1.forward(all_coor).argmax(axis = 1)   # Prediction of 300 x 300 points
  preds = preds.reshape(300, 300)

  plt.figure()

  plt.contourf(xx, yy, preds, alpha = 0.3, levels = np.arange(K+1) - 0.5, colors = colors)   # alpha = transparency, levels ~ the limit range to set contour lines

  for k in range(K):
    K_coor_test = coor_test[k * n_test : (k+1) * n_test]
    x_coor_test = K_coor_test[:, 0] 
    y_coor_test = K_coor_test[:, 1] 
    plt.scatter(x_coor_test, y_coor_test, color=colors[k], s=8)
    
  plt.axis("equal")
  plt.savefig("Prediction_Boundary.png")

if __name__ == "__main__":
  main()