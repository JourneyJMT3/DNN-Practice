import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # No GUI; draw to files only

np.random.seed(0) # To make the random information fixed, for increasing tracibility


class Dense:
  def __init__(self, in_feature, out_feature):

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

    return dout @ self.W.T
  

class Tanh:
  def forward(self, x):
    self.tanh = np.tanh(x)
    return self.tanh

  def backward (self, dout):
    return dout * (1 - (self.tanh)**2)


class MLP:
  def __init__(self, MLP_dim):
    self.layers = []
    for i in range(len(MLP_dim)-1):
        self.layers.append(Dense(MLP_dim[i], MLP_dim[i+1]))
        if i != len(MLP_dim)-2:
            self.layers.append(Tanh())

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

  
def forward_kinematics(theta1_s, theta2_s, L1, L2):
  Xs = L1 * np.cos(theta1_s) + L2 * np.cos(theta1_s + theta2_s)
  Ys = L1 * np.sin(theta1_s) + L2 * np.sin(theta1_s + theta2_s)
  return Xs, Ys


def mse(pred, target):   # mean square error
  '''Right now, the mse function alone does not convert logits to the pred angles, 
  unlike the softmax that converts the logits into prediction probability in Ex1!
  In this case, network outputs themselves can directly be the predicted angles.
  This makes the outputs, to be capable of being any real numbers; range output = [-inf, inf]. 
  We cannot use Tanh and ReLU either, since their ranges are limited.'''

  # xp, yp = pred[:,0], pred[:,1]
  # xt, yt = target[:,0], target[:,1]

  M = len(pred)
  # loss = (xp-xt)**2 + (yp-yt)**2 / M
  loss = ((pred-target)**2).mean() * 2   # Since .mean() will divide by (2M), but we wanna divide by N !!!
  dpreds = 2*(pred-target) / M   # d(loss)/d(p_i)
  return loss, dpreds


def grad_check(model, small_sample_inputs, small_sample_label, loss_fn):
  # Check the model before training
  small_sample_logits = model.forward(small_sample_inputs)
  loss, dpreds, *_ = loss_fn(small_sample_logits, small_sample_label)   # *_ means zero or more!
  model.backward(dpreds)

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
            small_sample_logits = model.forward(small_sample_inputs)
            loss, dpreds = loss_fn(small_sample_logits, small_sample_label)
            loss_plus = loss

            l.W[rand_i][rand_j] -= 2*eps   # Wij = Wij_original - eps = (Wij + eps) - 2 * eps
            small_sample_logits = model.forward(small_sample_inputs)
            loss, dpreds = loss_fn(small_sample_logits, small_sample_label)
            loss_minus = loss

            l.W[rand_i][rand_j] += eps   # Retrive to the original value

            numerical_grad_W = (loss_plus - loss_minus)/(2*eps)   # d(logits)/dW

            # ===== for b =======

            l.b[rand_j] += eps
            small_sample_logits = model.forward(small_sample_inputs)
            loss, dpreds = loss_fn(small_sample_logits, small_sample_label)
            loss_plus = loss

            l.b[rand_j] -= 2*eps
            small_sample_logits = model.forward(small_sample_inputs)
            loss, dpreds = loss_fn(small_sample_logits, small_sample_label)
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


def main():
  L1, L2 = 1.0, 0.7
  N = 5000
  theta1_s = np.linspace(start = -np.pi, stop = np.pi, num = N, endpoint = False)
  theta2_s = np.linspace(start = -np.pi, stop = np.pi, num = N)
  idxs1 = np.random.permutation(len(theta1_s))
  idxs2 = np.random.permutation(len(theta2_s))
  theta1_s = theta1_s[idxs1]
  theta2_s = theta2_s[idxs2]

  Xs, Ys = forward_kinematics(theta1_s, theta2_s, L1, L2)

  data = np.c_[Xs, Ys, theta1_s, theta2_s]

  train_data = data[0:N*70//100]
  val_data = data[N*70//100:N*85//100]
  test_data = data[N*85//100:N]

  train_inputs = train_data[:, [0, 1]]
  val_inputs = val_data[:, [0, 1]]
  test_inputs = test_data[:, [0, 1]]

  train_targets = train_data[:, [2, 3]]
  val_targets = val_data[:, [2, 3]]
  test_targets = test_data[:, [2, 3]]

  # === Plot Positions of End-Effector ===
  plt.figure()
  train_Xs = train_inputs[:, 0]  
  train_Ys = train_inputs[:, 1]
  plt.scatter(train_Xs, train_Ys, color="red", label="training_set", s=2, alpha = 0.5)

  plt.legend()
  plt.axis("equal")
  plt.savefig("EE_positions.png", dpi = 150)

  K = 2   # Inputs; X, Y and Outputs: theta1, theta2
  layer_sizes = [2, 64, 64, K]
  model = MLP(layer_sizes)

  small_train_inputs = train_inputs[0:15]
  small_train_targets = train_targets[0:15]
  grad_check(model=model, small_sample_inputs=small_train_inputs, small_sample_label=small_train_targets, loss_fn=mse)

  lr = 0.1
  epochs = 150

  '''pred_angles = model.forward(train_inputs)
  pred_pos = forward_kinematics(pred_angles, L1, L2) 

  print("Training MLP (from Scratch / NumPy only) for Robot-Arm Inverse Kinematics \n")
  print("Before Training:")
  print(f"Train Error Position = {mse(pred_pos, train_targets):5.1f}%")
  print(f"Validation Error Position = {mse(pred_pos, val_targets):5.1f}%")

  best_b, best_w = [], []
  train_losses, val_losses, train_accs, val_accs = [], [], [], []

  best_val_loss = float('inf')

  for l in model.layers:
    if hasattr(l, "W"):
      best_w.append(l.W.copy())
      best_b.append(l.b.copy())'''




  '''for epoch in range(epochs):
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
  plt.savefig("Prediction_Boundary.png")'''
  

if __name__ == "__main__":
  main()
