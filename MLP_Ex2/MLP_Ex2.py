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


def main():
  # TODO: Decoding part (changing (cos, sin) to angle) of "fix2" is noot finished yet!!!
  strategy = "fix1"   # or "naive", or "fix2", or "both"
  # The filename of saved pictures must be change manually, accordingly to the strategy selected!

  # Prediction for fix1: theta2 will be mostly more than 0, so the mean of theta2 = 0.0 is fixed! 
  # However, the problem of theta1 hasn't been fixed yet. When, theta1 ~ pi or -pi, the model will return 0.0 value.
  
  # Prediction for fix2: Predicting sine and cosine values itself make the near same vectors, when theta1 near pi, have the near answer.
  # (-1.0, 0.001) and  (-1.0, -0.001) are predicted as (cos, sin) = (-1.0, 0.0), unlike the naive one that predicts theta = (pi + (-pi))/2 = 0.
  # However, the problem of non unique solution is not fixed! i.e., averaging (cos α, sin α) and (cos α, -sin α) = (cos α, 0); fully stretched or fully folded for arctan2.
   
  # Prediction for both (fixes): Both problems are fixed!!!!

  L1, L2 = 1.0, 0.7
  N = 5000

  theta1_s = np.linspace(start = -np.pi, stop = np.pi, num = N, endpoint = False)

  if strategy == "naive" or strategy == "fix2":
    theta2_s = np.linspace(start = -np.pi, stop = np.pi, num = N)

  if strategy == "fix1" or strategy == "both":
    theta2_s = np.linspace(start = 0, stop = np.pi, num = N)

  idxs1 = np.random.permutation(len(theta1_s))
  idxs2 = np.random.permutation(len(theta2_s))
  theta1_s = theta1_s[idxs1]
  theta2_s = theta2_s[idxs2]

  Xs, Ys = forward_kinematics(theta1_s, theta2_s, L1, L2)

  data = np.c_[Xs, Ys, theta1_s, theta2_s]

  if strategy == "fix2" or strategy == "both":
    data = np.c_[Xs, Ys, np.cos(theta1_s), np.sin(theta1_s), np.cos(theta2_s), np.sin(theta2_s)]

  train_data = data[0:N*70//100]
  val_data = data[N*70//100:N*85//100]
  test_data = data[N*85//100:N]

  train_inputs = train_data[:, [0, 1]]
  val_inputs = val_data[:, [0, 1]]
  test_inputs = test_data[:, [0, 1]]

  # train_targets = train_data[:, [2, 3]]
  # val_targets = val_data[:, [2, 3]]
  # test_targets = test_data[:, [2, 3]]

  #   No need of "if strategy == "fix2" or strategy == "both":" since this is fine for all 4 cases!
  train_targets = train_data[:, 2:]   # "2:" means everything from column 2
  val_targets = val_data[:, 2:]
  test_targets = test_data[:, 2:]

  # === Plot Positions of End-Effector ===
  plt.figure()
  train_Xs = train_inputs[:, 0]  
  train_Ys = train_inputs[:, 1]
  plt.scatter(train_Xs, train_Ys, color="red", label="training_set", s=2, alpha = 0.5)

  plt.legend()
  plt.axis("equal")
  plt.savefig("EE_positions.png", dpi = 150)

  K = 2   # (Inputs; X, Y and) Outputs: theta1, theta2
  if strategy == "fix2" or strategy == "both":
    K = 4   # (Inputs; X, Y and) Outputs: cos(theta1), sin(theta1), cos(theta2), sin(theta2)
  layer_sizes = [2, 64, 64, K]
  model = MLP(layer_sizes)

  small_train_inputs = train_inputs[0:15]
  small_train_targets = train_targets[0:15]
  grad_check(model=model, small_sample_inputs=small_train_inputs, small_sample_label=small_train_targets, loss_fn=mse)

  lr = 0.1
  epochs = 150

  train_pred_angles = model.forward(train_inputs)
  val_pred_angles = model.forward(val_inputs)

  train_pred_Xs, train_pred_Ys = forward_kinematics(train_pred_angles[:,0], train_pred_angles[:,1], L1, L2)
  val_pred_Xs, val_pred_Ys = forward_kinematics(val_pred_angles[:,0], val_pred_angles[:,1], L1, L2)
  train_ee_errors = np.sqrt((train_pred_Xs-train_inputs[:,0])**2 + (train_pred_Ys-train_inputs[:,1])**2)
  train_ee_error_mean, train_ee_error_med = train_ee_errors.mean(), np.median(train_ee_errors)
  val_ee_errors = np.sqrt((val_pred_Xs-val_inputs[:,0])**2 + (val_pred_Ys-val_inputs[:,1])**2)
  val_ee_error_mean, val_ee_error_med = val_ee_errors.mean(), np.median(val_ee_errors)

  print("Training MLP (from Scratch / NumPy only) for Robot-Arm Inverse Kinematics \n")
  print("Before Training:")
  print(f"Train Position Errors (mean & median) = {train_ee_error_mean:.4f} & {train_ee_error_med:.4f} unit")
  print(f"Validation Position Error (mean & median) = {val_ee_error_mean:.4f} & {val_ee_error_med:.4f} unit")

  best_b, best_w = [], []
  train_loss_history, val_loss_history, train_ee_err_history, val_ee_err_history = [], [], [], []

  best_val_loss = float('inf')

  for l in model.layers:
    if hasattr(l, "W"):
      best_w.append(l.W.copy())
      best_b.append(l.b.copy())

  for epoch in range(epochs):
    reordered_idx = np.random.permutation(len(train_inputs))
    train_inputs, train_targets = train_inputs[reordered_idx], train_targets[reordered_idx]

    for start in range(0, len(train_inputs), 32): 
      mini_batch_coor, mini_batch_label = train_inputs[start : start+32], train_targets[start : start+32]

      pred_angles = model.forward(mini_batch_coor)
      loss, dpreds = mse(pred_angles, mini_batch_label)
      model.backward(dpreds)
      model.update(lr)


    train_pred_angles = model.forward(train_inputs)
    val_pred_angles = model.forward(val_inputs)

    train_loss, _ = mse(train_pred_angles, train_targets)
    val_loss, _ = mse(val_pred_angles, val_targets)

    train_pred_Xs, train_pred_Ys = forward_kinematics(train_pred_angles[:,0], train_pred_angles[:,1], L1, L2)
    val_pred_Xs, val_pred_Ys = forward_kinematics(val_pred_angles[:,0], val_pred_angles[:,1], L1, L2)
    train_ee_errors = np.sqrt((train_pred_Xs-train_inputs[:,0])**2 + (train_pred_Ys-train_inputs[:,1])**2)
    train_ee_error_mean, train_ee_error_med = train_ee_errors.mean(), np.median(train_ee_errors)
    val_ee_errors = np.sqrt((val_pred_Xs-val_inputs[:,0])**2 + (val_pred_Ys-val_inputs[:,1])**2)
    val_ee_error_mean, val_ee_error_med = val_ee_errors.mean(), np.median(val_ee_errors)

    train_loss_history.append(train_loss)
    val_loss_history.append(val_loss)
    train_ee_err_history.append(train_ee_error_mean)
    val_ee_err_history.append(val_ee_error_mean)

    if epoch % 10 == 0:
      print(f"Train Angle Error = {train_loss:5.4f} rad^2")
      print(f"Train Position Error after {epoch} epochs = {train_ee_error_mean:.4f} unit")

      print(f"Validation Angle Error = {val_loss:5.4f} rad^2")
      print(f"Validation Position Error after {epoch} epochs = {val_ee_error_mean:.4f} unit")

    if val_loss < best_val_loss:
      best_val_loss = val_loss
      best_b, best_w = [], []
      for l in model.layers:
        if hasattr(l, "W"):
            best_w.append(l.W.copy())
            best_b.append(l.b.copy())

  # ===== Learning Curve Plot =======
  xy_plot(range(epochs), [train_loss_history, val_loss_history], "Epochs", "Loss", "Graph of Epochs vs. Loss", "Loss_Graph.png")
  xy_plot(range(epochs), [train_ee_err_history, val_ee_err_history], "Epochs", "Position Error (unit)", "Graph of Epochs vs. Position Error", "PosError_Graph.png")

  model1 = MLP(layer_sizes)
  i = 0
  for l in model1.layers:
      if hasattr(l, "W"):
        l.W = best_w[i].copy()
        l.b = best_b[i].copy()
        i += 1

  val_outputs = model1.forward(val_inputs)
  best_val_loss1, _ = mse(val_outputs, val_targets)
  print(f"Best Validation Loss = {best_val_loss1:.6f} (must be = {best_val_loss:.6f})")
  val_pred_Xs, val_pred_Ys = forward_kinematics(val_outputs[:,0], val_outputs[:,1], L1, L2)  
  val_ee_errors = np.sqrt((val_pred_Xs-val_inputs[:,0])**2 + (val_pred_Ys-val_inputs[:,1])**2)
  val_ee_error_mean, val_ee_error_med = val_ee_errors.mean(), np.median(val_ee_errors)
  
  print("==========")
  print(f"Final Validation Position Error (mean, median)= {val_ee_error_mean :.4f}, {val_ee_error_med :.4f} unit")


  train_pred_angles = model1.forward(train_inputs)
  test_pred_angles = model1.forward(test_inputs)


  train_pred_Xs, train_pred_Ys = forward_kinematics(train_pred_angles[:,0], train_pred_angles[:,1], L1, L2)
  test_pred_Xs, test_pred_Ys = forward_kinematics(test_pred_angles[:,0], test_pred_angles[:,1], L1, L2)
  train_ee_errors = np.sqrt((train_pred_Xs-train_inputs[:,0])**2 + (train_pred_Ys-train_inputs[:,1])**2)
  train_ee_error_mean, train_ee_error_med = train_ee_errors.mean(), np.median(train_ee_errors)
  test_ee_errors = np.sqrt((test_pred_Xs-test_inputs[:,0])**2 + (test_pred_Ys-test_inputs[:,1])**2)
  test_ee_error_mean, test_ee_error_med = test_ee_errors.mean(), np.median(test_ee_errors)
  
  print("==========")
  print(f"Final Train Position Error (mean, median)= {train_ee_error_mean :.4f}, {train_ee_error_med :.4f} unit")
  print(f"Final Test Position Error (mean, median) = {test_ee_error_mean :.4f}, {test_ee_error_med :.4f} unit")

  # Prediction: This normal MLP won't work well, since a coordinate (x, y) can have more than 1 possible (theta1, theta2) solutions!
  # Also, theta = theta + 2n*pi; n is any integer.


  # Picking just 200 sample points, comparing the real target and predicted points
  plt.figure()
  for i in range(200): 
    xp, yp, xt, yt = test_pred_Xs[i], test_pred_Ys[i], test_inputs[i, 0], test_inputs[i, 1]
    # Note: Example of test_inputs = [[1, 1], [2, 2], [3, 3]]
    plt.plot([xp, xt], [yp, yt], color = "gray", lw = 0.5, alpha = 0.5)
  plt.scatter(test_inputs[:200, 0], test_inputs[:200, 1], s=8, label="target", color="green")
  plt.scatter(test_pred_Xs[:200], test_pred_Ys[:200], label="predicted/reached", color="red")
  plt.title("EE's Position Errors")
  plt.legend()
  plt.axis("equal")
  plt.savefig("EE_pos_errors.png")
  plt.close()
  # PREDICTION for Naive: I think the reached points' angles are located at the middle (average) of 2 elbows' solutions, but arm is fully stretch (phi, 0).
  # Therefore, the red reached points are mostly located on the edge of the circle; r = L1+L2 = 1.7 units.
  # By symmetric, assumed there are 2 solutions for reaching (x0, y0), which are (phi + beta, alpha), (phi - beta, -alpha).
  
  # Also, when theta1 is pi, another same physical angle is -pi. This will average (by mse) and become zero, leaving the prediction near pi (negative side of x-axis) empty. (Target ~pi, -pi >>> Pred ~0)!

    


if __name__ == "__main__":
  main()
