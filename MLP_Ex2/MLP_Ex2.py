import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # No GUI; draw to files only

np.random.seed(0) # To make the random information fixed, for increasing tracibility


def forward_kinematics(theta1_s, theta2_s, L1, L2):
  Xs = L1 * np.cos(theta1_s) + L2 * np.cos(theta1_s + theta2_s)
  Ys = L1 * np.sin(theta1_s) + L2 * np.sin(theta1_s + theta2_s)
  return Xs, Ys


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



if __name__ == "__main__":
  main()
