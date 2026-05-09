from sklearn.datasets import fetch_openml

mnist = fetch_openml('mnist_784', as_frame=False)

X, y = mnist.data, mnist.target
print(X, X.shape)
print(y, y.shape)

import matplotlib.pyplot as plt
plt.style.use("dark_background")
def plot_digit(image_data):
  image = image_data.reshape(28, 28)
  plt.imshow(image, cmap="binary")
  plt.axis("off")
  plt.show( )

some_digit = X[0]
plot_digit(some_digit)
print(y[0])