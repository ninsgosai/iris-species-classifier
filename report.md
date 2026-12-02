# A Multilayer Perceptron from Scratch for Iris Classification

## 1. Introduction

The goal of this assignment is to classify three iris species from four flower measurements using a multilayer perceptron implemented with NumPy. The required model has two sigmoid hidden layers and a softmax output. It is trained with mini-batch gradient descent and cross-entropy loss. A finite-difference check confirms the gradients, and a grid of learning rates, activations, and architectures is compared with scikit-learn's `MLPClassifier`.

All numbers below come from `ann_from_scratch.py` with random seed 42.

## 2. Data and preprocessing

Iris contains 150 samples, 4 numeric features, and 3 balanced classes of 50 flowers: setosa, versicolor, and virginica. The features are sepal length, sepal width, petal length, and petal width. The script loads them with `sklearn.datasets.load_iris()`.

The histograms and pair plot show that setosa is already separated by the petal measurements. Versicolor and virginica overlap. The Pearson correlation supports that reading. Petal length and petal width have correlation 0.96, and sepal length is also strongly related to both petal features (0.87 and 0.82). Sepal width is only weakly related to the other three features. Most of the class signal is therefore concentrated in two highly correlated measurements, which is why a small network is sufficient and why a two-dimensional PCA view is informative.

The stratified split has 105 training, 22 validation, and 23 test samples. A perfect 15% slice of 150 would be 22.5 samples, so the validation and test sizes differ by one. Each training class has 35 flowers. The validation counts are 8, 7, and 7, and the test counts are 7, 8, and 8.

Each feature is standardized with the training mean and population standard deviation:

\[
x' = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}.
\]

After this transform, the training features have mean 0 and standard deviation 1. The same training statistics are applied to the validation and test sets, so those sets are not forced to zero mean. Labels are stored as one-hot columns of length 3.

## 3. Architecture

The required network is \(4 \rightarrow 8 \rightarrow 6 \rightarrow 3\).

| Layer | Weights | Bias | Activation | Output shape |
| --- | --- | --- | --- | --- |
| Hidden 1 | \(8 \times 4\) | \(8 \times 1\) | sigmoid | \(8 \times m\) |
| Hidden 2 | \(6 \times 8\) | \(6 \times 1\) | sigmoid | \(6 \times m\) |
| Output | \(3 \times 6\) | \(3 \times 1\) | softmax | \(3 \times m\) |

Here \(m\) is the number of samples in the current batch. Samples are stored as columns.

This shape matches the problem. Four inputs receive the four measurements, and three softmax outputs represent the three mutually exclusive species. The hidden widths 8 and 6 are large enough to bend the boundary between versicolor and virginica, and small enough for 105 training samples. Sigmoid is smooth and bounded in \((0, 1)\). Its flat tails also explain why this particular run needs most of the 1000-epoch budget.

Hidden weights use Glorot initialization for sigmoid and tanh, and He initialization for ReLU. The softmax layer always uses Glorot initialization. Biases start at zero. These scales keep the initial pre-activations in a useful range.

## 4. Forward propagation

For hidden layer \(l\), with activation \(g\):

\[
Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}, \qquad A^{[l]} = g(Z^{[l]}).
\]

The input \(A^{[0]}\) is the standardized feature matrix. The hidden activation is one of

\[
\sigma(z)=\frac{1}{1+e^{-z}}, \quad
\operatorname{ReLU}(z)=\max(0,z), \quad
\tanh(z).
\]

The implementation of sigmoid uses separate expressions for positive and negative inputs so that the exponential does not overflow. The output layer is a stable softmax. Subtracting the largest logit in each column does not change the result and keeps the exponentials bounded:

\[
\operatorname{softmax}(z)_k
= \frac{\exp(z_k-\max_j z_j)}{\sum_c \exp(z_c-\max_j z_j)}.
\]

Each column of the output sums to 1 and can be read as a class distribution.

## 5. Loss

The training objective is the mean cross-entropy. For an optional L2 penalty \(\lambda\), which is zero in the required run:

\[
\mathcal{L}
= -\frac{1}{m}\sum_{i=1}^{m}\sum_{k=1}^{3}
  y_k^{(i)}\log \hat{y}_k^{(i)}
  + \frac{\lambda}{2m}\sum_l \|W^{[l]}\|_F^2.
\]

The logarithm is protected by a floor of \(10^{-12}\). Biases are not penalized. Setting \(\lambda = 0\) removes the second term. Momentum, described below, changes the update and does not change this loss.

## 6. Backpropagation

Softmax and cross-entropy have a simple combined derivative. With columns as samples,

\[
dZ^{[3]} = \hat{Y} - Y.
\]

The factor \(1/m\) is applied when the parameter gradients are formed, so this matrix matches the averaged loss:

\[
dW^{[3]} = \frac{1}{m} dZ^{[3]} (A^{[2]})^\top + \frac{\lambda}{m} W^{[3]},
\qquad
db^{[3]} = \frac{1}{m}\sum_{i=1}^{m} dZ^{[3]}_{(i)}.
\]

For a hidden layer, the chain rule multiplies by the local derivative \(g'(Z)\):

\[
dA^{[l]} = (W^{[l+1]})^\top dZ^{[l+1]},
\qquad
dZ^{[l]} = dA^{[l]} \odot g'(Z^{[l]}).
\]

The same weight and bias formulas are then used at layers 2 and 1. The resulting shapes are \(dW^{[2]} \in \mathbb{R}^{6\times 8}\) and \(dW^{[1]} \in \mathbb{R}^{8\times 4}\).

A gradient check compares these values with central differences of step \(10^{-5}\) on 8 training samples. For the required sigmoid network the maximum relative error is \(1.35\times 10^{-7}\). With \(\lambda = 0.1\) it is \(3.25\times 10^{-8}\). Tanh and ReLU pass as well. The backward pass therefore implements the derivative of the coded loss.

## 7. Training

Each epoch shuffles the 105 training samples and updates on batches of 16. That gives six full batches and a final batch of 9, so seven updates per epoch. A smaller batch would make the gradient noisier. A full-batch update would take only one step per epoch, and the same learning rate would reduce the loss more slowly in epoch time. Batch size 16 sits between those extremes.

The parameter step is plain gradient descent when the momentum coefficient \(\beta\) is zero:

\[
v \leftarrow \beta v + \nabla\mathcal{L}, \qquad \theta \leftarrow \theta - \eta v.
\]

The required run uses \(\eta = 0.01\) and \(\beta = 0\). The bonus runs set \(\lambda = 0.01\) or \(\beta = 0.9\).

After every epoch the script records the full training loss and the validation accuracy. Early stopping uses a patience of 150 epochs. On 22 validation samples, accuracy moves in steps of about 4.5 percentage points, so it can stay constant while the validation loss is still falling. A tied accuracy with a lower validation loss is therefore treated as an improvement. If neither the accuracy nor that tied loss improves for 150 epochs, training stops and the best checkpoint is restored.

## 8. Results for the required model

The required sigmoid model trains for all 1000 epochs. The best validation checkpoint is the final one.

![Training loss](figures/loss_curve.png)

The training loss falls from 1.242 after epoch 1 to 0.322 at epoch 1000. The curve is smooth and still decreasing at the end, so the probabilities are still becoming sharper even though the predicted labels have mostly settled.

![Training and validation accuracy](figures/accuracy_curves.png)

Accuracy starts near one third, the rate of guessing among three classes. It rises quickly over the first 100 epochs. Validation accuracy then stays near 86.4% (19 of 22) for a long stretch and steps up to 90.9% (20 of 22) late in training. Training accuracy ends at 93.3% (98 of 105). The flat validation line, while the loss continues to fall, is the reason a tied accuracy is allowed to keep the newer checkpoint.

![Test confusion matrix](figures/confusion_matrix.png)

On the test set the model classifies every flower correctly: 7 setosa, 8 versicolor, and 8 virginica. Precision, recall, and F1-score are 1.000 for every class. **Test accuracy is 100% (23 of 23).**

Training accuracy is lower than test accuracy. That does not indicate leakage. The scaler was fit on the training split only, and the test labels were used only for the final report. This test split happens to contain fewer flowers near the versicolor–virginica boundary than the training split does. With only 23 test samples, one mistake would change the accuracy by 4.3 points, so the perfect score should be read as "no mistakes on this split."

![PCA decision boundary](figures/decision_boundary.png)

The first two principal components of the standardized training data explain 72.6% and 23.4% of the variance, 96.0% together. The background is the network's prediction after the PCA plane is mapped back to four dimensions. Setosa occupies a clean region on the left. Versicolor and virginica meet on a narrow boundary, and a few training points lie near or across it. That agrees with the 93.3% training accuracy. The outlined test points fall on the correct side of the boundary.

## 9. Learning rate, activation, depth, and batch size

The full grid is in `comparison_results.csv`. The required architecture, with no L2 penalty and no momentum, gives this slice:

| Learning rate | Activation | Best validation accuracy | Test accuracy | Best epoch | Stopped |
| --- | --- | --- | --- | --- | --- |
| 0.001 | sigmoid | 77.3% | 73.9% | 1000 | 1000 |
| 0.010 | sigmoid | 90.9% | 100% | 1000 | 1000 |
| 0.100 | sigmoid | 90.9% | 100% | 162 | 312 |
| 0.001 | ReLU | 90.9% | 91.3% | 1000 | 1000 |
| 0.010 | ReLU | 95.5% | 100% | 300 | 450 |
| 0.100 | ReLU | 95.5% | 100% | 49 | 199 |
| 0.001 | tanh | 90.9% | 87.0% | 1000 | 1000 |
| 0.010 | tanh | 90.9% | 100% | 407 | 557 |
| 0.100 | tanh | 95.5% | 100% | 35 | 185 |

A learning rate of 0.001 is too small for sigmoid and tanh within 1000 epochs. Their test accuracies are 73.9% and 87.0%. ReLU still reaches 91.3% at that learning rate because positive ReLU units do not saturate. The required learning rate, 0.01, reaches 100% test accuracy for all three activations. A learning rate of 0.1 reaches the same test result much earlier. Early stopping is useful there: the best sigmoid checkpoint is epoch 162, and training then stops at epoch 312 rather than fitting the small validation set for the full budget.

At learning rate 0.01, sigmoid is the slowest activation and is still improving at epoch 1000. ReLU reaches the highest validation accuracy on this architecture, 95.5% (21 of 22), at epoch 300. Tanh is between them, with its best validation epoch at 407. Tanh is zero-centered, so it moves faster than sigmoid, while ReLU keeps a stronger gradient for positive inputs.

Architecture changes are smaller than learning-rate changes. At learning rate 0.01 with sigmoid hidden units, the narrow network \(4 \rightarrow 4 \rightarrow 3\) scores 87.0% on the test set (20 of 23). The required \(4 \rightarrow 8 \rightarrow 6 \rightarrow 3\) network scores 100%. The deeper \(4 \rightarrow 16 \rightarrow 12 \rightarrow 8 \rightarrow 3\) network scores 91.3% (21 of 23) and stops at epoch 460. Extra depth does not help once the classes are already separable. Iris has four features and 105 training rows, so a larger net mainly adds parameters.

The highest validation accuracy in the grid is 95.5%. Several ReLU and tanh runs share it and also score 100% on the test set. The tie-break used by the script, fewer epochs, selects tanh with learning rate 0.1 and hidden layers 16-12-8. Its best validation epoch is 25. That run is the fastest high-scoring configuration. The assignment model remains the sigmoid network at learning rate 0.01, which itself clears the 90% test target.

Batch size was held at 16, as required. Its effect can still be read from the training dynamics. Seven updates per epoch were enough for the loss curve to stay smooth. A much smaller batch would add jitter to the validation curve. A batch of 105 would replace those seven steps with one, so the same learning rate would need more epochs to travel the same distance.

The optional bonuses behave as expected. An L2 penalty of 0.01 still classifies every test sample correctly and still uses 1000 epochs, so mild weight decay neither helps nor hurts this small model. Momentum 0.9 reaches the same validation and test scores by epoch 163 and stops at epoch 313. Momentum is the more useful of the two options when the hidden units are sigmoids.

## 10. Comparison with scikit-learn

`MLPClassifier` was trained on the same standardized split, with hidden sizes (8, 6), sigmoid hidden units, SGD, learning rate 0.01, batch size 16, no L2 penalty, and no momentum. Early stopping used the same validation rule and patience. The library still has its own Glorot uniform initialization and its own shuffle stream, so the two runs are matched in setup and independent in optimization path.

The scikit-learn model reaches 86.4% validation accuracy (19 of 22) and 91.3% test accuracy (21 of 23) after 1000 epochs. The NumPy baseline reaches 90.9% validation accuracy and 100% test accuracy. Both clear 90% on the test set. The difference is two test flowers. On a 23-sample test set that is a small gap, and it is consistent with the different random initialization rather than with a different algorithm. The finite-difference check is the evidence that the NumPy gradients themselves are correct.

## 11. Conclusion

A NumPy multilayer perceptron with architecture 4-8-6-3, sigmoid hidden units, softmax outputs, and cross-entropy loss classifies the held-out Iris flowers with 100% accuracy. The loss decreases smoothly from 1.242 to 0.322, and the confusion matrix is diagonal. Learning rate and activation change the speed of training more than the final accuracy, provided the learning rate is at least 0.01. A smaller sigmoid network falls to 87.0%, while a deeper network does not beat the required one. Momentum shortens training sharply. The matched scikit-learn model also succeeds, with 91.3% test accuracy. The result is reproducible with seed 42 by running `ann_from_scratch.py`.
