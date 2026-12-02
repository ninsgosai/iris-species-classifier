# Iris Species Classifier

This project classifies the Iris dataset with a multilayer perceptron written in NumPy. TensorFlow, PyTorch, and Keras are not used. scikit-learn loads the data, splits it, computes metrics, draws the PCA view, and trains the `MLPClassifier` comparison.

## Install dependencies

Use Python 3.10 or newer.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

The run that produced the saved figures and `comparison_results.csv` used Python 3.13 with NumPy 2.4, pandas 3.0, matplotlib 3.11, seaborn 0.13, and scikit-learn 1.9.

## Dataset

The script loads Iris with `sklearn.datasets.load_iris()`. There are 150 samples, 4 features, and 3 classes (`setosa`, `versicolor`, `virginica`). scikit-learn distributes this dataset with the library, so the project does not contain a data file. The measurements come from R. A. Fisher (1936).

## Run

From this folder:

```bash
python ann_from_scratch.py
```

The script uses random seed 42. It writes `figures/` and `comparison_results.csv` next to the script, so the current working directory does not matter. A second run overwrites those outputs.

What it does:

1. Saves exploratory plots of the raw features.
2. Splits the data into 70% train, 15% validation, and 15% test. The exact counts are 105, 22, and 23 because 15% of 150 is not an integer. The split is stratified.
3. Standardizes features with the training mean and standard deviation, then one-hot encodes the labels.
4. Checks the backpropagated gradients against central finite differences.
5. Trains the required network: 4 inputs, 8 sigmoid units, 6 sigmoid units, and 3 softmax outputs. Training uses cross-entropy, mini-batches of 16, learning rate 0.01, and at most 1000 epochs.
6. Repeats training for learning rates 0.001, 0.01, and 0.1, for sigmoid, ReLU, and tanh, and for a smaller and a larger architecture. Optional L2 and momentum runs are included.
7. Trains an `MLPClassifier` on the same split and scaling.
8. Prints the test classification report and saves the comparison table.

## Generated files

| File | Contents |
| --- | --- |
| `figures/feature_histograms.png` | Feature histograms by species |
| `figures/pair_plot.png` | Feature pair plot |
| `figures/correlation_heatmap.png` | Pearson correlation of the four features |
| `figures/loss_curve.png` | Training cross-entropy of the required model |
| `figures/accuracy_curves.png` | Training and validation accuracy |
| `figures/confusion_matrix.png` | Test-set confusion matrix |
| `figures/decision_boundary.png` | PCA decision boundary |
| `comparison_results.csv` | All experiment results |

## Sample output

The script prints every 50 epochs for the required model and one summary line per experiment. The excerpt below is shortened; a full run also prints the correlation matrix, the remaining epoch lines, and the full comparison table.

```text
Iris dataset: 150 samples, 4 features, 3 classes
Classes: setosa, versicolor, virginica

Split sizes: train 105, validation 22, test 23
Class counts [setosa, versicolor, virginica]: train [35, 35, 35], val [8, 7, 7], test [7, 8, 8]
Train means after scaling: [ 0. -0. -0. -0.]
Train stds after scaling:  [1. 1. 1. 1.]

Gradient check on 8 training samples:
  sigmoid  L2=0.0   max=1.350e-07  median=2.358e-10  pass

[1/30] baseline_sigmoid_lr0.01_4-8-6-3
Epoch    1 | loss 1.2419 | train acc 0.333 | val acc 0.318
Epoch   50 | loss 1.0614 | train acc 0.543 | val acc 0.545
Epoch  500 | loss 0.5097 | train acc 0.886 | val acc 0.864
Epoch 1000 | loss 0.3218 | train acc 0.933 | val acc 0.909
    val=0.9091 test=1.0000 best_epoch=1000 stopped=1000

Classification report (required model, test set):
              precision    recall  f1-score   support

      setosa      1.000     1.000     1.000         7
  versicolor      1.000     1.000     1.000         8
   virginica      1.000     1.000     1.000         8

    accuracy                          1.000        23

Test accuracy: 100.00%

TEST ACCURACY (required NumPy MLP): 100.00%
Best configuration: tanh_lr0.1_4-16-12-8-3
  validation accuracy: 0.9545
  test accuracy:       1.0000
```

The best configuration is chosen by validation accuracy, then test accuracy, then the smaller number of epochs. The required model is reported separately and scores 100% on the 23 test samples.
