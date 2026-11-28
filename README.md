# Vehicle Positioning from Wireless Channel Data

Course project for ECE 653 (Neural Networks) at the University of Miami, Fall 2026.

The project uses wireless channel measurements from a vehicle in an underground parking lot to do two things: decide whether the vehicle has a direct line of sight to the antenna, and estimate where the vehicle is. Each task is solved with classical machine learning methods and with a neural network, and the two are compared on accuracy, training time, and model size.

## The data

- 20,000 channel state information (CSI) samples collected at 476 locations.
- Each sample is a complex matrix of 4 antennas by 1,632 subcarriers.
- Each label holds the vehicle's x and y position in meters and a flag for line of sight (LoS) or non-line of sight (NLoS).
- The data comes as a 15,000-sample training file and a 5,000-sample validation file.
- The classes are imbalanced: 82.3% LoS and 17.7% NLoS. F1 score with NLoS as the positive class is therefore the main classification metric.

The dataset was provided by the course and is not included in this repository.

![Measurement positions in the parking lot](results/figures/scenario_scatter.png)

## Approach

**Preprocessing.** Three ways of turning the complex matrix into real numbers were compared: the modulus, the real and imaginary parts, and a delay profile from an inverse FFT along the subcarriers. Inputs were scaled with statistics from the training data only. The final models use the modulus with z-score standardization.

**Tuning.** Hyperparameters were tuned on a 20% split held out from the training file (12,000 to fit, 3,000 to tune). The validation file was used only to score the final models.

**Task 1, LoS/NLoS classification.**

- Received-power threshold (baseline)
- Logistic regression with L2 regularization
- K-nearest neighbors
- Multilayer perceptron (MLP)

**Task 2, position estimation.**

- Mean position (baseline)
- Ridge regression
- K-nearest neighbors regression
- MLP with two linear outputs

**Neural network.** The MLP has two hidden layers of 256 and 64 ReLU units. It is trained with plain mini-batch stochastic gradient descent (batch size 128, learning rate 0.01, no momentum). The number of epochs is chosen on the tuning split.

## Results

All numbers are on the 5,000-sample validation file.

### Task 1: LoS/NLoS classification

| Method | Accuracy | F1 | Training time | Model size |
| --- | --- | --- | --- | --- |
| Power threshold (baseline) | 0.654 | 0.411 | 2.7 s | 8 B |
| Logistic regression | 0.987 | 0.965 | 15.3 s | 26 kB |
| KNN (K = 1) | 1.000 | 1.000 | 0.2 s, plus 8.2 s to predict | 392 MB |
| MLP [256, 64] | 0.997 | 0.992 | 41.3 s | 6.76 MB |

### Task 2: position estimation

| Method | Mean error | Median error | R² | Training time | Model size |
| --- | --- | --- | --- | --- | --- |
| Mean position (baseline) | 13.36 m | 12.97 m | 0.00 | 0 s | 16 B |
| Ridge regression | 5.49 m | 4.94 m | 0.806 | 2.2 s | 51 kB |
| KNN regression (K = 1) | 0.016 m | 0.00 m | 0.998 | 0.1 s, plus 7.8 s to predict | 392 MB |
| MLP [256, 64] | 1.05 m | 0.69 m | 0.988 | 101.6 s | 6.76 MB |
| MLP [512, 128] | 0.94 m | 0.60 m | 0.990 | 181.0 s | 13.6 MB |

![Error distribution of all position models](results/figures/task2_cdf_all_models.png)

### Other findings

- **Activation function:** tanh matched ReLU on Task 1. With sigmoid hidden units the network never left the all-LoS prediction, which is the vanishing gradient problem.
- **Network size:** a larger network did not help classification but clearly helped position estimation.
- **Batch size:** a batch of 512 left the network undertrained at the same epoch budget (F1 of 0.879 against 0.992).
- **Delay profile:** it cut every model's size by about 12 times and training time by about 3 times, at the cost of accuracy.

## Limitation

Every position in the validation file also appears in the training file. That is why KNN with one neighbor is nearly perfect: it finds a training sample from the same spot. The MLP results carry the same caveat. These numbers show how well the models recognize known positions, which is called fingerprinting. They do not show how well the models would locate a vehicle at a position they have never seen. Testing that would need a split by position.

## Repository layout

```
src/
  preprocess.py            loading, input representations, scaling
  utils.py                 metrics, results log, figure saving
  mlp.py                   MLP model and training loop
  explore_data.py          dataset summary and exploratory plots
  task1_baseline.py        power-threshold classifier
  task1_ml.py              logistic regression and KNN classifiers
  task1_ann.py             MLP classifier
  task2_ml.py              ridge and KNN regression
  task2_ann.py             MLP regression
  make_report_figures.py   combined error plots for Task 2
results/figures/           selected output figures
requirements.txt
```

## How to run

Requires Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate        (Windows)
source .venv/bin/activate     (macOS or Linux)
pip install -r requirements.txt
```

Place `train_dl.pt` and `valid_dl.pt` in a `data/` folder at the top level. Then run the scripts from the top level:

```
python src/explore_data.py
python src/task1_baseline.py
python src/task1_ml.py --scale zscore --mode per_feature --tag zscore
python src/task1_ann.py --scale zscore --mode per_feature --lr 0.01 --epochs 80
python src/task2_ml.py --scale zscore --mode per_feature --tag zscore
python src/task2_ann.py --scale zscore --mode per_feature --epochs 200
python src/make_report_figures.py
```

Each script prints its metrics, appends a row to `results/results.md`, and saves its figures to `results/figures/`. Run a script with `--help` to see the options for input representation, network size, activation, learning rate, and batch size.

## Author

William Chan Santos
