# California Housing Price Predictor

A deep learning project implemented in a Jupyter Notebook to solve a regression problem: predicting median house values in California districts.

## Project Overview
This repository utilizes the California Housing dataset to train a neural network capable of predicting house prices based on various demographic and geographic features. The model is built using TensorFlow and Keras, incorporating regularization techniques like Dropout, Batch Normalization, and L2 regularization to ensure robust performance.

## Dataset
The project uses the **California Housing dataset** fetched via Scikit-learn.
* **Features**: Includes 8 numerical features such as Median Income, House Age, Average Rooms, Population, and location coordinates (Latitude/Longitude).
* **Data Splitting**: 
    * Training Set: 11,610 samples
    * Validation Set: 3,870 samples
    * Test Set: 5,160 samples
* **Preprocessing**: All features are standardized using `StandardScaler` to ensure they follow a normal distribution, improving model convergence.

## Model Architecture
The model is a Sequential neural network with the following structure:
1. **Input Layer**: 64 neurons, ReLU activation, and L2 regularization (`0.001`).
2. **Batch Normalization**: To stabilize and accelerate training.
3. **Dropout**: 20% dropout rate to prevent overfitting.
4. **Hidden Layer**: 32 neurons, ReLU activation, and L2 regularization.
5. **Batch Normalization**.
6. **Output Layer**: 1 neuron (linear activation) for regression output.

## Training Configuration
* **Optimizer**: Adam (learning rate = 0.001).
* **Loss Function**: Mean Squared Error (MSE).
* **Callbacks**:
    * `ReduceLROnPlateau`: Halves the learning rate if validation loss plateaus for 5 epochs.
    * `EarlyStopping`: Stops training if validation loss does not improve for 15 epochs, restoring the best weights.

## Performance Results
The model was configured for 60 epochs but triggered early stopping at epoch 25, successfully restoring weights from the best-performing epoch (Epoch 10).
* **Final Test MSE**: ~0.4238.
* **Sample Predictions**:
    * Sample 1: Predicted 0.538 vs. Actual 0.477.
    * Sample 2: Predicted 1.294 vs. Actual 0.458.
    * Sample 3: Predicted 4.174 vs. Actual 5.000.

## Requirements
To run the notebook, ensure the following Python libraries are installed:
* `tensorflow`
* `keras`
* `numpy`
* `pandas`
* `matplotlib`
* `scikit-learn`

## Usage
1. Open `california_housing.ipynb` in a Jupyter environment.
2. Execute the cells to load the data, build the architecture, and start the training process.
3. The notebook includes loss visualization plots to monitor training progress.
