# AISE4010 Project

PROBLEM: A binary classification task to predict whether an engine has a fault or not based on an engine noise recording. The model predicts a fault (1) or no fault (0).

The project has two stages: 

Stage 1: Trains an MLP and a 1D CNN, and runs a grid search to improve model performance. 

Stage 2: Trains additional models: RNN, LSTM, GRU, TCN and a Transformer. All models are compared using test accuracy. Then the best model is tuned on windowed inputs, and the best parameters are chosen for the final model. 

Finalist: The best-performing model was a tuned TCN, achieving 93.5% test accuracy, with the following: 250-window, 16 filters, kernel sizes of 7 and 13,



DATASET: The FordA dataset comes from the UCR Time Series classification archive. Each row in the file is one recording. The first column classifies each reading as fault (1) and not-fault (-1), which we recode to fault (1) and no-fault(0). The next 500 columns are time series data. 

We split our dataset into stratified sets with seed 42, each with a 0.488 fault share. 

Train: 2,160 (60%)

Validation: 720 (20%)

Test: 721 (20%)





SETUP: The final run uses Python 3.14, TensorFlow 2.22, NumPy, Pandas and scikit-learn on CPU. 



DATA PLACEMENT AND DOWNLOAD: The FordA dataset is read from the repository root. The dataset itself is not included in the repository. 

Link to dataset: https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_TRAIN.tsv 



EXACT RUN ORDER: 



EXPECTED RUN TIME: On a laptop with a CPU, the final run took around 45 minutes to complete. 



FINAL COMMIT: 
