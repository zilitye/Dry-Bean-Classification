# Dry Bean Classification
A Python and scikit-learn MLPClassifier with three configurations, saved with joblib, and a Streamlit app with validated inputs and 7-class probabilities.

1. Download and unzip the Dry Bean Dataset from [UCI](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset).
2. Run pip install -r requirements.txt.
3. Run python train.py DryBeanDataset/Dry_Bean_Dataset.xlsx. This writes outputs/results.md, the figures in outputs/, and the saved model files in model/.
4. Run streamlit run app.py, take the screenshots, and record the test results.