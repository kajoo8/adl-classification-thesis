# ADL Classification Thesis

This repository contains code and models used in the thesis project on **Activities of Daily Living (ADL) classification**.

## Repository Structure

- **model-training/**  
  Contains three subfolders with different trained models:
  - **Classical models** – traditional machine learning classifiers (e.g., SVM, Random Forest).  
  - **Deep models** – end-to-end deep learning architectures.  
  - **Hybrid models** – deep learning models enriched with hand-crafted features concatenated to the learned deep representations.  
  Each subfolder includes trained models along with Jupyter notebooks (`.ipynb`) documenting the training process.  

- **separability-analysis/**  
  Includes code and notebooks for **class separability analysis**.  
  These analyses help evaluate how well the classes can be distinguished before applying classification models.  

- **utility-codes/**  
  Helper scripts and utility functions supporting model training and data analysis.  

## Requirements

To run the notebooks and scripts, the following environment is recommended:
- Python 3.8+
- Jupyter Notebook
- Common machine learning and data analysis libraries, including:
  - `numpy`
  - `pandas`
  - `scikit-learn`
  - `matplotlib`
  - `seaborn`
  - `tensorflow`
  - `scipy`
  - `joblib`
  - `xgboost`
  - `mlflow`
