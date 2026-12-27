# Potato Plant Disease Classification (CNN / TensorFlow)

A deep learning image classification project built in Google Colab using TensorFlow/Keras to detect diseases in potato leaves from the Kaggle PlantVillage dataset (`hafiznouman786/potato-plant-diseases-data`).

## Classes
- **Potato___Early_blight**
- **Potato___Late_blight**
- **Potato___healthy**

## Workflow
1. **Install & Import Libraries:** `kagglehub`, `tensorflow`, `matplotlib`, `seaborn`, `scikit-learn`, and `numpy`.
2. **Load Dataset:** Downloads the dataset directly from Kaggle using `kagglehub.dataset_download("hafiznouman786/potato-plant-diseases-data")`.
3. **Data Preprocessing & Augmentation:** Uses `ImageDataGenerator` with rescaling (`1./255`), an 80/20 train-validation split (`validation_split=0.2`), rotation, zoom, and horizontal flips at `224x224` resolution (`batch_size=32`).
4. **Model & Evaluation:** Prepared for CNN training and evaluation using `classification_report` and `confusion_matrix`.

## Tech Stack
- **Python 3.12** (Google Colab)
- **TensorFlow / Keras**
- **KaggleHub**
- **scikit-learn**, **NumPy**, **Matplotlib**, **Seaborn**

## Author
**Suraj Patil**
