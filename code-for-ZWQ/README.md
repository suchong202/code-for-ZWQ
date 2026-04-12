code-for-ZWQ-main/

├── data.py         # Dataset definition and data preprocessing 

├── model.py        # Neural network architecture

├── train.py        # Main training pipeline (run this to start training)

└── __init__.py     # Package entry point

features/

├── MAMs_features.py            # Superficial feature extraction 

├── dataset.py                  # Dataset definition and data preprocessing for ultrasound images

├── unet_model.py               # Neural network architecture (U-Net for muscle tissue ROI segmentation)

├── train.py                    # Main training pipeline for the U-Net model (run this to start training)

├── ROI.py                      # Standardized ROI cropping with zero-padding strategy for raw ultrasound images

├── muscle_tissue_features.py   # Subcutaneous feature extraction pipeline (Gabor filter, HT,  IT,   Radon transform)

└── alignment.py                # Multi-source sequence alignment 


data.xlsx presents our acupuncture time-series data.
data_yuan folder presents the ultrasound videos and the hand joint coordinates.