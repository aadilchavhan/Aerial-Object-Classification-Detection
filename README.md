# Aerial Object Classification & Detection (Bird vs Drone)

Project for classifying aerial images as either "bird" or "drone" using deep learning models (MobileNetV2, custom CNN, EfficientNetB0).

## Model

- **Closed-set model**: The model only knows two classes (bird and drone). Other flying objects such as aeroplanes, kites, or helicopters will still be forced into one of the two classes. There is no "other" or "unknown" class.
- **Selected model**: MobileNetV2 (highest drone recall on validation set: 0.9867)

## Uncertainty Band

- Probability between 0.20 and 0.80 is displayed as **"Uncertain (low confidence)"** with the probability and which side of 0.5 it is on.
- The band is **fixed** and was not tuned on any data.
- Outside the band (prob < 0.20 or prob > 0.80), the model makes a hard Bird/Drone verdict with high confidence.

## Known Limitations

1. **Closed-set model**: No "other" class — all inputs are forced into bird or drone.
2. **Test set near-duplicates**: The test set may contain near-duplicate scenes from Roboflow exports (9/215 images = 4.2% overlap with training via dhash, Hamming <= 5).
3. **Small or distant objects**: These are the main failure case for the model. Objects that appear very small or are distant in the aerial imagery may be misclassified.
4. **Uncertainty band fixed at [0.20, 0.80]**: This is a hard threshold not tuned on validation data. Images with probabilities in this band should be treated as low confidence.

## Results

See `PROGRESS.md` for full training/validation history and `PROJECT_STATE.md` for model selection rationale.

## Dataset

- Classification dataset: train/valid/test splits with bird/drone labels
- Object detection dataset: YOLOv8 format with bird (class 0) and drone (class 1)
- Near-duplicate detection: 65 train-valid pairs, 21 train-test pairs (dhash, Hamming <= 5)

## Run

```bash
# Activate virtual environment
venv\Scripts\activate

# Run Streamlit app (Classification + Detection modes)
streamlit run app/streamlit_app.py
```