# BUSI Reliability Lab — Flask thesis demo

A local browser demo for the saved BUSI breast-ultrasound thesis models. Features image upload, class probabilities, temperature-scaled confidence, predictive entropy, threshold-based review flag, and a synthetic image-corruption sandbox.

**Research prototype only. Not a medical diagnosis or clinical tool.**

## Included
- Saved MobileNetV3Small and EfficientNetB0 models
- `model_metadata.json` and class labels from the thesis experiment
- Flask API + browser UI
- Original-image prediction and five synthetic robustness transforms
- Grad-CAM overlay generation (qualitative visualization)
- Downloadable PDF prediction report including class probabilities, confidence, entropy, threshold, input preview, and Grad-CAM when available

## Run (Windows)
Recommended Python **3.11 or 3.12** (TensorFlow installation compatibility can vary by Python version).

1. Extract this ZIP.
2. Open Command Prompt or PowerShell in this folder.
3. Create and activate an environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Start the server:

```powershell
python app.py
```

5. Open `http://127.0.0.1:5000` in your browser.

The first startup may take a while while TensorFlow loads both saved models.

## Demo use
- Upload a JPG/PNG ultrasound image.
- Default **Saved final configuration** uses the metadata probability weights (EfficientNet=0, MobileNet=1), then temperature scaling with the saved temperature and threshold.
- Individual backbone options are exploratory comparisons. The saved temperature and confidence threshold were fitted to the final configuration, so individual-model options are **not separately calibrated**.
- Use Robustness Sandbox to compare the same image against a synthetic corruption.

## API
- `GET /api/health`
- `POST /api/predict` multipart fields: `image`, optional `model` (`final`, `mobilenet`, `efficientnet`)
- `POST /api/gradcam` multipart fields: `image`, optional `model`; returns Grad-CAM PNG overlay as base64 JSON
- `POST /api/report` multipart fields: `image`, optional `model`, optional `include_gradcam` (`1` by default); returns PDF attachment
- `POST /api/robustness` multipart fields: `image`, `corruption` (`gaussian_noise`, `speckle`, `blur`, `brightness`, `contrast`), `severity` (`mild`, `moderate`, `strong`), optional `model`

## Notes
- Image preprocessing mirrors the notebook's main mode: grayscale decode, conservative black-border crop, resize to 256×256, copy grayscale into RGB float32; no extra normalization is applied.
- This app does not train or modify weights.
- The robustness corruption levels are demo settings, not clinical quality grades.
- BUSI image-level/near-duplicate grouping does not establish verified patient-level independence. External validation remains required.
- Uploaded images are processed in memory and are not saved to disk by this application. Do not expose this development server publicly.

## Grad-CAM and PDF report
After a prediction, click **Generate Grad-CAM** to display the overlay, or **Download PDF report** to export a summary. Grad-CAM is a qualitative saliency visualization and does not provide a validated lesion boundary or clinical explanation. The report can continue without a Grad-CAM image if the saved model graph does not expose compatible gradients.
