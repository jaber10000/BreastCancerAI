from pathlib import Path
import json, io, os
import numpy as np
import cv2
from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, jsonify, send_file

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / 'models'
META = json.loads((MODEL_DIR / 'model_metadata.json').read_text(encoding='utf-8'))
LABELS = [META['classes'][i] for i in range(len(META['classes']))]
IMG_SIZE = int(META.get('image_size', 256))
TEMPERATURE = float(META['calibration']['temperature'])
THRESHOLD = float(META['selective_prediction']['confidence_threshold'])
W_EFF = float(META['ensemble']['efficientnet_weight'])
W_MOB = float(META['ensemble']['mobilenet_weight'])
MAX_UPLOAD_MB = 20

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024

# Load model files at startup. TensorFlow is intentionally imported after Flask setup.
try:
    import tensorflow as tf
    mobile = tf.keras.models.load_model(MODEL_DIR / META['model_files']['mobilenet'], compile=False)
    efficient = tf.keras.models.load_model(MODEL_DIR / META['model_files']['efficientnet'], compile=False)
except Exception as exc:
    raise RuntimeError(f"Could not load thesis models. Check TensorFlow installation and model files. Details: {exc}") from exc


def crop_black_border(gray, threshold=8, min_content_ratio=0.55):
    mask = gray > threshold
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return gray
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    if ((x1-x0)*(y1-y0))/(gray.shape[0]*gray.shape[1]) < min_content_ratio:
        return gray
    return gray[y0:y1, x0:x1]


def decode_image(raw):
    # Decode safely via Pillow first, then convert to grayscale like the notebook.
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        arr = np.asarray(img.convert('L'))
    except (UnidentifiedImageError, OSError, ValueError):
        raise ValueError('Could not read image. Please upload a valid JPG or PNG.')
    gray = crop_black_border(arr)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    return gray, rgb[None, ...]


def softmax(a):
    a = np.asarray(a, dtype=np.float64)
    a = a - np.max(a, axis=-1, keepdims=True)
    e = np.exp(a)
    return e / np.sum(e, axis=-1, keepdims=True)


def apply_temperature(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-8, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    return softmax(np.log(p) / TEMPERATURE)


def raw_prediction(x, model_choice='final'):
    if model_choice == 'mobilenet':
        return mobile.predict(x, verbose=0)[0], 'MobileNetV3Small (uncalibrated model comparison)'
    if model_choice == 'efficientnet':
        return efficient.predict(x, verbose=0)[0], 'EfficientNetB0 (uncalibrated model comparison)'
    p_eff = efficient.predict(x, verbose=0)[0]
    p_mob = mobile.predict(x, verbose=0)[0]
    combined = W_EFF * p_eff + W_MOB * p_mob
    return combined, 'Saved final configuration (weighted model probabilities)'


def predict_array(x, model_choice='final'):
    p_raw, model_name = raw_prediction(x, model_choice)
    p_raw = np.clip(p_raw, 1e-8, 1.0)
    p_raw = p_raw / p_raw.sum()
    p_cal = apply_temperature(p_raw[None, :])[0]
    idx = int(np.argmax(p_cal))
    conf = float(p_cal[idx])
    entropy = float(-np.sum(p_cal * np.log(np.clip(p_cal, 1e-8, 1.0))))
    review = conf < THRESHOLD
    return {
        'prediction': LABELS[idx],
        'confidence': conf,
        'confidence_percent': round(conf*100, 2),
        'probabilities': {LABELS[i]: float(p_cal[i]) for i in range(len(LABELS))},
        'raw_probabilities': {LABELS[i]: float(p_raw[i]) for i in range(len(LABELS))},
        'predictive_entropy': entropy,
        'entropy_normalized': entropy / np.log(len(LABELS)),
        'temperature': TEMPERATURE,
        'confidence_threshold': THRESHOLD,
        'requires_review': bool(review),
        'decision': 'Needs Review' if review else 'Model Prediction',
        'model': model_name,
        'disclaimer': 'Research prototype only; not a medical diagnosis.'
    }


def apply_corruption(gray, kind, severity):
    # Severity is a UI setting for demonstration, not a clinically validated quality scale.
    levels = {'mild': 1, 'moderate': 2, 'strong': 3}
    s = levels.get(severity, 1)
    x = gray.astype(np.float32)
    if kind == 'gaussian_noise':
        rng = np.random.default_rng(1234)
        x = x + rng.normal(0, [8, 18, 30][s-1], x.shape)
    elif kind == 'speckle':
        rng = np.random.default_rng(1234)
        x = x + x * rng.normal(0, [0.08, 0.18, 0.30][s-1], x.shape)
    elif kind == 'blur':
        x8 = np.clip(x, 0, 255).astype(np.uint8)
        x8 = cv2.GaussianBlur(x8, [(3,3), (5,5), (9,9)][s-1], [0.7, 1.4, 2.6][s-1])
        x = x8.astype(np.float32)
    elif kind == 'brightness':
        x = x + [20, 40, 65][s-1]
    elif kind == 'contrast':
        x = (x - 127.5) * [0.75, 0.55, 0.35][s-1] + 127.5
    else:
        raise ValueError('Unknown corruption type.')
    return np.clip(x, 0, 255).astype(np.uint8)



def find_last_conv_layer(model):
    """Find the last Conv2D layer and its direct containing model."""
    candidates = []

    def walk(container, prefix=""):
        for layer in getattr(container, "layers", []):
            path = f"{prefix}/{layer.name}" if prefix else layer.name
            if isinstance(layer, tf.keras.layers.Conv2D):
                candidates.append((path, layer, container))
            # Recurse into nested models so the layer's own graph can be used.
            if isinstance(layer, tf.keras.Model):
                walk(layer, path)

    walk(model)
    if not candidates:
        raise RuntimeError("No Conv2D layer was found in the saved model.")
    return candidates[-1]


def make_gradcam(gray, x, model_choice="final"):
    """Generate Grad-CAM by replaying layers after the selected conv layer.

    This avoids constructing a Functional graph from nested symbolic outputs,
    which fails with some Keras 3 saved models.
    """
    model = mobile if model_choice in ("final", "mobilenet") else efficient
    p, _ = raw_prediction(x, model_choice)
    class_index = int(np.argmax(p))
    layer_path, target_layer, containing_model = find_last_conv_layer(model)

    try:
        # Build only the feature extractor inside the layer's own graph.
        feature_model = tf.keras.Model(
            inputs=containing_model.inputs,
            outputs=target_layer.output,
            name="gradcam_feature_model",
        )

        inner_layers = list(containing_model.layers)
        target_index = inner_layers.index(target_layer)
        inner_tail = inner_layers[target_index + 1:]

        if containing_model is model:
            outer_tail = []
        else:
            outer_layers = list(model.layers)
            container_index = outer_layers.index(containing_model)
            outer_tail = outer_layers[container_index + 1:]

        with tf.GradientTape() as tape:
            conv_outputs = feature_model(x, training=False)
            tape.watch(conv_outputs)
            y = conv_outputs
            # Re-run layers downstream of the target convolution inside its
            # containing backbone (e.g. BatchNorm + activation).
            for layer in inner_tail:
                try:
                    y = layer(y, training=False)
                except TypeError:
                    y = layer(y)
            # Then replay the classifier head in the original outer model.
            for layer in outer_tail:
                try:
                    y = layer(y, training=False)
                except TypeError:
                    y = layer(y)
            predictions = y
            score = predictions[:, class_index]
        grads = tape.gradient(score, conv_outputs)
    except Exception as exc:
        raise RuntimeError(
            "Grad-CAM replay failed for the saved model. "
            f"Target layer: {layer_path}. Details: {exc}"
        ) from exc

    if grads is None:
        raise RuntimeError(
            f"Gradients unavailable for target layer {layer_path}. "
            "The replayed classifier head is not differentiably connected."
        )

    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.reduce_sum(weights * conv_outputs, axis=-1)[0]
    cam = tf.maximum(cam, 0)
    cam = cam.numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam = cv2.resize(cam, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap(np.uint8(np.clip(cam*255, 0, 255)), cv2.COLORMAP_JET)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base, 0.58, heat_rgb, 0.42, 0)
    return overlay, np.uint8(cam*255), layer_path, class_index


def image_png_bytes(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode visualization.")
    return encoded.tobytes()


def build_pdf_report(raw_image, gray, prediction, model_choice, gradcam_overlay=None, gradcam_layer=None):
    """Build a downloadable research-demo report in memory."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
    from reportlab.lib.enums import TA_CENTER

    buff = io.BytesIO()
    doc = SimpleDocTemplate(buff, pagesize=letter, rightMargin=42, leftMargin=42,
                           topMargin=38, bottomMargin=38)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#16324f")))
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#526273")))
    story = [Paragraph("BUSI Reliability Lab", styles["ReportTitle"]),
             Paragraph("Breast Ultrasound Classification — Research Prototype Report", styles["Heading2"]),
             Spacer(1, 8)]
    story.append(Paragraph("Research-use demonstration only. This output is not a medical diagnosis and must not be used for clinical decisions.", styles["SmallNote"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Prediction Summary", styles["Heading2"]))
    rows = [
        ["Predicted class", prediction["prediction"]],
        ["Decision", prediction["decision"]],
        ["Calibrated confidence", f'{prediction["confidence_percent"]:.2f}%'],
        ["Predictive entropy", f'{prediction["predictive_entropy"]:.5f}'],
        ["Confidence threshold", f'{prediction["confidence_threshold"]*100:.2f}%'],
        ["Temperature", f'{prediction["temperature"]:.5f}'],
        ["Model configuration", prediction["model"]],
    ]
    tbl = Table(rows, colWidths=[2.1*inch, 4.4*inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf1f8")),
        ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#cbd5e1")),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
        ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
    ]))
    story += [tbl, Spacer(1, 12), Paragraph("Class Probabilities (Temperature-scaled)", styles["Heading2"])]
    prob_rows = [["Class", "Probability"]]+[[k, f"{v*100:.2f}%"] for k,v in prediction["probabilities"].items()]
    ptable=Table(prob_rows, colWidths=[3.25*inch,3.25*inch])
    ptable.setStyle(TableStyle([
        ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#16324f")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#cbd5e1")),
        ("ALIGN",(1,0),(1,-1),"RIGHT"),("PADDING",(0,0),(-1,-1),7)
    ]))
    story += [ptable, Spacer(1, 12)]
    story.append(Paragraph("Input Image and Model Attention Visualization", styles["Heading2"]))
    original_rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
    original_buf=io.BytesIO(image_png_bytes(original_rgb))
    original_rl=RLImage(original_buf,width=2.55*inch,height=2.55*inch)
    if gradcam_overlay is not None:
        cam_buf=io.BytesIO(image_png_bytes(gradcam_overlay))
        cam_rl=RLImage(cam_buf,width=2.55*inch,height=2.55*inch)
        imtable=Table([[original_rl,cam_rl],[Paragraph("Preprocessed input",styles["SmallNote"]),Paragraph("Grad-CAM overlay",styles["SmallNote"])]],colWidths=[3.25*inch,3.25*inch])
        imtable.setStyle(TableStyle([("ALIGN",(0,0),(-1,-1),"CENTER"),("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
        story.append(imtable)
        story.append(Paragraph(f"Grad-CAM target layer: {gradcam_layer}",styles["SmallNote"]))
    else:
        story.append(original_rl)
        story.append(Paragraph("Grad-CAM visualization was not available for this report.",styles["SmallNote"]))
    story += [Spacer(1,10),Paragraph("Interpretation Notes",styles["Heading2"])]
    notes=[
        "Confidence is the maximum temperature-scaled class probability; it is not a guarantee of correctness.",
        "Predictive entropy summarizes probability spread across the classes; larger values indicate greater uncertainty.",
        "The threshold is carried from the saved thesis calibration configuration. This report does not recalibrate the model.",
        "Grad-CAM is a qualitative visualization of image regions influencing the selected class and is not proof of causal reasoning or lesion localization."
    ]
    for note in notes: story.append(Paragraph("• "+note,styles["BodyText"]))
    doc.build(story)
    buff.seek(0)
    return buff.getvalue()

@app.get('/')
def home():
    return render_template('index.html', labels=LABELS, temperature=TEMPERATURE, threshold=THRESHOLD)

@app.get('/api/health')
def health():
    return jsonify({'status':'ok', 'models_loaded': True, 'classes':LABELS, 'image_size':IMG_SIZE})

@app.post('/api/predict')
def predict_endpoint():
    file = request.files.get('image')
    if not file or not file.filename:
        return jsonify({'error':'Choose an image first.'}), 400
    try:
        raw = file.read()
        gray, x = decode_image(raw)
        choice = request.form.get('model', 'final')
        result = predict_array(x, choice)
        result['image_size'] = {'width': int(gray.shape[1]), 'height': int(gray.shape[0])}
        return jsonify(result)
    except ValueError as e:
        return jsonify({'error':str(e)}), 400
    except Exception as e:
        app.logger.exception('Prediction error')
        return jsonify({'error':f'Prediction failed: {type(e).__name__}: {e}'}), 500

@app.post('/api/robustness')
def robustness_endpoint():
    file = request.files.get('image')
    if not file or not file.filename:
        return jsonify({'error':'Choose an image first.'}), 400
    kind = request.form.get('corruption', 'gaussian_noise')
    severity = request.form.get('severity', 'mild')
    choice = request.form.get('model', 'final')
    try:
        gray, x0 = decode_image(file.read())
        corrupted = apply_corruption(gray, kind, severity)
        x1 = cv2.cvtColor(corrupted, cv2.COLOR_GRAY2RGB).astype(np.float32)[None, ...]
        original = predict_array(x0, choice)
        altered = predict_array(x1, choice)
        return jsonify({'original':original, 'corrupted':altered, 'corruption':kind, 'severity':severity,
                        'confidence_delta': altered['confidence']-original['confidence'],
                        'prediction_changed': altered['prediction'] != original['prediction'],
                        'disclaimer':'Synthetic corruption experiment for research demonstration only.'})
    except ValueError as e:
        return jsonify({'error':str(e)}), 400
    except Exception as e:
        app.logger.exception('Robustness error')
        return jsonify({'error':f'Robustness test failed: {type(e).__name__}: {e}'}), 500


@app.post('/api/gradcam')
def gradcam_endpoint():
    file = request.files.get('image')
    if not file or not file.filename:
        return jsonify({'error':'Choose an image first.'}), 400
    try:
        gray, x = decode_image(file.read())
        choice = request.form.get('model', 'final')
        overlay, heatmap, layer_path, class_index = make_gradcam(gray, x, choice)
        result = predict_array(x, choice)
        return jsonify({
            'prediction': result['prediction'],
            'target_layer': layer_path,
            'overlay_png_base64': __import__('base64').b64encode(image_png_bytes(overlay)).decode('ascii'),
            'heatmap_png_base64': __import__('base64').b64encode(image_png_bytes(heatmap)).decode('ascii'),
            'disclaimer': 'Grad-CAM is a qualitative visualization, not a clinical lesion segmentation.'
        })
    except ValueError as e:
        return jsonify({'error':str(e)}), 400
    except Exception as e:
        app.logger.exception('Grad-CAM error')
        return jsonify({'error':f'Grad-CAM failed: {type(e).__name__}: {e}'}), 500


@app.post('/api/report')
def report_endpoint():
    file = request.files.get('image')
    if not file or not file.filename:
        return jsonify({'error':'Choose an image first.'}), 400
    try:
        raw = file.read()
        gray, x = decode_image(raw)
        choice = request.form.get('model', 'final')
        prediction = predict_array(x, choice)
        overlay = None
        layer_path = None
        if request.form.get('include_gradcam', '1') == '1':
            try:
                overlay, _, layer_path, _ = make_gradcam(gray, x, choice)
            except Exception as cam_error:
                app.logger.warning('PDF report proceeding without Grad-CAM: %s', cam_error)
        pdf = build_pdf_report(raw, gray, prediction, choice, overlay, layer_path)
        safe_name = os.path.splitext(file.filename)[0][:50] or 'ultrasound'
        return send_file(io.BytesIO(pdf), mimetype='application/pdf', as_attachment=True,
                         download_name=f'{safe_name}_reliability_report.pdf')
    except ValueError as e:
        return jsonify({'error':str(e)}), 400
    except Exception as e:
        app.logger.exception('PDF report error')
        return jsonify({'error':f'Report generation failed: {type(e).__name__}: {e}'}), 500

@app.errorhandler(413)
def too_large(_):
    return jsonify({'error':f'Image too large. Maximum upload size is {MAX_UPLOAD_MB} MB.'}), 413

if __name__ == '__main__':
    print('BUSI Reliability Demo: http://127.0.0.1:5000')
    app.run(host='127.0.0.1', port=5000, debug=False)
