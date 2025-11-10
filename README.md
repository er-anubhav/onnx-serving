# ONNX Pipeline — Project README

This repository contains a minimal Python web app (templates in `templates/`) that you can adapt to run inference with any ONNX model. This README explains how to set up the environment, install dependencies, run the app, add your ONNX model, and adapt the inference pipeline.

## Quick summary
- Platform: Windows (PowerShell examples), but steps are similar on Linux/macOS.
- Python: 3.8+ recommended.
- Key files: `main.py`, `requirements.txt`, templates (`templates/login.html`, `templates/upload.html`).
- Goal: Drop an ONNX model into `models/`, point the app/code to it, and implement preprocessing/postprocessing for your model.

## 1) Prerequisites
- Python 3.8 or newer installed and on PATH.
- Recommended: create and use a virtual environment.

## 2) Setup (PowerShell)
Open a PowerShell terminal in the project directory (`c:\Users\ertri\Desktop\project`).

Create and activate a virtual environment (if one does not already exist):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies from `requirements.txt`:

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

Note: `requirements.txt` in this repo may not list ONNX runtime packages. Install one of these depending on your needs:

- CPU-only:
```powershell
pip install onnxruntime
```
- GPU (CUDA) — only if you have a compatible GPU and CUDA installed:
```powershell
pip install onnxruntime-gpu
```

You may also want:
```powershell
pip install numpy pillow
```

## 3) Where to put your ONNX model
Create a `models/` directory at the project root and place your model(s) there. Example:

```
project/
  main.py
  requirements.txt
  models/
    my_model.onnx
  templates/
    login.html
    upload.html
```

In the code that loads the model, reference the path `models/my_model.onnx`. If the app uses an environment variable or config variable to find the model, set that instead (see next section).

## 4) Configuring the project to use your ONNX model
There are two common approaches:

1) Hardcode or set a constant in `main.py` (or a config module):
   - MODEL_PATH = "models/my_model.onnx"

2) Use an environment variable (recommended for flexibility):

```powershell
$env:MODEL_PATH = "models\my_model.onnx"
python main.py
```

In `main.py`, read it with `os.environ.get('MODEL_PATH', 'models/my_model.onnx')`.

## 5) Minimal ONNX inference example (generic)
Drop this snippet into a helper module (e.g., `inference.py`) or into `main.py` and adapt preprocess/postprocess for your model's expected inputs/outputs.

```python
# inference.py (example)
import onnxruntime as ort
import numpy as np
from PIL import Image

def load_model(path, providers=None):
    # providers: None or ['CPUExecutionProvider'] or ['CUDAExecutionProvider', 'CPUExecutionProvider']
    if providers is None:
        providers = ['CPUExecutionProvider']
    sess = ort.InferenceSession(path, providers=providers)
    return sess

def preprocess_image(img_path, input_shape=(1,3,224,224)):
    # Generic example: open image, resize, normalize, convert to NCHW
    img = Image.open(img_path).convert('RGB')
    img = img.resize((input_shape[3], input_shape[2]))
    arr = np.array(img).astype('float32') / 255.0
    # Example normalization (adapt to your model):
    # mean = [0.485, 0.456, 0.406]; std = [0.229, 0.224, 0.225]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    # HWC to NCHW
    arr = np.transpose(arr, (2,0,1))
    arr = np.expand_dims(arr, axis=0)
    return arr

def run_inference(sess, input_array):
    # Get the first input name
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: input_array})
    return outputs

# Usage
# sess = load_model('models/my_model.onnx')
# input_arr = preprocess_image('some_image.jpg', input_shape=(1,3,224,224))
# outputs = run_inference(sess, input_arr)
```

Notes: adapt `preprocess_image` to your model's expected size, normalization, and input type.

## 6) How to adapt this to any ONNX pipeline
- Identify model I/O: use `onnx` or `onnxruntime` to inspect model inputs/outputs (names, shapes, dtypes).
- Implement preprocessing that produces the exact shape and dtype expected by the model input.
- Map outputs to meaningful results: class indices, detection boxes, encoder-decoder outputs, etc.
- If you have multiple inputs, pass a dictionary with each input name.

Example: multiple inputs
```python
input_dict = {
    sess.get_inputs()[0].name: arr0,
    sess.get_inputs()[1].name: arr1,
}
results = sess.run(None, input_dict)
```

## 7) Integration with the web UI (templates)
- `templates/upload.html` likely provides a UI to upload files (images or ONNX models).
- `main.py` probably accepts file uploads — verify the upload handler and point it to call your inference functions.
- If `main.py` expects a form field name (e.g., `file`), ensure the HTML input name matches.

## 8) Testing locally
- Manual: start the app and try uploading an input through the web UI.
- Scripted: create a small script that loads the model and runs inference on a sample input (see `inference.py` snippet). Example run:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "from inference import load_model, preprocess_image, run_inference; s=load_model('models/my_model.onnx'); x=preprocess_image('tests/sample.jpg'); print(run_inference(s,x))"
```

## 9) Troubleshooting
- Common errors:
  - ModuleNotFoundError: install missing packages into your venv (pip install <package>). Check `pip list`.
  - ONNXRuntime errors about mismatched shapes/dtypes: verify your preprocessing matches the model input types and shapes.
  - CUDA provider errors: ensure correct `onnxruntime-gpu` installed and a compatible CUDA version is present.

- Helpful debugging tips:
  - Print `sess.get_inputs()` and `sess.get_outputs()` to learn names/shapes/dtypes.
  - Test the model with a small script (not via web) to isolate web-server issues.

## 10) Performance & production notes
- For CPU: use `onnxruntime` with multiple threads (set `session_options.intra_op_num_threads`).
- For GPU: use `onnxruntime-gpu` and ensure the provider `CUDAExecutionProvider` is passed.
- Consider batching inputs to improve throughput where applicable.
- Use model optimization tools (ONNX Runtime's quantization or ONNX optimizer) to reduce size and latency.

## 11) Updating requirements
If you added dependencies (e.g., `onnxruntime`, `pillow`, `numpy`), pin them in `requirements.txt`:

```text
flask
onnxruntime==1.15.0
numpy==1.26.0
pillow==10.0.0
# other dependencies used by your project
```

Then run:
```powershell
pip freeze > requirements.txt
```

## 12) Example checklist for onboarding someone new
- [ ] Create and activate venv
- [ ] pip install -r requirements.txt (then add onnxruntime if missing)
- [ ] Put model file into `models/` and set `MODEL_PATH` (env var or constant)
- [ ] Update preprocessing in `inference.py` to match the model
- [ ] Run a local test script to confirm inference
- [ ] Start the web app (`python main.py`) and test via UI

## 13) Where to change code
- `main.py` — web app entry point; find where it loads models or handles uploads and call your inference functions here.
- Add a small helper file (e.g., `inference.py`) for model loading and inference logic.

## 14) Further work / next steps (optional)
- Add a health endpoint that returns model load status.
- Add unit tests for the inference helper.
- Add a small sample image and a test to validate end-to-end inference.

---
If you want, I can:
- Inspect `main.py` and add a small `inference.py` file tailored to the existing app wiring, or
- Add a small test script and a sample `models/` layout to the repo.

Tell me which of those you'd like me to do next.