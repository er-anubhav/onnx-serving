from fastapi import FastAPI, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
import io
from PIL import Image, ImageDraw, ImageFont

app = FastAPI()
templates = Jinja2Templates(directory="templates")

USERNAME = "admin"
PASSWORD = "1234"


def run_onnx_inference(image):
    # dummy sample response
    return [
        {"bbox": [50, 50, 200, 200], "label": "Object", "conf": 0.92}
    ]

# ---- Draw boxes on image ----
def draw_boxes(image, detections):
    draw = ImageDraw.Draw(image)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = f"{det['label']} {det['conf']:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, y1 - 10), label, fill="red")
    return image


@app.get("/", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


@app.post("/login")
def login(username: str = Form(...), password: str = Form(...)):
    if username == USERNAME and password == PASSWORD:
        return RedirectResponse("/upload", status_code=302)
    return RedirectResponse("/?error=true", status_code=302)


@app.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request):
    return templates.TemplateResponse("upload.html", {"request": request})


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # Basic server-side validation: check content type
    if not (file.content_type and file.content_type.startswith("image/")):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image (invalid content type).")

    # Read bytes and ensure PIL can open it (protect against non-image uploads)
    contents = await file.read()
    try:
        # .verify() checks file integrity but closes the image, so reopen afterwards
        img_verify = Image.open(io.BytesIO(contents))
        img_verify.verify()
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    # Re-open image for processing and normalize
    img = Image.open(io.BytesIO(contents)).convert("RGB")

    # Run ONNX model
    detections = run_onnx_inference(img)

    # Draw results
    img = draw_boxes(img, detections)

    # Convert to response
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")
