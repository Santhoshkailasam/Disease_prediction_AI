from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import transforms, models
from PIL import Image
import io, json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# LOAD REMEDIES JSON
# -------------------------
REMEDIES_PATH = r"K:\agri-ai\backend\remedies.json"
with open(REMEDIES_PATH, "r") as f:
    remedies_data = json.load(f)

# -------------------------
# LOAD TOMATO MODEL
# -------------------------
TOMATO_MODEL_PATH = r"K:\agri-ai\backend\model.pth"
TOMATO_MAP_PATH = r"K:\agri-ai\backend\class_mapping.json"

with open(TOMATO_MAP_PATH, "r") as f:
    tomato_map = json.load(f)

tomato_model = models.efficientnet_b0(weights=None)
tomato_model.classifier[1] = torch.nn.Linear(
    tomato_model.classifier[1].in_features,
    len(tomato_map)
)
tomato_model.load_state_dict(torch.load(TOMATO_MODEL_PATH, map_location="cpu"))
tomato_model.eval()

# -------------------------
# LOAD BRINJAL MODEL
# -------------------------
BRINJAL_MODEL_PATH = r"K:\agri-ai\backend\brinjal_model.pth"
BRINJAL_MAP_PATH = r"K:\agri-ai\backend\brinjal_mapping.json"

with open(BRINJAL_MAP_PATH, "r") as f:
    brinjal_map = json.load(f)

brinjal_model = models.efficientnet_b0(weights=None)
brinjal_model.classifier[1] = torch.nn.Linear(
    brinjal_model.classifier[1].in_features,
    len(brinjal_map)
)
brinjal_model.load_state_dict(torch.load(BRINJAL_MODEL_PATH, map_location="cpu"))
brinjal_model.eval()

# -------------------------
# IMAGE TRANSFORM
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])


# -------------------------
# HELPER FUNCTION: RUN MODEL
# -------------------------
def run_model(image, model, mapping, plant_name):
    x = transform(image).unsqueeze(0)

    with torch.no_grad():
        pred = model(x)
        prob = torch.softmax(pred, dim=1)[0]
        conf, label = torch.max(prob, dim=0)

    idx = label.item()
    confidence = float(conf.item())

    # ------------------------------------------
    # ❗ SAFETY CHECK → Low confidence = NOT LEAF
    # ------------------------------------------
    if confidence < 0.70:
        return {
            "plant": "Unknown",
            "disease": "Unknown",
            "confidence": confidence,
            "severity": "None",
            "description": "Please upload a clear leaf image. The uploaded image is not recognized as a leaf.",
            "symptoms": [],
            "remedies": {"natural": [], "chemical": []},
            "prevention": []
        }

    # mapping keys are STRINGS
    disease_key = mapping[str(idx)]
    disease_clean = disease_key.replace("_", " ").capitalize()

    # load remedies
    if disease_key in remedies_data:
        data = remedies_data[disease_key]
    else:
        data = {
            "symptoms": ["No data available"],
            "natural": ["No data available"],
            "chemical": ["No data available"],
            "prevention": ["No data available"]
        }

    # severity levels
    if confidence > 0.9:
        severity = "High"
    elif confidence > 0.7:
        severity = "Medium"
    else:
        severity = "Low"

    return {
        "plant": plant_name,
        "disease": disease_clean,
        "confidence": confidence,
        "severity": severity,
        "description": f"{disease_clean} detected on {plant_name}.",
        "symptoms": data["symptoms"],
        "remedies": {
            "natural": data["natural"],
            "chemical": data["chemical"]
        },
        "prevention": data["prevention"]
    }


# -------------------------
# AUTO-DETECT ENDPOINT
# -------------------------
@app.post("/predict/agriculture")
async def predict_agriculture(file: UploadFile = File(...)):
    img_bytes = await file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    tomato_result = run_model(image, tomato_model, tomato_map, "Tomato")
    brinjal_result = run_model(image, brinjal_model, brinjal_map, "Brinjal")

    # if both are low confidence → invalid image
    if tomato_result["plant"] == "Unknown" and brinjal_result["plant"] == "Unknown":
        return tomato_result  # both same error msg

    # return best confidence
    if tomato_result["confidence"] > brinjal_result["confidence"]:
        return tomato_result
    else:
        return brinjal_result
