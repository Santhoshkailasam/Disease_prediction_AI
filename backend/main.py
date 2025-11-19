from fastapi import FastAPI, UploadFile, File, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.encoders import jsonable_encoder
import torch
from torchvision import transforms, models
from PIL import Image
from groq import Groq
import io, json, requests
import numpy as np

# =====================================================
# FASTAPI APP
# =====================================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
# LOAD REMEDIES JSON
# =====================================================
REMEDIES_PATH = r"K:\agri-ai\backend\remedies.json"
with open(REMEDIES_PATH, "r") as f:
    remedies_data = json.load(f)

# =====================================================
# LOAD MODELS
# =====================================================
TOMATO_MODEL_PATH = r"K:\agri-ai\backend\model.pth"
TOMATO_MAP_PATH = r"K:\agri-ai\backend\class_mapping.json"
BRINJAL_MODEL_PATH = r"K:\agri-ai\backend\brinjal_model.pth"
BRINJAL_MAP_PATH = r"K:\agri-ai\backend\brinjal_mapping.json"

with open(TOMATO_MAP_PATH, "r") as f:
    tomato_map = json.load(f)

with open(BRINJAL_MAP_PATH, "r") as f:
    brinjal_map = json.load(f)

# Tomato model
tomato_model = models.efficientnet_b0(weights=None)
tomato_model.classifier[1] = torch.nn.Linear(
    tomato_model.classifier[1].in_features,
    len(tomato_map)
)
tomato_model.load_state_dict(torch.load(TOMATO_MODEL_PATH, map_location="cpu"))
tomato_model.eval()

# Brinjal model
brinjal_model = models.efficientnet_b0(weights=None)
brinjal_model.classifier[1] = torch.nn.Linear(
    brinjal_model.classifier[1].in_features,
    len(brinjal_map)
)
brinjal_model.load_state_dict(torch.load(BRINJAL_MODEL_PATH, map_location="cpu"))
brinjal_model.eval()

# =====================================================
# IMAGE TRANSFORM
# =====================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =====================================================
# LEAF VALIDATION (NO OPENCV)
# =====================================================
def is_leaf_image(image: Image.Image):
    img = image.resize((224, 224))
    arr = np.array(img)

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    # GREEN dominance check
    green_mask = (g > r) & (g > b)
    green_ratio = np.sum(green_mask) / (224 * 224)

    return green_ratio >= 0.20   # atleast 20% green means leaf-like image

# =====================================================
# STRICT MODEL (Reject if not tomato/brinjal)
# =====================================================
def run_model_strict(image, model, mapping, plant_name):
    x = transform(image).unsqueeze(0)

    with torch.no_grad():
        pred = model(x)
        prob = torch.softmax(pred, dim=1)[0]
        conf, label = torch.max(prob, dim=0)

    confidence = float(conf.item())

    # STRICT: CONFIDENCE MUST BE >= 0.90
    if confidence < 0.90:
        return None  # reject as wrong crop

    idx = label.item()
    disease_key = mapping[str(idx)]
    disease_clean = disease_key.replace("_", " ").capitalize()

    data = remedies_data.get(
        disease_key,
        {
            "symptoms": [],
            "natural": [],
            "chemical": [],
            "prevention": []
        }
    )

    return {
        "plant": plant_name,
        "disease": disease_clean,
        "confidence": confidence,
        "severity": "High",
        "description": f"{disease_clean} detected on {plant_name}.",
        "symptoms": data["symptoms"],
        "remedies": {
            "natural": data["natural"],
            "chemical": data["chemical"]
        },
        "prevention": data["prevention"]
    }

# =====================================================
# GROQ CLIENT (Chatbot)
# =====================================================
GROQ_API_KEY = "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"
client = Groq(api_key=GROQ_API_KEY)

# =====================================================
# CHATBOT (with weather detection)
# =====================================================
@app.post("/chatbot")
async def chatbot(data: dict = Body(...)):
    prompt_raw = data.get("prompt", "")
    prompt = prompt_raw.lower().strip()

    if not prompt:
        return {"error": "Prompt cannot be empty"}

    # Check for weather keywords
    weather_keywords = ["weather", "temperature", "rain", "humidity", "climate",
                        "forecast", "sunrise", "sunset", "wind", "uv"]

    if any(w in prompt for w in weather_keywords):

        # Extract city (capitalized word)
        city = None
        for w in prompt_raw.split():
            if w[0].isupper() and w.isalpha():
                city = w
                break

        if not city:
            city = "Chennai"

        try:
            weather_data = await get_weather(city=city)
            return {
                "reply": f"🌤️ Weather report for {city}",
                "weather": jsonable_encoder(weather_data)
            }
        except Exception as e:
            return {"reply": "❌ Failed to fetch weather", "error": str(e)}

    # Otherwise normal chatbot response
    try:
        res = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system",
                 "content": "You are AgriBot — a smart agriculture AI assistant."},
                {"role": "user", "content": prompt_raw}
            ],
            temperature=0.4,
            max_tokens=500
        )

        return {"reply": res.choices[0].message.content, "weather": None}

    except Exception as e:
        return {"error": str(e)}

# =====================================================
# WEATHER API
# =====================================================
@app.get("/weather")
async def get_weather(lat: float = Query(None), lon: float = Query(None), city: str = Query(None)):
    try:
        if city:
            geo = requests.get(
                f"https://geocoding-api.open-meteo.com/v1/search?name={city}"
            ).json()

            if "results" not in geo or len(geo["results"]) == 0:
                return {"error": "City not found"}

            lat = geo["results"][0]["latitude"]
            lon = geo["results"][0]["longitude"]

        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}&current_weather=true&"
            f"daily=temperature_2m_max,temperature_2m_min,uv_index_max,"
            f"sunrise,sunset,precipitation_probability_max,windspeed_10m_max,"
            f"apparent_temperature_max,apparent_temperature_min,weathercode&timezone=auto"
        )

        data = requests.get(url).json()

        return {
            "location": {"lat": lat, "lon": lon, "name": city},
            "current": data.get("current_weather", {}),
            "forecast": data.get("daily", {})
        }

    except Exception as e:
        return {"error": str(e)}

# =====================================================
# MAIN AGRICULTURE AI DETECTION
# =====================================================
@app.post("/predict/agriculture")
async def predict_agriculture(file: UploadFile = File(...)):

    img_bytes = await file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    # 1️⃣ Check leaf
    if not is_leaf_image(image):
        return {
            "plant": "Not a leaf",
            "disease": "No disease",
            "description": "🚫 This is not a leaf image. Upload Tomato or Brinjal leaf.",
            "severity": "None",
            "confidence": 0
        }

    # 2️⃣ Strict model detection
    tomato_result = run_model_strict(image, tomato_model, tomato_map, "Tomato")
    brinjal_result = run_model_strict(image, brinjal_model, brinjal_map, "Brinjal")

    # 3️⃣ If both rejected → other plant leaf
    if tomato_result is None and brinjal_result is None:
        return {
            "plant": "Unknown leaf",
            "disease": "Not supported",
            "description": "🌿 Leaf detected, but NOT Tomato or Brinjal.",
            "severity": "None",
            "confidence": 0
        }

    # 4️⃣ Return valid prediction
    if tomato_result and not brinjal_result:
        return tomato_result

    if brinjal_result and not tomato_result:
        return brinjal_result

    # If both valid → highest confidence
    return tomato_result if tomato_result["confidence"] > brinjal_result["confidence"] else brinjal_result
