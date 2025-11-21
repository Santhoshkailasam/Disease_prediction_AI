from fastapi import FastAPI, UploadFile, File, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.encoders import jsonable_encoder
import torch
from torchvision import transforms, models
from PIL import Image, ImageFilter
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
# LOAD MODELS & MAPPINGS
# =====================================================
paths = {
    "Tomato": [
        r"K:\agri-ai\backend\model.pth",
        r"K:\agri-ai\backend\class_mapping.json"
    ],
    "Brinjal": [
        r"K:\agri-ai\backend\brinjal_model.pth",
        r"K:\agri-ai\backend\brinjal_mapping.json"
    ],
    "Banana": [
        r"K:\agri-ai\backend\banana_model.pth",
        r"K:\agri-ai\backend\banana_mapping.json"
    ],
    "Ladiesfinger": [
        r"K:\agri-ai\backend\ladiesfinger_model.pth",
        r"K:\agri-ai\backend\ladiesfinger_mapping.json"
    ],
    "Potato": [
        r"K:\agri-ai\backend\potato_model.pth",
        r"K:\agri-ai\backend\potato_mapping.json"
    ],
    "Cucumber": [
        r"K:\agri-ai\backend\cucumber_model.pth",
        r"K:\agri-ai\backend\cucumber_mapping.json"
    ]
}

models_dict = {}
maps_dict = {}

def load_model(num_classes, path):
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = torch.nn.Linear(
        m.classifier[1].in_features,
        num_classes
    )
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m

for plant, (model_path, map_path) in paths.items():
    with open(map_path, "r") as f:
        maps_dict[plant] = json.load(f)

    models_dict[plant] = load_model(
        len(maps_dict[plant]),
        model_path
    )


# =====================================================
# TRANSFORM
# =====================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =====================================================
# LEAF DETECTOR (Simple + Accurate)
# =====================================================
def is_leaf_image(image: Image.Image):
    img = image.resize((256, 256)).convert("RGB")
    arr = np.array(img)

    r = arr[:, :, 0].astype(int)
    g = arr[:, :, 1].astype(int)
    b = arr[:, :, 2].astype(int)

    # 1) Green / yellow detection
    green_mask = (g > r + 15) & (g > b + 15)
    yellow_mask = (r > 120) & (g > 120) & (b < 80)

    green_ratio = np.sum(green_mask) / (256*256)
    yellow_ratio = np.sum(yellow_mask) / (256*256)
    color_score = green_ratio + yellow_ratio

    if color_score < 0.05:
        return False

    # 2) Edge density (veins)
    gray = (0.299*r + 0.587*g + 0.114*b).astype(np.uint8)
    pil_gray = Image.fromarray(gray)
    edge = pil_gray.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edge)

    edge_density = np.mean(edge_arr > 40)
    if edge_density < 0.02:
        return False

    # 3) Irregular shape
    mask = green_mask | yellow_mask
    ys, xs = np.where(mask)

    if len(xs) < 100:
        return False

    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()

    w = xmax - xmin
    h = ymax - ymin

    aspect = w / (h + 1e-6)

    if 0.9 < aspect < 1.1 and edge_density < 0.04:
        return False

    return True

# =====================================================
# STRICT MODEL PREDICTOR
# =====================================================
def run_model_strict(image, model, mapping, plant_name):

    x = transform(image).unsqueeze(0)

    with torch.no_grad():
        out = model(x)
        prob = torch.softmax(out, dim=1)[0]
        conf, label = torch.max(prob, dim=0)

    conf = float(conf.item())

    if conf < 0.90:
        return None

    idx = int(label.item())
    disease_key = mapping.get(str(idx))

    if not disease_key:
        return None

    disease_clean = disease_key.replace("_", " ").capitalize()

    remedy = remedies_data.get(
        disease_key,
        {"symptoms": [], "natural": [], "chemical": [], "prevention": []}
    )

    return {
        "plant": plant_name,
        "disease": disease_clean,
        "confidence": conf,
        "severity": "High",
        "description": f"{disease_clean} detected on {plant_name}.",
        "symptoms": remedy["symptoms"],
        "natural": remedy["natural"],
        "chemical": remedy["chemical"],
        "prevention": remedy["prevention"]
    }

# =====================================================
# GROQ CLIENT
# =====================================================
GROQ_API_KEY = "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"
client = Groq(api_key=GROQ_API_KEY)

# =====================================================
# CHATBOT
# =====================================================
@app.post("/chatbot")
async def chatbot(data: dict = Body(...)):
    prompt_raw = data.get("prompt", "")
    prompt = prompt_raw.lower().strip()

    if not prompt:
        return {"error": "Prompt cannot be empty"}

    weather_words = ["weather", "temperature", "rain", "humidity",
                     "climate", "forecast", "sunrise", "sunset", "wind", "uv"]

    if any(w in prompt for w in weather_words):

        city = None
        for w in prompt_raw.split():
            if w and w[0].isupper() and w.isalpha():
                city = w
                break
        if not city:
            city = "Chennai"

        weather_data = await get_weather(city=city)

        return {
            "reply": f"🌤 Weather report for {city}",
            "weather": jsonable_encoder(weather_data)
        }

    res = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system",
             "content": "You are AgriBot — a helpful agriculture AI assistant."},
            {"role": "user", "content": prompt_raw}
        ],
        temperature=0.4,
        max_tokens=500
    )

    return {"reply": res.choices[0].message.content, "weather": None}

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

            if "results" not in geo:
                return {"error": "City not found"}

            lat = geo["results"][0]["latitude"]
            lon = geo["results"][0]["longitude"]

        if lat is None or lon is None:
            return {"error": "Provide city or lat/lon"}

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
# MAIN LEAF DETECTION + MODEL PREDICTION
# =====================================================
@app.post("/predict/agriculture")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read())).convert("RGB")

    # STEP 1 - Leaf check
    if not is_leaf_image(image):
        return {
            "plant": "Not a leaf",
            "disease": "No disease",
            "description": "🚫 This is not a leaf image. Upload a proper leaf photo.",
            "severity": "None",
            "confidence": 0
        }

    # STEP 2 - Run disease models
    results = []
    for plant, model in models_dict.items():
        r = run_model_strict(image, model, maps_dict[plant], plant)
        if r:
            results.append(r)

    if not results:
        return {
            "plant": "Unknown leaf",
            "disease": "Not supported",
            "description": "🌿 Leaf detected, but crop not recognized.",
            "severity": "None",
            "confidence": 0
        }

    return max(results, key=lambda x: x["confidence"])
