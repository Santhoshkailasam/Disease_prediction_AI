from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="saifalnaser/plant-disease-efficientnet",
    filename="pytorch_model.bin"
)

config_path = hf_hub_download(
    repo_id="saifalnaser/plant-disease-efficientnet",
    filename="config.json"
)

label_path = hf_hub_download(
    repo_id="saifalnaser/plant-disease-efficientnet",
    filename="label2id.json"
)

print("Model downloaded:", model_path)
print("Config:", config_path)
print("Labels:", label_path)
