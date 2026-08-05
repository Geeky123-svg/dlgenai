from fastapi import FastAPI
from pydantic import BaseModel
import torch, json
from huggingface_hub import hf_hub_download

# --- paste MCQTransformer class + tokenize()/build_input_ids() here ---

REPO_ID = "23f2000239/mcq-transformer-scratch"
vocab_path = hf_hub_download(REPO_ID, "vocab.json")
with open(vocab_path) as f:
    vocab = json.load(f)
model = MCQTransformer.from_pretrained(REPO_ID)
model.eval()

app = FastAPI()

class MCQInput(BaseModel):
    prompt: str
    options: list[str]  # [A, B, C, D, E]

@app.post("/predict")
def predict(data: MCQInput):
    all_ids, all_masks = [], []
    for opt in data.options:
        ids, mask = build_input_ids(data.prompt, opt, vocab)
        all_ids.append(ids)
        all_masks.append(mask)
    input_ids = torch.tensor([all_ids])
    attn_mask = torch.tensor([all_masks])
    with torch.no_grad():
        logits = model(input_ids, attn_mask)
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    return {"A": probs[0], "B": probs[1], "C": probs[2], "D": probs[3], "E": probs[4]}