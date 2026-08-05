import streamlit as st
import torch
import json
from huggingface_hub import hf_hub_download

REPO_ID = "/23f2000239/mcq-transformer-scratch"

@st.cache_resource
def load_model():
    vocab_path = hf_hub_download(REPO_ID, "vocab.json")
    with open(vocab_path) as f:
        vocab = json.load(f)
    model = MCQTransformer.from_pretrained(REPO_ID)  # paste your class def above this
    model.eval()
    return model, vocab

model, vocab = load_model()

st.title("MCQ Solver (Transformer from Scratch)")
prompt = st.text_input("Question")
a = st.text_input("Option A")
b = st.text_input("Option B")
c = st.text_input("Option C")
d = st.text_input("Option D")
e = st.text_input("Option E")

if st.button("Predict"):
    opts = [a, b, c, d, e]
    all_ids, all_masks = [], []
    for opt in opts:
        ids, mask = build_input_ids(prompt, opt, vocab)
        all_ids.append(ids)
        all_masks.append(mask)
    input_ids = torch.tensor([all_ids])
    attn_mask = torch.tensor([all_masks])
    with torch.no_grad():
        logits = model(input_ids, attn_mask)
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    st.bar_chart({opt: p for opt, p in zip(["A","B","C","D","E"], probs)})