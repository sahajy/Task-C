from sentence_transformers import SentenceTransformer, util
import torch

model = SentenceTransformer("intfloat/e5-small-v2")

sentences = [
    "That is a happy person",
    "That is a happy dog",
    "That is a very happy person",
    "Today is a sunny day"
]
passages = [f"passage: {s}" for s in sentences]
sentence_embeddings = model.encode(passages, convert_to_tensor=True)
query = "A joyful individual"
query_embedding = model.encode(f"query: {query}", convert_to_tensor=True)
scores = util.cos_sim(query_embedding, sentence_embeddings)[0]
best_idx = torch.argmax(scores).item()

print("Query:", query)
print("Best matching sentence:", sentences[best_idx])
print("Score:", float(scores[best_idx]))