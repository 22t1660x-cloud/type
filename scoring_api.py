# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Dict, Any

import torch
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

# ========= Models =========
# 多言語SBERT（意味類似）
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# 多言語NLI（忠実性/網羅性）※ SentencePiece/Protobuf不要の軽量系
NLI_MODEL = "joeddav/xlm-roberta-large-xnli"

# 起動時に一度だけロード
emb_model = SentenceTransformer(EMB_MODEL)
nli_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL, use_fast=False)
nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
nli_model.eval()

# ラベルIDの取得
label2id = {lbl.lower(): i for i, lbl in nli_model.config.id2label.items()}
ENTAIL_ID = label2id.get("entailment", 2)



app = FastAPI(title="AI Summary Grader", version="1.0.0")

# ← ここをあなたの状況に合わせて
ALLOWED_ORIGINS = [
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:8788",  # 同一オリジンで配信する場合も一応
    "http://127.0.0.1",
    "http://localhost",
    "null",  # ← HTMLをダブルクリック（file://）で開くなら必要
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,   # 開発中は ["*"] でもOK（ただし allow_credentials=False）
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🔧 保険：プリフライトの明示許可（なくても良いが、環境差で安定）
@app.options("/score")
def _options_score():
    return Response(status_code=200)

# すでにある @app.post("/score") や @app.get("/health") はそのまま

# ========= Utils =========
def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(util.cos_sim(a, b).cpu().numpy()[0, 0])

def nli_entail_prob(premise: str, hypothesis: str) -> float:
    """ P(entailment) in [0,1] for premise -> hypothesis """
    inputs = nli_tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = nli_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
    return float(probs[0, ENTAIL_ID].cpu().numpy())

def rouge_l_char_f1(ref: str, hyp: str) -> float:
    """ 文字ベースの ROUGE-L F1（日本語でも安定） """
    A, B = list(ref), list(hyp)
    m, n = len(A), len(B)
    if m == 0 or n == 0:
        return 0.0
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(1, m+1):
        ai = A[i-1]
        row_i = dp[i]
        row_prev = dp[i-1]
        for j in range(1, n+1):
            if ai == B[j-1]:
                row_i[j] = row_prev[j-1] + 1
            else:
                row_i[j] = row_i[j-1] if row_i[j-1] > row_prev[j] else row_prev[j]
    lcs = dp[m][n]
    prec = lcs / n
    rec  = lcs / m
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)

def redundancy_bigram_rate(text: str) -> float:
    """ 要約内の重複バイグラム率（高いほど冗長） """
    chars = list(text)
    if len(chars) < 2:
        return 0.0
    bigrams = [chars[i] + chars[i+1] for i in range(len(chars)-1)]
    total = len(bigrams)
    uniq = len(set(bigrams))
    return max(0.0, 1.0 - (uniq / total)) if total else 0.0

def length_ratio(summary: str, source: str) -> float:
    return 0.0 if len(source) == 0 else len(summary) / len(source)

def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))

# ========= Scoring =========
@dataclass
class ScoreWeights:
    w_sim: float = 0.45
    w_rouge: float = 0.25
    w_faith: float = 0.15
    w_cover: float = 0.10
    w_redund: float = 0.05  # as (1 - redundancy)

WEIGHTS = ScoreWeights()

def composite_score(source: str, summary: str) -> Dict[str, Any]:
    # Embedding similarity（グローバルモデルを再利用：高速）
    emb_src = emb_model.encode([source], convert_to_tensor=True, normalize_embeddings=True)
    emb_sum = emb_model.encode([summary], convert_to_tensor=True, normalize_embeddings=True)
    sim = clamp01((cosine_sim(emb_src, emb_sum) + 1) / 2)  # [-1,1] → [0,1]

    # NLI（忠実性/網羅性）
    faith = clamp01(nli_entail_prob(premise=source,   hypothesis=summary))
    cover = clamp01(nli_entail_prob(premise=summary, hypothesis=source))

    # Overlap & redundancy
    rouge = clamp01(rouge_l_char_f1(source, summary))
    redund = clamp01(redundancy_bigram_rate(summary))

    # 長さペナルティ（短すぎ/長すぎを軽く抑制）
    r = length_ratio(summary, source)
    brevity = 1.0
    if r < 0.15:
        brevity = max(0.5, r / 0.15)
    elif r > 0.6:
        brevity = max(0.6, 1.0 - (r - 0.6))

    base = (
        WEIGHTS.w_sim   * sim +
        WEIGHTS.w_rouge * rouge +
        WEIGHTS.w_faith * faith +
        WEIGHTS.w_cover * cover +
        WEIGHTS.w_redund* (1.0 - redund)
    )
    final = clamp01(base) * brevity * 100.0

    return {
        "final_score": round(final, 2),
        "components": {
            "semantic_similarity": round(sim, 4),
            "rouge_l_char_f1": round(rouge, 4),
            "faithfulness_entail_prob": round(faith, 4),
            "coverage_entail_prob": round(cover, 4),
            "redundancy_bigram_rate": round(redund, 4),
            "length_ratio_summary_to_source": round(r, 4),
            "brevity_penalty": round(brevity, 4),
        },
        "weights": WEIGHTS.__dict__,
    }

# ========= API =========
class ScoreRequest(BaseModel):
    source: str
    summary: str

@app.post("/score")
def score(req: ScoreRequest) -> Dict[str, Any]:
    src = (req.source or "").strip()
    summ = (req.summary or "").strip()
    if not src:
        return {"error": "source is empty"}
    if not summ:
        return {"error": "summary is empty"}
    return composite_score(src, summ)

@app.get("/health")
def health():
    return {"ok": True, "emb_model": EMB_MODEL, "nli_model": NLI_MODEL}
