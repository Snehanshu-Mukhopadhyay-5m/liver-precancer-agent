from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = Path("data/chroma_db")
COLLECTION_NAME = "hepatology_guidelines"
EMBED_MODEL = "all-MiniLM-L6-v2"

SEED_GUIDELINES: list[dict[str, str]] = [
    {
        "id": "hcc_surveillance_cirrhosis",
        "title": "Cirrhosis & HCC Surveillance Escalation",
        "topic": "cirrhosis,stage_3_4,surveillance",
        "text": (
            "Patients with bridging fibrosis or cirrhosis (histologic Stage 3-4) carry elevated "
            "hepatocellular carcinoma (HCC) risk and generally warrant structured hepatology review, "
            "baseline alpha-fetoprotein (AFP) assessment, and 6-month cross-sectional surveillance."
        ),
    },
    {
        "id": "albi_apri_reserve",
        "title": "ALBI & APRI Hepatic Reserve Interpretation",
        "topic": "albi,apri,biomarkers",
        "text": (
            "Albumin-Bilirubin (ALBI) and AST-to-Platelet Ratio Index (APRI) contextualize synthetic "
            "liver reserve and fibrosis likelihood. Rising bilirubin, falling albumin, or elevated "
            "prothrombin time alongside clinical signs (ascites, encephalopathy) require urgent specialist triage."
        ),
    },
    {
        "id": "ct_lesion_correlation",
        "title": "CT Lesion Segmentation Correlation",
        "topic": "ct_vision,lesion,followup",
        "text": (
            "Automated CT segmentation masks highlight candidate hepatic lesions for radiologist review. "
            "Any positive lesion probability or non-zero tumor-to-liver ratio requires multiphasic contrast "
            "CT/MRI correlation and multidisciplinary tumor-board verification before intervention."
        ),
    },
    {
        "id": "partial_panel_caution",
        "title": "Incomplete Lab Panel Uncertainty Rule",
        "topic": "missing_data,calibration,safety",
        "text": (
            "When observational lab panels omit coagulation, platelet, or physical-exam fields, "
            "model probabilities carry higher epistemic uncertainty. Request a complete hepatology "
            "panel and repeat LFTs before finalizing staging decisions."
        ),
    },
]


class GuidelineRAGTool:
    """Tool 3: Local ChromaDB retriever for grounded clinical triage notes."""

    def __init__(
        self,
        persist_dir: str | Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
    ):
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embed_fn,
        )
        self._ensure_seeded()

    def _ensure_seeded(self) -> None:
        if self.collection.count() > 0:
            return
        self.collection.add(
            ids=[doc["id"] for doc in SEED_GUIDELINES],
            documents=[doc["text"] for doc in SEED_GUIDELINES],
            metadatas=[
                {"title": doc["title"], "topic": doc["topic"]} for doc in SEED_GUIDELINES
            ],
        )

    def retrieve(self, query: str, n_results: int = 3) -> list[dict[str, Any]]:
        results = self.collection.query(query_texts=[query], n_results=n_results)
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        ids = results.get("ids", [[]])[0]
        dists = results.get("distances", [[]])[0]

        hits = []
        for doc_id, text, meta, dist in zip(ids, docs, metas, dists):
            hits.append(
                {
                    "id": doc_id,
                    "title": (meta or {}).get("title", doc_id),
                    "distance": round(float(dist), 4),
                    "excerpt": text,
                }
            )
        return hits