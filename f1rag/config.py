"""Paths and settings. Secrets come from config.txt (Neo4j) and the environment / a git-ignored .env file (Groq)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
ARTIFACTS = os.path.join(ROOT, "artifacts")
LOG_DIR = os.path.join(ROOT, "logs")
CACHE_DIR = os.path.join(ROOT, ".cache")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

try:                                    # optional: GROQ_API_KEY=... in a .env file that is NOT committed
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass

# The data covers these seasons (Kaggle / Ergast release used in Milestones 1 and 2).
FIRST_SEASON, LAST_SEASON = 1950, 2024


def neo4j_config():
    """Read URI / USERNAME / PASSWORD / DATABASE from config.txt (same format as Milestone 2), env vars override."""
    cfg = {}
    path = os.environ.get("F1_CONFIG", os.path.join(ROOT, "config.txt"))
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line and "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    cfg[k.strip()] = v.strip()
    for k in ["URI", "USERNAME", "PASSWORD", "DATABASE"]:
        if os.environ.get(f"NEO4J_{k}"):
            cfg[k] = os.environ[f"NEO4J_{k}"]
    cfg.setdefault("URI", "bolt://localhost:7687")
    cfg.setdefault("USERNAME", "neo4j")
    cfg.setdefault("DATABASE", "neo4j")
    return cfg


# Language models compared (Groq free tier). Mixed families and sizes; override with F1_LLM_MODELS="id1,id2,...".
# (The Llama 3.x and Qwen 3 32B ids were retired from Groq by December 2026; these are the chat models it serves now.)
DEFAULT_MODELS = [
    "openai/gpt-oss-120b",       # OpenAI open-weight MoE, 117B (5.1B active)
    "qwen/qwen3.8-27b",          # Alibaba Qwen, 27B dense
    "openai/gpt-oss-20b",        # OpenAI open-weight MoE, 21B (3.6B active)
    "allam-2-7b",                # SDAIA ALLaM 2, 7B dense (small, 4k context)
]
LLM_MODELS = [m.strip() for m in os.environ.get("F1_LLM_MODELS", ",".join(DEFAULT_MODELS)).split(",") if m.strip()]


def groq_api_key():
    return os.environ.get("GROQ_API_KEY", "").strip()


# Embedding model for the neural intent classifier (ONNX through fastembed, no torch needed).
EMBED_MODEL = os.environ.get("F1_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
