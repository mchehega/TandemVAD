import os


def load_config():
    return {"paths": {"qwen_model": os.getenv("QWEN25_VL")}}
