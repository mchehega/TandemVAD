import os


def load_config():
    return {"paths": {"qwen_model": os.environ["QWEN25_VL"]}}
