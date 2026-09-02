import json
import yaml
import types

def load_object(dct):
    return types.SimpleNamespace(**dct)

def load_config(config_path, section=None):
    with open(config_path, "r") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
        cfg = json.loads(json.dumps(cfg), object_hook=load_object)

    if section is not None:
        if not hasattr(cfg, section):
            raise KeyError(f"Section '{section}' not found in config: {config_path}")
        return getattr(cfg, section)

    return cfg

def read_json(json_path):
    data = json.load(open(json_path, "r"))
    return data