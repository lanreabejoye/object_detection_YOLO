import yaml


def load_config(config_path="config/default.yaml"):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

# option to save the config
def save_config(config, config_path="config/default.yaml"):
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    