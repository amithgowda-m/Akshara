import warnings

# urllib3 warns on import when a SOCKS proxy variable is set; spawned wiki workers repeat it.
warnings.filterwarnings("ignore", message="SOCKS support in urllib3")
