# GMAgent
The official implementation of **GMAgent: A Graph-oriented Multi-agent Collaboration Framework for Text-attributed Graph Analysis** (Accepted by TMLR 2025).

The core code has been provided in this repository.
A complete reproduction guide and additional scripts are being organized and will be uploaded (coming soon).

![framework](framework.svg)

## Requirements

Packages required to run GMAgent

```
pip install pyautogen
pip install "fschat[model_worker,webui]"
```


Other potentially required packages

```
pip install torch_geometric

pip install cogdl

git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```



