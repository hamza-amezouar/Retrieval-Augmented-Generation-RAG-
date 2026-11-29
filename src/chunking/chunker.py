from src.chunking.recursivecharactertextsplitter import RecursiveCharacterTextSplitter
from src.chunking.fixsizestrategy import FixSize
from src.db.data_extractor import Read_Data_base
from pathlib import Path


# test data 
file_extractions = Read_Data_base('data/raw/vllm-0.10.1')
data = file_extractions.READ_DATA_BASE()
for k, v in data.items():
    if Path(k).suffix == '.py':
        print(f"python path is {k}")
    else:
        print(f"text path is {k}")
        print(v)