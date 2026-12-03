from tqdm import tqdm
import time

items = ["a", "b", "c", "d", "e"]

for item in tqdm(items, desc="Chunking", unit="file"):
    time.sleep(0.5)
