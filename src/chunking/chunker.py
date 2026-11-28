from itertools import zip_longest

from src.chunking.recursivecharactertextsplitter import RecursiveCharacterTextSplitte
from langchain_text_splitters import RecursiveCharacterTextSplitter



with open('/home/hamezoua/rag/text.txt', 'r') as f:
    text = f.read()

langchain_lang = RecursiveCharacterTextSplitter(chunk_size=6, add_start_index=True, chunk_overlap=0)
langchain_result = langchain_lang.create_documents([text], )

my_lang = RecursiveCharacterTextSplitte(6)
my_result = my_lang.split_text(text, ["\n\n","\n", " ", ""])

# print(langchain_result)
# exit()
print(my_result)
