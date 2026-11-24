from src.chunking.recursivecharactertextsplitter import RecursiveCharacterTextSplitter


obj = RecursiveCharacterTextSplitter(MAX_SIZE=50, SEPARATORS=["\n\n","\n", " ", ""])

X = obj.split_text("hello\n\nhamza")
print(X)