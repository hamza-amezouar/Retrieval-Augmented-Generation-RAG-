class FixSize():
    def fixsize(max_size: int, text):
        docement = []
        chunks = ""
        for t in text:
            chunks += t
            if len(chunks) == max_size:
                docement.append(chunks)
                chunks = ""
        return docement