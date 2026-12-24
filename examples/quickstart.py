"""python examples/quickstart.py ./my_images   (needs a running model)"""

import sys

from imowledge import Imowledge
from imowledge.export import export

kb = Imowledge("./imowledge_data", model="ollama:gemma4")
print(kb.add(sys.argv[1]))
for hit in kb.search("architecture"):
    print(hit.record.data["title"], "->", hit.record.image_path)
export(kb.images(), "graph.html")
