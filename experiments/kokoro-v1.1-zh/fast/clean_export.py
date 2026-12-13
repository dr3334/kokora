"""Normalize ORT 1.24.3's duplicated If initializers without touching packed offsets."""
from pathlib import Path
import argparse
import onnx


def dedup(graph):
    seen = {}
    duplicates = []
    for i, t in enumerate(graph.initializer):
        if t.name in seen:
            if t != seen[t.name]:
                raise ValueError(f"Conflicting initializer: {graph.name}/{t.name}")
            duplicates.append(i)
        else:
            seen[t.name] = t
    for index in reversed(duplicates):
        del graph.initializer[index]
    count = len(duplicates)
    for n in graph.node:
        for a in n.attribute:
            if a.type == a.GRAPH:
                count += dedup(a.g)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    model = onnx.load(args.source, load_external_data=False)
    print("Dropped identical initializer copies:", dedup(model.graph))
    with args.dest.open("xb") as f:
        f.write(model.SerializeToString())
