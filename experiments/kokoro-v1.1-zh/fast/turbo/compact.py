"""Retain only the external ranges used by the arm64 acoustic prefix."""
from pathlib import Path
import argparse
import re
import onnx
from graphs import save, walk


def ranges(graph):
    refs={}
    graphs=[graph]+[a.g for n in walk(graph) for a in n.attribute if a.type==a.GRAPH]
    for g in graphs:
        for tensor in g.initializer:
            if not tensor.external_data:
                continue
            ext={v.key:v for v in tensor.external_data}
            if ext["location"].value!="packed.data" or ext.keys()-{"location","offset","length","prepacked_0"}:
                raise ValueError(tensor.name)
            pair=(int(ext["offset"].value),int(ext["length"].value))
            refs.setdefault(pair,[]).append((ext["offset"],"",""))
            packed=ext.get("prepacked_0")
            if packed:
                row=re.fullmatch(r"([^|]+\|)(\d+)(;(\d+);0)",packed.value)
                if not row:
                    raise ValueError(packed.value)
                key=(int(row[2]),int(row[4]))
                refs.setdefault(key,[]).append((packed,row[1],row[3]))
    if not refs:
        raise ValueError("Missing external data")
    return refs


def compact(model,old,out,raw=False):
    if (out/"ready.onnx").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    m=onnx.load(model,load_external_data=False)
    if raw:
        # ORT still calls PrePack before looking up a serialized entry.
        # Remove only those references; let ORT pack normally at load.
        gs=[m.graph]+[a.g for n in walk(m.graph) for a in n.attribute if a.type==a.GRAPH]
        for g in gs:
            for w in g.initializer:
                for i in reversed(range(len(w.external_data))):
                    if w.external_data[i].key=="prepacked_0":
                        del w.external_data[i]
    refs=ranges(m.graph)
    size=old.stat().st_size
    with old.open("rb") as src, (out/"packed.data").open("xb") as dst:
        end=0
        for (offset,length),entries in sorted(refs.items()):
            if offset<end or length<=0 or offset+length>size:
                raise ValueError((offset,length))
            src.seek(offset)
            block=src.read(length)
            if len(block)!=length:
                raise EOFError(old)
            dst.write(b"\0"*(-dst.tell()%4096))
            new=dst.tell()
            dst.write(block)
            for attr,prefix,suffix in entries:
                attr.value=prefix+str(new)+suffix
            end=offset+length
        print(f"arm64 external data: {len(refs)} ranges, {size:,} -> {dst.tell():,}")
    # Read back using rewritten protobuf ranges, including ORT's prepacked entries.
    save(m,out/"ready.onnx")
    after=onnx.load(out/"ready.onnx",load_external_data=False)
    with old.open("rb") as a,(out/"packed.data").open("rb") as b:
        for (offset,n),(new,count) in zip(sorted(refs),sorted(ranges(after.graph)),strict=True):
            a.seek(offset)
            b.seek(new)
            if count!=n or a.read(n)!=b.read(n):
                raise ValueError(f"External data changed at byte {offset}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("packed",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--raw",action="store_true",help="Let ORT prepack normally without a second static copy")
    a=p.parse_args()
    compact(a.model,a.packed,a.out,a.raw)
