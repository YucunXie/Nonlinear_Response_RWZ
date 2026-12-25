from array import array
import json
from pathlib import Path

import numpy as np

SCHEMA = "rwz-bank-19"
PARITIES = "EO"

TABLES = {
    "source": ("terms",),
    "reduction": ("rules", "terms", "entries", "action", "block_image",
                  "state_image", "variable_image", "masters"),
    "classes": ("terms", "patterns", "own", "products", "flat", "child_nodes"),
    "stage": ("terms", "pieces", "ranges"),
}


def slots(mask):
    mask = int(mask)
    if mask < 0:
        raise ValueError("a slot set has a nonnegative mask")
    found = []
    while mask:
        bit = mask & -mask
        found.append(bit.bit_length() - 1)
        mask ^= bit
    return tuple(found)


def image_mask(mask, mapping):
    return sum(1 << mapping[i] for i in slots(mask))


def set_partitions(items):
    items = tuple(items)
    if not items:
        yield ()
        return
    first = items[0]
    for blocks in set_partitions(items[1:]):
        yield ((first,),) + blocks
        for i, block in enumerate(blocks):
            yield blocks[:i] + ((first,) + block,) + blocks[i + 1:]


def partition_masks(mask):
    for blocks in set_partitions(slots(mask)):
        if len(blocks) > 1:
            yield tuple(sum(1 << i for i in block) for block in blocks)


def mask_words(masks, nfree):
    if nfree < 0:
        raise ValueError("the number of free names is nonnegative")
    width = max(1, (nfree + 63) // 64)
    integers = map(int, masks)
    if width == 1:
        return np.asarray(array("Q", integers), dtype=np.uint64)
    data = bytearray()
    for mask in integers:
        data.extend(mask.to_bytes(8 * width, "little"))
    return np.frombuffer(data, "<u8").astype(np.uint64, copy=False)


def image_label(label, sigma):
    return "_".join(str(i) for i in sorted(sigma[int(j) - 1] + 1 for j in label.split("_")))


def image_name(name, sigma):
    kind, _, label = name.partition("_")
    return kind + "_" + image_label(label, sigma) if kind in ("lam", "nu") and label else name


class Program:
    def __init__(self, directory):
        directory = Path(directory)
        record = json.loads((directory / "program.json").read_text())
        self.constants = record["constants"]
        self.variables = record["variables"]
        self.op = np.load(directory / "op.npy", mmap_mode="r")
        self.a = np.load(directory / "a.npy", mmap_mode="r")
        self.b = np.load(directory / "b.npy", mmap_mode="r")
        self._columns = None
        self.prefetched = False

    def columns(self):
        if self._columns is None:
            op = np.ascontiguousarray(self.op, dtype=np.uint8)
            a = np.ascontiguousarray(self.a, dtype=np.uint64)
            b = np.ascontiguousarray(self.b, dtype=np.uint64)
            for col in (op, a, b):
                col.setflags(write=False)
            self._columns = (op, a, b)
        return self._columns


class Bank:
    def __init__(self, root, _descriptor=None):
        if isinstance(root, Bank):
            self.root = root.root
            self._descriptor = root._descriptor if _descriptor is None else _descriptor
        else:
            self.root = Path(root)
            self._descriptor = _descriptor

    @property
    def descriptor(self):
        if self._descriptor is None:
            meta = json.loads((self.root / "bank.json").read_text())
            if meta["schema"] != SCHEMA:
                raise ValueError("Incompatible bank format")
            installed = {}
            orders_dir = self.root / "orders"
            if orders_dir.is_dir():
                for order_dir in sorted(orders_dir.iterdir()):
                    if not order_dir.is_dir() or not order_dir.name.isdigit():
                        continue
                    order_n = int(order_dir.name)
                    for fam_dir in sorted(order_dir.iterdir()):
                        if (fam_dir.is_dir() and len(fam_dir.name) == order_n
                                and set(fam_dir.name) <= set(PARITIES)
                                and (fam_dir / "reduction.json").is_file()):
                            installed[fam_dir.name] = fam_dir.relative_to(self.root).as_posix()
            families = dict(sorted(installed.items(), key=lambda kv: (len(kv[0]), kv[0])))
            order = max((len(p) for p in families), default=0)
            self._descriptor = {"schema": meta["schema"], "order": order, "families": families}
        return self._descriptor

    def snapshot(self, parities=None):
        desc = self.descriptor
        if parities is None:
            return Bank(self.root, desc)
        selected = {parities} if isinstance(parities, str) else set(parities)
        inventory = desc["families"]
        if missing := selected - inventory.keys():
            raise ValueError(f"Missing bank families {sorted(missing)}. Available families are {sorted(inventory)}")
        families = {name: inventory[name] for name in sorted(selected)}
        return Bank(self.root, {**desc, "families": families})

    def families(self):
        result = {}
        for name in sorted(self.descriptor["families"], key=lambda p: (len(p), p)):
            result.setdefault(len(name), []).append(name)
        return result

    def family_dir(self, parities):
        rel = self.descriptor["families"].get(parities)
        if rel is None:
            return self.root / "orders" / str(len(parities)) / parities
        return self.root / (rel["path"] if isinstance(rel, dict) else rel)

    def _stem(self, kind, parity=None):
        return f"{kind}_{parity}" if kind == "source" else kind

    def program_path(self, parities, kind, parity=None):
        return self.family_dir(parities) / self._stem(kind, parity) / "program"

    def read_json(self, parities, kind, parity=None):
        stem = self._stem(kind, parity)
        return json.loads((self.family_dir(parities) / f"{stem}.json").read_text())

    def read(self, parities, kind, parity=None, mapped=()):
        fam = self.family_dir(parities)
        stem = self._stem(kind, parity)
        record = json.loads((fam / f"{stem}.json").read_text())
        subdir = fam / stem
        tables = {
            name: (np.load(subdir / f"{name}.npy", mmap_mode="r") if name in mapped
                   else np.load(subdir / f"{name}.npy").astype(np.int64, copy=False))
            for name in TABLES[kind]
        }
        return record, tables
