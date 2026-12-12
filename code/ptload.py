import zipfile, pickle, numpy as np
DT = {"HalfStorage": np.float16, "FloatStorage": np.float32, "LongStorage": np.int64, "IntStorage": np.int32, "BFloat16Storage": None}
def load(path):
    z = zipfile.ZipFile(path); names = z.namelist(); root = names[0].split('/')[0]
    class SS:  # storage stand-in
        def __init__(s, name): s.name = name
    class U(pickle.Unpickler):
        def find_class(s, mod, name):
            if mod == "torch._utils" and name == "_rebuild_tensor_v2":
                def f(storage, off, size, stride, *a):
                    arr = storage
                    if not size: return arr[off]
                    st = [x * arr.itemsize for x in stride]
                    return np.lib.stride_tricks.as_strided(arr[off:], shape=size, strides=st).copy()
                return f
            if mod == "torch" and name.endswith("Storage"): return name
            if mod == "collections" and name == "OrderedDict":
                import collections; return collections.OrderedDict
            return super().find_class(mod, name)
        def persistent_load(s, pid):
            _, typ, key, loc, n = pid
            dt = DT.get(typ if isinstance(typ, str) else typ.__name__)
            if dt is None:
                raw = np.frombuffer(z.read(f"{root}/data/{key}"), np.uint16).astype(np.uint32) << 16
                return raw.view(np.float32)
            return np.frombuffer(z.read(f"{root}/data/{key}"), dt)
    return U(z.open(f"{root}/data.pkl")).load()
