"""The part of the published fit that one height range needs, read from the open bucket."""
import io, json, pickletools, sys, urllib.request, zipfile; import numpy as np
U = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/segments/20260926044226-spiral-output-generation-19/mesh/spiral-fit/checkpoint_autosave.ckpt"; got = [0]
def part(a, b):
    for i in range(4):
        try:
            d = urllib.request.urlopen(urllib.request.Request(U, headers={"Range": f"bytes={a}-{b-1}"}), timeout=120).read(); assert len(d) == b - a; got[0] += b - a; return d
        except Exception as e: err = e
    raise err
n = int(urllib.request.urlopen(urllib.request.Request(U, method="HEAD"), timeout=60).headers["Content-Length"])
class Far(io.RawIOBase):
    p = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = o if w == 0 else self.p + o if w == 1 else n + o; return self.p
    def readinto(self, b):
        k = min(len(b), n - self.p); d = part(self.p, self.p + k) if k > 0 else b""; b[:len(d)] = d; self.p += len(d); return len(d)
z = zipfile.ZipFile(io.BufferedReader(Far(), 1 << 20)); I = {i.filename.split("/", 1)[1]: i for i in z.infolist()}; print("checkpoint", round(n / 1e9, 2), "GB,", len(I), "parts"); ops = [(o.name, a) for o, a, _ in pickletools.genops(z.read(I["data.pkl"]))]
def start(key):
    i = I["data/" + key]; assert i.compress_type == 0; h = part(i.header_offset, i.header_offset + 30); return i.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little"), i.file_size
def storage(name):
    k = next(j for j, (o, a) in enumerate(ops) if a == name); return next(a for o, a in ops[k + 1:k + 30] if "UNICODE" in o and isinstance(a, str) and a.isdigit())
o = {}; Z0, Z1 = int(sys.argv[1]), int(sys.argv[2]); LO, HI = 3840, 17910
for name, shape, dt in (("dr_per_winding_logit", (), "<f4"), ("linear_logits", (293, 2, 2), "<f4"), ("flow_field._lr_num_phi", (16,), "<i8"), ("flow_field._hr_num_phi", (100,), "<i8"), ("flow_field._lr_offsets", (17,), "<i8"), ("flow_field._hr_offsets", (101,), "<i8"), ("flow_field.flows.0", (2, 3, 73, 755), "<f4"), ("gap_expander_params.winding_first_logit_idx", (144,), "<f4")):
    a, size = start(storage(name)); assert size == int(np.prod(shape)) * np.dtype(dt).itemsize, (name, size, shape); o[name] = np.frombuffer(part(a, a + size), dt).reshape(shape)
for name, shape in (("flow_field.flows.1", (2, 3, 439, 31103)), ("gap_expander_params.logits", (1, 1, 586, 43427))):
    a, size = start(storage(name)); assert size == int(np.prod(shape)) * 4, (name, size); r0 = max(0, int((Z0 - LO) / (HI - LO) * (shape[2] - 1)) - 3); r1 = min(shape[2], int((Z1 - LO) / (HI - LO) * (shape[2] - 1)) + 5); row = shape[3] * 4; plane = shape[2] * row
    o[name] = np.stack([np.frombuffer(part(a + k * plane + r0 * row, a + k * plane + r1 * row), "<f4").reshape(r1 - r0, shape[3]) for k in range(shape[0] * shape[1])]).reshape(shape[0], shape[1], r1 - r0, shape[3]); o[name + ".first_row"] = r0; o[name + ".rows"] = shape[2]
np.savez(sys.argv[3], **o); print({k: np.shape(v) for k, v in o.items()}, "| fetched", round(got[0] / 1e6), "MB")
