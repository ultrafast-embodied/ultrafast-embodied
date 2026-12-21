"""Static topology of the dummy camera only. Never reuse a user query or its answer."""
import hashlib, ctypes
import numpy as np


class FixedCamera:
    def __init__(self, g, mode=1):
        self.mode = mode
        self.fast = False
        if mode >= 2:
            template = g.processor.chat_template
            if isinstance(template, dict):
                template = template.get("default")
            self.signature = (
                hashlib.sha256(template.encode()).hexdigest()
                if isinstance(template, str)
                else None
            )
            self.fast = (
                self.signature
                == "ec66862fda57dc1aef90a21b2a0f64c18a280e2483206449bd251a73b8993101"
            )
            self.memcmp = ctypes.CDLL(None).memcmp
            self.memcmp.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
            self.memcmp.restype = ctypes.c_int
        self.g = g
        self.raw = getattr(g.tok, "backend_tokenizer", None) if mode >= 3 else None
        p = g.processor
        self.token = p.image_token
        self.bos = p.tokenizer.bos_token or p.tokenizer.eos_token
        self.original = np.ascontiguousarray(g.original, dtype=np.int32)
        image = p.image_processor(
            images=[g.blank("RGB", (512, 512))], return_tensors="pt"
        )
        self.fill = p.replace_image_token(image, 0)
        self.grid = image["image_grids"].tolist()
        if self.original.size != g.end:
            raise ValueError("invalid prefix")
        tokenized = np.asarray(g.tok(self.bos + self.fill)["input_ids"], dtype=np.int32)
        if not np.array_equal(tokenized, self.original):
            raise ValueError("unexpected image template")
        self.split = False
        if mode == 4 and self.fast and self.raw is not None:
            self.setup_split()

    def setup_split(self):
        import os, json
        from pathlib import Path
        from run import ground_prompt

        # The tokenizer splits a leading space with a letter sequence.
        # Use its pinned pre-tokenizer to establish both word boundaries.
        loc = Path(os.environ["MODEL_ROOT"]) / "Molmo2-8B" / "tokenizer.json"
        if not loc.exists():
            return
        payload = loc.read_bytes()
        if (
            hashlib.sha256(payload).hexdigest()
            != "95e80901c901584f416b8fd4349fd60022774b89ba4377626511f0562cc599f7"
        ):
            return
        expected = json.loads(payload)
        actual = json.loads(self.raw.to_str())
        if any(actual[k] != expected[k] for k in ("pre_tokenizer", "normalizer")):
            return
        if actual["model"].get("dropout") is not None:
            return
        if any("<" not in a["content"] for a in actual["added_tokens"]):
            return
        left, right = ground_prompt("DUMMY_WORD").split("DUMMY_WORD")
        if not left.endswith(": ") or not right.startswith(" Select "):
            return
        left = "<|im_start|>user\n" + left[:-1]
        right = right + "<|im_end|>\n<|im_start|>assistant\n"

        def encode(t):
            return self.raw.encode(t, add_special_tokens=False).ids

        before = encode(left)
        after = encode(right)
        if encode(left + " test" + right) != before + encode(" test") + after:
            return
        self.left = np.concatenate((self.original, np.asarray(before, dtype=np.int32)))
        self.right = np.asarray(after, dtype=np.int32)
        self.split = True

    def query(self, query):
        from run import ground_prompt

        s = query.strip()
        if (
            not self.split
            or not s
            or not s.isascii()
            or not s.isprintable()
            or "<" in s
            or ">" in s
            or self.raw.padding is not None
            or self.raw.truncation is not None
        ):
            return self.ids(ground_prompt(query))
        # Only the static developer template is pre-tokenized. Re-encode the entire query each time.
        middle = self.raw.encode(" " + s, add_special_tokens=False).ids
        ids = np.empty(len(self.left) + len(middle) + len(self.right), dtype=np.int32)
        ids[: len(self.left)] = self.left
        ids[len(self.left) : -len(self.right)] = middle
        ids[-len(self.right) :] = self.right
        return ids

    def restore(self, sh, idx):
        op, algo = self.move
        g = sh.g
        op(sh.r, g.kv[:, :, : g.end], g.prefix_views[idx], algo)

    def same(self, a, b):
        if (
            self.mode >= 2
            and type(a) is np.ndarray
            and type(b) is np.ndarray
            and a.shape == b.shape == (512, 512, 3)
            and a.dtype == b.dtype == np.uint8
            and a.flags.c_contiguous
            and b.flags.c_contiguous
        ):
            return self.memcmp(a.ctypes.data, b.ctypes.data, a.nbytes) == 0
        return np.array_equal(a, b)

    def ids(self, prompt):
        p = self.g.processor
        if "<" in prompt or ">" in prompt:
            return self.g._layout(512, 512, prompt)[0]
        if self.fast:
            # One user, one image, no style or subtitle. Exact pinned template only.
            suffix = (
                "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
            )
            if (
                self.raw is not None
                and self.raw.padding is None
                and self.raw.truncation is None
            ):
                seq = self.raw.encode(suffix, add_special_tokens=False).ids
            else:
                seq = self.g.tok(suffix, add_special_tokens=False)["input_ids"]
            result = np.empty(self.original.size + len(seq), dtype=np.int32)
            result[: self.original.size] = self.original
            result[self.original.size :] = seq
            return result
        text = p.apply_chat_template(
            [
                dict(
                    role="user",
                    content=[dict(type="text", text=prompt), dict(type="image")],
                )
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        if text.count(self.token) != 1:
            return self.g._layout(512, 512, prompt)[0]
        if not text.startswith(self.bos):
            text = self.bos + text
        # The last image marker is an atomic tokenizer token. No BPE merge
        # crosses the marker. Keep applying the real chat template per request.
        head, suffix = text.split(self.token)
        if head == self.bos:
            if (
                self.raw is not None
                and self.raw.padding is None
                and self.raw.truncation is None
            ):
                seq = self.raw.encode(suffix, add_special_tokens=False).ids
            else:
                seq = self.g.tok(suffix, add_special_tokens=False)["input_ids"]
            result = np.empty(self.original.size + len(seq), dtype=np.int32)
            result[: self.original.size] = self.original
            result[self.original.size :] = seq
            return result
        text = text.replace(self.token, self.fill)
        ids = np.asarray(self.g.tok(text)["input_ids"], dtype=np.int32)
        if not np.array_equal(ids[: self.g.end], self.original):
            return self.g._layout(512, 512, prompt)[0]
        return ids
