"""Check all canvas/API pairs without a ComfyUI install, torch or model files."""
from itertools import combinations
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import UUID

import nodes


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
QUANTS = {"int4": "INT4-ConvRot", "nvfp4": "NVFP4", "w4a8": "W4A8-ConvRot", "int8": "INT8-ConvRot"}
STOCK_WIDGETS = {
    "LoadImage": ["image", "upload"],
    "CreateVideo": ["fps", "bit_depth", "color_space", "chroma_subsampling", "codec"],
    "SaveVideo": ["filename_prefix", "format", "format.codec", "codec"],
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def templates():
    for mode in ("t2v", "i2v", "r2v"):
        if mode != "r2v":
            yield mode, mode, "INT4-ConvRot", 640, 352
        for quant in QUANTS.values():
            for width, height in ((848, 480), (1280, 720)):
                yield f"MAGI-2_{quant}_{height}p_{mode.upper()}", mode, quant, width, height


def widget_order(node):
    kind = node["type"]
    if kind in STOCK_WIDGETS:
        return STOCK_WIDGETS[kind]
    # Read the real widget declarations without querying installed checkpoints.
    with patch.object(nodes, "_choices", return_value=(["auto"],)):
        fields = nodes.NODE_CLASS_MAPPINGS[kind].INPUT_TYPES()
    ports = {p["name"] for p in node["inputs"]}
    # Older graphs omit optional sockets that were added after export.
    order = [k for k in fields["required"] if k not in ports]
    order.extend(k for k, spec in fields.get("optional", {}).items()
                 if k not in ports and (isinstance(spec[0], list) or spec[0] in ("BOOLEAN", "INT", "FLOAT", "STRING")))
    # Historical exports predate the optional keep_cache widget.
    if kind == "MAGI2ModelLoader" and "keep_cache" not in node["widgets_values_named"]:
        order.remove("keep_cache")
    # Historical exports predate the optional ck_attention widget.
    if kind in ("MAGI2Sampler", "MAGI2BatchSampler") and "ck_attention" not in node["widgets_values_named"]:
        order.remove("ck_attention")
    if "seed" in order:
        order.insert(order.index("seed") + 1, "control_after_generate")
    return order


class WorkflowTests(unittest.TestCase):
    def test_sol_attention_node_contract(self):
        self.assertEqual(nodes.NODE_DISPLAY_NAME_MAPPINGS["MAGI2SolAttention"],
                         "MAGI-2 Sol Attention")
        fields = nodes.NODE_CLASS_MAPPINGS["MAGI2SolAttention"].INPUT_TYPES()["required"]
        self.assertEqual(set(fields), {"tau", "extra_tokens", "min_tokens", "keep_audio_text"})
        for sampler in ("MAGI2Sampler", "MAGI2BatchSampler"):
            optional = nodes.NODE_CLASS_MAPPINGS[sampler].INPUT_TYPES()["optional"]
            self.assertEqual(optional["sol_attention"][0], "MAGI2_SOL_ATTENTION")

    def test_comfyui_template_discovery(self):
        # ComfyUI treats every JSON directly inside examples/ as a canvas.
        names = {name for name, *_ in templates()}
        self.assertEqual({p.stem for p in EXAMPLES.glob("*.json")}, names)
        self.assertEqual({p.stem for p in (EXAMPLES / "api").glob("*.json")}, {f"{n}_api" for n in names})

    def test_examples(self):
        seen = {"uuid": set(), "seed": set(), "prompt": set(), "filename": set()}
        for name, mode, quant, width, height in templates():
            with self.subTest(template=name):
                graph = read(EXAMPLES / f"{name}.json")
                api = read(EXAMPLES / "api" / f"{name}_api.json")
                self.check_pair(graph, api, mode, quant)
                sampler = api["4"]["inputs"]
                self.assertEqual((sampler["width"], sampler["height"]), (width, height))
                self.assertEqual((sampler["seconds"], sampler["fps"], sampler["steps"]), (5.0, 12.5, 16))
                self.assertEqual(api["1"]["inputs"], {
                    "experts_per_batch": 0, "token_chunk": 0, "prefetch": True,
                    "fast_grouped_mm": True, "ram_cache_gb": -1, "vram_cache_gb": -1,
                })
                self.assertIs(api["2"]["inputs"]["keep_cache"], False)
                self.assertEqual(api["3"]["inputs"]["text_encoder"], "auto")
                self.assertEqual(api["5"]["inputs"]["tile_size"], 256)
                self.assertGreater(sampler["seed"], 0)
                if mode == "i2v":
                    self.assertEqual(api["8"]["inputs"]["image"], "aviator.png")
                if name == "i2v":
                    self.assertEqual(sampler["seed"], 2026)
                values = {
                    "uuid": UUID(graph["id"]), "seed": sampler["seed"],
                    "prompt": api["3"]["inputs"]["prompt"].strip(),
                    "filename": api["7"]["inputs"]["filename_prefix"],
                }
                for key, value in values.items():
                    self.assertTrue(value, key)
                    self.assertNotIn(value, seen[key], key)
                    seen[key].add(value)

    def test_published_renders(self):
        clips = read(EXAMPLES / "data" / "gallery.json")["clips"]
        videos = [p.relative_to(ROOT).with_suffix("").as_posix() for p in EXAMPLES.rglob("*.mp4")]
        self.assertCountEqual([c["base"] for c in clips], videos)
        for clip in clips:
            with self.subTest(clip=clip["id"]):
                graph = read(ROOT / (clip["base"] + "-workflow.json"))
                api = read(ROOT / (clip["base"] + "-api.json"))
                self.check_pair(graph, api, clip["mode"], QUANTS[clip["format"]])
                for key in ("width", "height", "fps", "steps", "seed"):
                    self.assertEqual(api["4"]["inputs"][key], clip[key], key)

    def check_pair(self, graph, api, mode, quant):
        by_id = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(len(by_id), len(graph["nodes"]))
        self.assertEqual(set(api), {str(i) for i, n in by_id.items() if n["type"] != "MarkdownNote"})
        self.check_links(graph, by_id, api)
        self.check_layout(by_id)
        self.assertEqual(api["2"]["inputs"]["model"], f"MAGI-2-{quant}")
        sampler = api["4"]["inputs"]
        width, height, fps = (sampler[k] for k in ("width", "height", "fps"))
        self.assertIs(nodes.MAGI2Sampler.VALIDATE_INPUTS(width, height, fps), True)
        self.assertIs(nodes.MAGI2Decode.VALIDATE_INPUTS(tile_size=api["5"]["inputs"]["tile_size"]), True)
        self.assertEqual(by_id[4]["widgets_values_named"]["control_after_generate"], "fixed")
        self.assertEqual(by_id[6]["widgets_values_named"]["fps"], fps)
        self.assertEqual(api["6"]["inputs"]["audio"], ["5", 1])
        self.assertEqual(api["6"]["inputs"]["fps"], ["5", 2])
        self.assertEqual(api["7"]["inputs"]["format"], "mp4")
        self.assertEqual(api["7"]["inputs"]["format.codec"], "auto")
        stop = {"t2v": 8, "i2v": 10, "r2v": 12}[mode]
        self.assertEqual(set(api), {str(i) for i in range(1, stop)})
        self.assertEqual("first_frame" in sampler, mode == "i2v")
        self.assertEqual("ref_latents" in sampler, mode == "r2v")
        self.assertEqual("references" in api["3"]["inputs"], mode == "r2v")
        if mode == "r2v":
            self.assertEqual(sampler["ref_latents"], ["11", 0])
            self.assertEqual(api["10"]["inputs"], {"image": ["8", 0], "image_2": ["9", 0]})
            for dest in ("3", "11"):
                self.assertEqual(api[dest]["inputs"]["references"], ["10", 0])
            for idx, image in enumerate(("aviator.jpg", "fox.jpg"), 1):
                self.assertEqual(api[str(7 + idx)]["inputs"]["image"], image)
                self.assertTrue((EXAMPLES / "media" / image).is_file())
                self.assertIn(f"ref_{idx}", api["3"]["inputs"]["prompt"])
        if mode == "i2v":
            self.assertEqual(sampler["first_frame"], ["9", 0])
            frame = api["9"]["inputs"]
            self.assertEqual(frame["image"], ["8", 0])
            self.assertEqual((frame["width"], frame["height"]), (width, height))
            self.assertIs(nodes.MAGI2EncodeFrame.VALIDATE_INPUTS(width=width, height=height), True)
            self.assertTrue((EXAMPLES / "media" / api["8"]["inputs"]["image"]).is_file())

    def check_links(self, graph, by_id, api):
        links = {link[0]: link[1:] for link in graph["links"]}
        self.assertEqual(len(links), len(graph["links"]))
        used = []
        emitted = []
        for key, op in api.items():
            n = by_id[int(key)]
            self.assertEqual(n["type"], op["class_type"])
            named = n["widgets_values_named"]
            order = widget_order(n)
            self.assertEqual(set(named), set(order), key)
            self.assertEqual(n["widgets_values"], [named[k] for k in order], key)
            if n["type"] in nodes.NODE_CLASS_MAPPINGS:
                cls = nodes.NODE_CLASS_MAPPINGS[n["type"]]
                self.assertEqual(tuple(p["type"] for p in n["outputs"]), cls.RETURN_TYPES)
            for slot, out in enumerate(n["outputs"]):
                for link in out["links"] or []:
                    emitted.append(link)
                    self.assertEqual(links[link][:2], [n["id"], slot])
            # Upload buttons and seed controls are frontend-only. Wires override widget values.
            expected = {k: v for k, v in named.items() if k not in ("upload", "control_after_generate")}
            for slot, port in enumerate(n["inputs"]):
                link = port["link"]
                if link is None:
                    with patch.object(nodes, "_choices", return_value=(["auto"],)):
                        fields = nodes.NODE_CLASS_MAPPINGS[n["type"]].INPUT_TYPES()
                    self.assertEqual(fields["optional"][port["name"]][0], port["type"])
                    continue
                used.append(link)
                source, output, target, dest, kind = links[link]
                self.assertEqual((target, dest, kind), (n["id"], slot, port["type"]))
                out = by_id[source]["outputs"][output]
                self.assertEqual(out["type"], kind)
                expected[port["name"]] = [str(source), output]
            self.assertEqual(op["inputs"], expected, key)
        self.assertCountEqual(used, links.keys())
        self.assertCountEqual(emitted, links.keys())

    def check_layout(self, by_id):
        # Allow room above each node for its title bar.
        for a, b in combinations(by_id.values(), 2):
            self.assertTrue(any(
                first["pos"][axis] + first["size"][axis] + gap <= second["pos"][axis]
                for first, second in ((a, b), (b, a)) for axis, gap in ((0, 0), (1, 32))
            ), f"Overlapping nodes {a['id']} and {b['id']}")
