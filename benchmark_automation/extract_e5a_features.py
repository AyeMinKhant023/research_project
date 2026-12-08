#!/usr/bin/env python3
"""
Extract and Save E5a Feature Vectors (.npz) on Raspberry Pi 5
============================================================
Extracts all 2,500 CIFAR-10 embeddings (`client1_data`) on real Pi 5 hardware
for both backbones (MobileNetV1, InceptionV3) and both modes (CPU4, EdgeTPU),
saves compressed `.npz` archives to `response/E5a/{model}/{mode}_features.npz`,
and computes CPU4 vs. EdgeTPU numerical similarity metrics.
"""

import argparse
import base64
import json
import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RESPONSE_E5A_DIR = os.path.join(PROJECT_ROOT, "response", "E5a")
sys.path.insert(0, SCRIPT_DIR)

from run_cifar10_v2_benchmarks import (
    BACKBONES,
    DEFAULT_DATA_DIR,
    DEFAULT_PI_PASS,
    DEFAULT_PI_PYTHON,
)
from run_e5a_offline import scp_from_pi, ssh_run


def main():
    parser = argparse.ArgumentParser(description="Extract and save E5a .npz feature files from Pi 5")
    parser.add_argument("--pi_host", default="ayeminkhant@172.20.10.4")
    parser.add_argument("--pi_pass", default=DEFAULT_PI_PASS)
    parser.add_argument("--pi_python", default=DEFAULT_PI_PYTHON)
    args = parser.parse_args()

    files_meta = []
    comparisons = []

    for model_key in ["mobilenet", "inception_v3"]:
        cfg = BACKBONES[model_key]
        model_dir = os.path.join(RESPONSE_E5A_DIR, model_key)
        os.makedirs(model_dir, exist_ok=True)

        loaded = {}
        for mode_label, model_path_key in [("CPU4", "cpu_model"), ("EdgeTPU", "edgetpu_model")]:
            print(f"\n=== Extracting E5a Features: {model_key} | {mode_label} ===", flush=True)
            remote_npz = f"/tmp/e5a_{model_key}_{mode_label}_features.npz"
            local_npz = os.path.join(model_dir, f"{mode_label}_features.npz")
            is_etpu = mode_label == "EdgeTPU"

            py_snippet = f"""
import os, sys, time, numpy as np
sys.path.insert(0, os.getcwd())
import fl_client

data_dir = "{DEFAULT_DATA_DIR}"
model_path = os.path.expanduser("{cfg[model_path_key]}")
is_edgetpu = {repr(is_etpu)}

image_paths, labels, label_map = fl_client.get_image_paths(data_dir)
t_load0 = time.time()
if is_edgetpu:
    from pycoral.utils.edgetpu import make_interpreter
    interp = make_interpreter(model_path)
    interp.allocate_tensors()
else:
    from tflite_runtime.interpreter import Interpreter
    interp = Interpreter(model_path=model_path, num_threads=4)
    interp.allocate_tensors()
t_load = time.time() - t_load0

t_ext0 = time.time()
embeddings = fl_client.extract_embeddings(image_paths, interp, is_edgetpu=is_edgetpu).astype(np.float32)
t_ext = time.time() - t_ext0

class_names = np.array([label_map[i] for i in range(len(label_map))])
rel_paths = np.array([os.path.relpath(p, data_dir) for p in image_paths])
labels_arr = np.array(labels, dtype=np.int64)

np.savez_compressed(
    "{remote_npz}",
    embeddings=embeddings,
    labels=labels_arr,
    class_names=class_names,
    image_paths=rel_paths,
)
sz_mb = os.path.getsize("{remote_npz}") / (1024.0 * 1024.0)
print(f"[NPZ_SAVED] shape={{embeddings.shape}} dtype={{embeddings.dtype}} load_s={{t_load:.3f}} ext_s={{t_ext:.3f}} size_mb={{sz_mb:.3f}}")
"""
            b64 = base64.b64encode(py_snippet.encode("utf-8")).decode("ascii")
            remote_cmd = (
                f"cd ~/research_project/flower_project/federated_learning && "
                f"echo {b64} | base64 -d | {args.pi_python} -u"
            )
            pi_out, exit_code = ssh_run(args.pi_host, args.pi_pass, remote_cmd, timeout=700)
            print(pi_out.strip(), flush=True)
            if exit_code != 0:
                print(f"ERROR extracting {model_key} {mode_label} (exit={exit_code})", file=sys.stderr)
                sys.exit(1)

            ok = scp_from_pi(args.pi_host, args.pi_pass, remote_npz, local_npz, timeout=120)
            if not ok or not os.path.exists(local_npz):
                print(f"ERROR SCP downloading {remote_npz}", file=sys.stderr)
                sys.exit(1)

            ssh_run(args.pi_host, args.pi_pass, f"rm -f {remote_npz}", timeout=20)

            d = np.load(local_npz)
            emb = d["embeddings"]
            lbl = d["labels"]
            assert emb.dtype == np.float32, f"Unexpected dtype {emb.dtype}"
            assert not np.isnan(emb).any() and not np.isinf(emb).any(), "NaN/Inf in embeddings!"
            sz_mb = os.path.getsize(local_npz) / (1024.0 * 1024.0)
            loaded[mode_label] = (emb, lbl)

            files_meta.append({
                "model": model_key,
                "mode": mode_label,
                "path": f"{model_key}/{mode_label}_features.npz",
                "shape": list(emb.shape),
                "dtype": str(emb.dtype),
                "size_MB": round(sz_mb, 3),
                "keys": list(d.files),
            })
            print(f"  Verified local {local_npz}: shape={emb.shape}, dtype={emb.dtype}, size={sz_mb:.3f} MB", flush=True)

        e_cpu, l_cpu = loaded["CPU4"]
        e_etpu, l_etpu = loaded["EdgeTPU"]
        assert np.array_equal(l_cpu, l_etpu), f"Label mismatch for {model_key}!"

        diff = np.abs(e_cpu - e_etpu)
        mean_abs_diff = float(np.mean(diff))
        max_abs_diff = float(np.max(diff))
        rmse = float(np.sqrt(np.mean((e_cpu - e_etpu) ** 2)))

        norms = np.linalg.norm(e_cpu, axis=1) * np.linalg.norm(e_etpu, axis=1)
        cos_sims = np.sum(e_cpu * e_etpu, axis=1) / np.maximum(norms, 1e-12)
        mean_cos_sim = float(np.mean(cos_sims))
        min_cos_sim = float(np.min(cos_sims))

        comp = {
            "model": model_key,
            "num_samples": int(e_cpu.shape[0]),
            "feature_dim": int(e_cpu.shape[1]),
            "mean_abs_diff": round(mean_abs_diff, 6),
            "max_abs_diff": round(max_abs_diff, 6),
            "rmse": round(rmse, 6),
            "mean_cosine_similarity": round(mean_cos_sim, 6),
            "min_cosine_similarity": round(min_cos_sim, 6),
        }
        comparisons.append(comp)
        print(f"  Compare {model_key}: {comp}", flush=True)

    out_json = os.path.join(RESPONSE_E5A_DIR, "E5a_feature_comparison.json")
    with open(out_json, "w") as f:
        json.dump({"files": files_meta, "comparisons": comparisons}, f, indent=2)
    print(f"\n[DONE] Saved comparison JSON to {out_json}")


if __name__ == "__main__":
    main()
