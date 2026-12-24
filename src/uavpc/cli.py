"""Command-line utilities for quadrotor simulation data."""
import argparse
import json
from pathlib import Path

def _new_output(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError("Output already exists: "+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def main(argv=None):
    parser = argparse.ArgumentParser(prog="uavpc")
    parser.add_argument("--version", action="version", version="1.0.0")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("results", help="Read the published summary")
    inspect.add_argument("--root", type=Path, default=Path.cwd())
    demo = commands.add_parser("demo", help="Simulate ten hover steps")
    demo.add_argument("--output", required=True)
    verify = commands.add_parser("verify", help="Verify downloaded original scientific files")
    verify.add_argument("--root", required=True, type=Path)
    verify.add_argument("--manifest", required=True, type=Path)
    reproduce = commands.add_parser("reproduce", help="Recompute included saved-array example")
    reproduce.add_argument("--sample", type=Path, required=True)
    reproduce.add_argument("--output", required=True)
    predict = commands.add_parser("predict", help="Run a temporal-wind checkpoint")
    predict.add_argument("--sample", required=True, type=Path)
    predict.add_argument("--checkpoint", required=True, type=Path)
    predict.add_argument("--output", required=True)
    assets = commands.add_parser("artifacts", help="Download and verify versioned release assets")
    assets.add_argument("action", choices=["list", "fetch"])
    assets.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.json"))
    assets.add_argument("--bundle")
    assets.add_argument("--dest", type=Path, default=Path("data/external"))
    assets.add_argument("--extract", action="store_true")
    assets.add_argument("--extract-to", type=Path, help="Fresh common scientific extraction root")
    args = parser.parse_args(argv)
    if args.command in ("demo", "predict") and Path(args.output).suffix != ".npz":
        raise ValueError("Numerical outputs must explicitly end with .npz")
    if args.command == "results":
        print((args.root/"results/overview.json").read_text())
    elif args.command == "demo":
        import numpy as np
        from uavpc.dynamics import physics
        output = _new_output(args.output)
        state = np.zeros(17); state[2] = 1; state[6:10] = [0,0,0,1]; state[13:] = physics.HOVER_SPEED
        trajectory = physics.rollout(state, np.full((10,4), physics.HOVER_SPEED), np.zeros((10,3)))
        np.savez_compressed(output, states=trajectory)
        print(json.dumps({"scope":"numerical hover check","steps":10,"finite":bool(np.isfinite(trajectory).all())}))
    elif args.command == "verify":
        from uavpc.evaluation.results import verify_manifest
        if args.manifest.name.endswith(".jsonl.gz"):
            import gzip
            with gzip.open(args.manifest, "rt") as stream:
                failed = verify_manifest(args.root, {"files": (json.loads(line) for line in stream if line.strip())})
        else:
            if args.manifest.suffix == ".gz":
                import gzip
                with gzip.open(args.manifest, "rt") as stream:
                    catalog = json.load(stream)
            else:
                catalog = json.loads(args.manifest.read_text())
            failed = verify_manifest(args.root, catalog)
        print(json.dumps({"failed":failed,"status":"FAIL" if failed else "PASS"}))
        if failed: raise SystemExit(1)
    elif args.command == "reproduce":
        import numpy as np
        from uavpc.evaluation.results import endpoint_error
        output = _new_output(args.output)
        with np.load(args.sample, allow_pickle=False) as data:
            errors = endpoint_error(data["prediction"], data["truth"])
        output.write_text(json.dumps({"endpoint_m":errors.tolist(),"mean_endpoint_m":float(np.mean(errors))},indent=2)+"\n")
        print(output)
    elif args.command == "predict":
        import numpy as np
        import torch
        from uavpc.models.hybrid import HybridModel
        torch.set_num_threads(1)
        output = _new_output(args.output)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = HybridModel(checkpoint["architecture"], history_steps=checkpoint["history_steps"]).to(dtype=torch.float64)
        model.load_state_dict(checkpoint["model"]); model.eval()
        with np.load(args.sample, allow_pickle=False) as data, torch.no_grad():
            current, issued, history = [torch.as_tensor(data[k], dtype=torch.float64) for k in ["current","commands","history"]]
            prediction = model.forecast(current, issued, history).numpy()
        np.savez_compressed(output, prediction=prediction)
        print(json.dumps({"shape":list(prediction.shape),"model_id":checkpoint["model_id"]}))
    else:
        from uavpc.io.artifacts import fetch_bundle, extract
        manifest = json.loads(args.manifest.read_text())
        if args.action == "list":
            print(json.dumps([{k:r[k] for k in ["id","bytes","sha256"]} for r in manifest["assets"]],indent=2))
        else:
            chosen = [r for r in manifest["assets"] if r["id"] == args.bundle]
            if len(chosen) != 1 or not args.bundle or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in args.bundle):
                raise ValueError("Choose one exact bundle ID from artifacts list")
            path = fetch_bundle(chosen[0], args.dest)
            print(path)
            if args.extract or args.extract_to:
                item = chosen[0]
                index = args.manifest.parent / (item["id"] + ".json")
                from uavpc.io.artifacts import sha256
                if sha256(index) != item["index_sha256"]:
                    raise ValueError("Member index checksum mismatch")
                entries = json.loads(index.read_text(encoding="utf-8"))["files"]
                expected = {v["path"]: v for v in entries}
                if len(expected) != item["files"] or len(expected) != len(entries):
                    raise ValueError("Inconsistent member index")
                extract(path, args.extract_to or args.dest / (item["id"]+"-extracted"), expected)

if __name__ == "__main__":
    main()
