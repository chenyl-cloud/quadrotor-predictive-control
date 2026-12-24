import json
import tarfile
import io
from pathlib import Path
import numpy as np
import pytest
from uavpc.dynamics import physics
from uavpc.evaluation.results import endpoint_error
from uavpc.io.artifacts import extract, sha256
from uavpc.cli import main

ROOT=Path(__file__).resolve().parents[1]

def test_hover_and_quaternion_sign():
    x=np.zeros(17);x[2]=1;x[6:10]=[0,0,0,1];x[13:]=physics.HOVER_SPEED
    y=physics.step(x,np.full(4,physics.HOVER_SPEED),np.zeros(3))
    np.testing.assert_allclose(y,x,atol=1e-12)
    x[6:10]*=-1
    np.testing.assert_allclose(physics.rotmat(x[6:10]),np.eye(3),atol=1e-15)

def test_original_numerical_fixture():
    with np.load(ROOT/"tests/fixtures/physics_reference.npz",allow_pickle=False) as d:
        y=physics.rollout(d["current"],d["commands"],d["wind"])
        np.testing.assert_allclose(y,d["prediction"],rtol=1e-11,atol=1e-12)

def test_real_prediction_endpoint(tmp_path):
    sample=ROOT/"data/samples/p5_prediction.npz"
    main(["reproduce","--sample",str(sample),"--output",str(tmp_path/"score.json")])
    result=json.loads((tmp_path/"score.json").read_text())
    expected=json.loads((ROOT/"data/samples/sample_provenance.json").read_text())
    np.testing.assert_allclose(result["mean_endpoint_m"],expected["mean_endpoint_m"],rtol=1e-12)
    with pytest.raises(FileExistsError):
        main(["reproduce","--sample",str(sample),"--output",str(tmp_path/"score.json")])

def test_reject_nonfinite():
    x=np.zeros((2,17));y=x.copy();y[0,0]=np.nan
    with pytest.raises(ValueError):endpoint_error(x,y)

def test_archive_escape(tmp_path):
    file=tmp_path/"bad.tar"
    with tarfile.open(file,"w") as t:
        info=tarfile.TarInfo("../outside");info.size=1;t.addfile(info,io.BytesIO(b"x"))
    with pytest.raises(ValueError):extract(file,tmp_path/"dest")
    assert not (tmp_path/"outside").exists()

def test_documented_results_and_model_count():
    results=json.loads((ROOT/"results/overview.json").read_text())
    assert results["phase02"]["reliability_gate"]=="FAIL"
    assert results["phase05"]["formal_training_runs"]==21
    assert len(json.loads((ROOT/"models/registry.json").read_text())["models"])==21

def test_split_bundle_reassembly_and_cache(tmp_path):
    from uavpc.io.artifacts import fetch_bundle
    import hashlib
    blobs=[b"first registered part",b"second registered part"]
    entries=[]
    for i,blob in enumerate(blobs):
        name="part"+str(i);(tmp_path/name).write_bytes(blob)
        entries.append({"filename":name,"sha256":hashlib.sha256(blob).hexdigest()})
    row={"filename":"combined.tar.gz","sha256":hashlib.sha256(b"".join(blobs)).hexdigest(),"parts":entries}
    target=fetch_bundle(row,tmp_path)
    assert target.read_bytes()==b"".join(blobs)
    assert fetch_bundle(row,tmp_path)==target

def test_npz_extension_cannot_bypass_overwrite_guard(tmp_path):
    (tmp_path/"sample.npz").write_bytes(b"keep")
    with pytest.raises(ValueError):
        main(["demo","--output",str(tmp_path/"sample")])
    assert (tmp_path/"sample.npz").read_bytes()==b"keep"

@pytest.mark.parametrize("json_lines", [False, True])
def test_gzip_scientific_catalog(tmp_path, json_lines):
    import gzip,hashlib
    root=tmp_path/"root";root.mkdir();(root/"array.bin").write_bytes(b"registered")
    catalog={"files":[{"path":"array.bin","sha256":hashlib.sha256(b"registered").hexdigest()}]}
    manifest=tmp_path/("catalog.jsonl.gz" if json_lines else "catalog.json.gz")
    with gzip.open(manifest,"wt") as f:
        if json_lines:
            for row in catalog["files"]:f.write(json.dumps(row)+"\n")
        else:json.dump(catalog,f)
    main(["verify","--root",str(root),"--manifest",str(manifest)])
    (root/"array.bin").write_bytes(b"changed")
    with pytest.raises(SystemExit):
        main(["verify","--root",str(root),"--manifest",str(manifest)])
