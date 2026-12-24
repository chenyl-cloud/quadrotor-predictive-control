import os
from pathlib import Path
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from uavpc.models.hybrid import HybridModel
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.p5
def test_frozen_model_matches_real_control_prediction():
    weight=Path(os.environ.get("UAVPC_TEST_CHECKPOINT","models/weights/instant-seed7101.pt"))
    if not weight.is_file():
        pytest.skip("Download the model bundle and set UAVPC_TEST_CHECKPOINT")
    torch.set_num_threads(1)
    d=torch.load(weight,map_location="cpu",weights_only=True)
    model=HybridModel(d["architecture"],history_steps=d["history_steps"]).to(dtype=torch.float64)
    model.load_state_dict(d["model"]);model.eval()
    with np.load(ROOT/"data/samples/p5_inference.npz",allow_pickle=False) as f,torch.no_grad():
        y=model.forecast(*(torch.tensor(f[k],dtype=torch.float64) for k in ["current","commands","history"])).numpy()
        np.testing.assert_allclose(y,f["expected_prediction"],atol=1e-10,rtol=1e-10)
