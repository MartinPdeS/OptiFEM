"""Fix the result format independently of the current writer."""

import numpy as np
import pytest
import OptiFEM as fem


def test_results_contract(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "field.h5"
    # Construct the reference layout directly so reader and writer cannot drift together.
    with h5py.File(path, "x") as file:
        file.attrs.update(schema="optifem-results/1", complete=True)
        file.create_dataset("metadata", data=np.frombuffer(b'{"case":1}', dtype=np.uint8), chunks=True)
        file.create_group("frames")
        field = file.create_group("fields").create_dataset("power", data=[2.5], chunks=True)
        field.attrs.update(unit="W", location="sample")
    with fem.ResultStore(path) as reader:
        assert reader.validate() == {"case": 1}
        assert reader["power"][0] == 2.5
    output = tmp_path / "output.h5"
    with fem.ResultStore(output, create=True) as writer:
        writer.mesh([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
        writer.put("temperature", [290, 300, 310], unit="K", location="node")
    with h5py.File(output, "r+") as file:
        assert file.attrs["schema"] == "optifem-results/1" and file.attrs["complete"]
        assert file["points"].attrs["unit"] == "m"
        field = file["fields/temperature"]
        assert field.attrs["unit"] == "K" and field.attrs["location"] == "node"
        field.attrs["location"] = "cell"
    with fem.ResultStore(output) as reader, pytest.raises(ValueError, match="lengths"):
        reader.validate()
    with h5py.File(output, "r+") as file:
        del file["frames"]
    with pytest.raises(ValueError, match="Incomplete"):
        fem.ResultStore(output)
