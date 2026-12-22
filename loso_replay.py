"""Seçili LOSO alt kümelerini geçici dizinde yeniden eğiterek denetle."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import numpy as np
import loso_train


def replay(out, component):
    selected = {"1358","1358_7895"}
    schedule = loso_train.schedule
    def subset(df):
        return (item for item in schedule(df) if item[0] in selected)
    with TemporaryDirectory() as tmp, patch.object(loso_train,"schedule",subset):
        loso_train.train(Path(tmp),component)
        for tag in sorted(selected):
            name = f"{component}_{tag}.npz"
            with np.load(out/name) as old,np.load(Path(tmp)/name) as new:
                for k in ["train","test"]:
                    np.testing.assert_array_equal(old[k],new[k])
                print(name,"max absolute difference",np.max(abs(old["z"]-new["z"])),flush=True)
                np.testing.assert_allclose(old["z"],new["z"],atol=1e-5,rtol=1e-5)


if __name__=="__main__":
    replay(Path(sys.argv[1]),sys.argv[2])
