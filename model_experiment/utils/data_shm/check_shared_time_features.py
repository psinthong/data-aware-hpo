"""Self-check for TiDE's shared time features in SHM mode.

    cd model_experiment && python -m utils.data_shm.check_shared_time_features

Asserts that (1) the patched TiDE transform chain yields time features equal to
the unpatched chain while every series gets a view of the same buffer, (2) the
prediction path (is_train=False) still falls back to the original transform,
and (3) DataCacheActor.get_or_attach builds once, hits after, and drops the
attached value when its dataset is evicted. CPU only, a few seconds.
"""
import numpy as np
import ray

from utils.data_shm.cache_actor import DataCacheActor
from utils.data_shm.gluonts_dataset import (
    ShmGluonTSDataset,
    preprocess_to_shm,
    put_time_features,
)


def _apply(chain, dataset, is_train):
    return [dict(e) for e in chain.apply(dataset, is_train=is_train)]


def main() -> None:
    from gluonts.dataset.field_names import FieldName
    from gluonts.torch.model.tide import TiDEEstimator
    from gluonts.transform import AddTimeFeatures

    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    raw = np.random.default_rng(0).standard_normal((5, 3000))
    refs = preprocess_to_shm(raw, freq="min", start="2020-01-01")
    dataset = ShmGluonTSDataset(refs)
    est = TiDEEstimator(freq="min", prediction_length=24, context_length=48)

    expected = _apply(est.create_transformation(), dataset, is_train=True)
    expected_pred = _apply(est.create_transformation(), dataset, is_train=False)

    atf = next(t for t in est.create_transformation().transformations if isinstance(t, AddTimeFeatures))
    actor = DataCacheActor.remote(max_entries=1)
    ray.get(actor.get_or_load_shm.remote("k1", "unused", lambda _p: refs, {}))
    kwargs = {"add_time_features": atf, "start": refs.starts[0], "n_timesteps": refs.n_timesteps}
    first = ray.get(actor.get_or_attach.remote("k1", "tf", put_time_features, kwargs))
    second = ray.get(actor.get_or_attach.remote("k1", "tf", put_time_features, kwargs))
    assert not first["cache_hit"] and second["cache_hit"], (first, second)
    shared = ray.get(second["value"])
    assert not shared.flags.writeable

    ShmGluonTSDataset.patch_estimator_transforms(est, shared_time_features=(shared, refs.starts[0]))
    got = _apply(est.create_transformation(), dataset, is_train=True)
    for e, g in zip(expected, got):
        assert np.array_equal(e[FieldName.FEAT_TIME], g[FieldName.FEAT_TIME])
        # A view of the shared buffer (AsNumpyArray re-wraps it), never a copy.
        assert np.shares_memory(g[FieldName.FEAT_TIME], shared), "series got a private copy"
    got_pred = _apply(est.create_transformation(), dataset, is_train=False)
    for e, g in zip(expected_pred, got_pred):
        assert np.array_equal(e[FieldName.FEAT_TIME], g[FieldName.FEAT_TIME])
        assert not np.shares_memory(g[FieldName.FEAT_TIME], shared), "prediction path must not use the train-length array"

    # A second dataset evicts k1 (capacity 1); its attached value must go with it.
    ray.get(actor.get_or_load_shm.remote("k2", "unused", lambda _p: refs, {}))
    try:
        ray.get(actor.get_or_attach.remote("k1", "tf", put_time_features, kwargs))
        raise AssertionError("attach to an evicted dataset should fail")
    except ray.exceptions.RayTaskError as exc:
        assert "KeyError" in str(exc)

    ray.shutdown()
    print(f"OK: {len(got)} series share one {shared.shape} array; values match unpatched TiDE")


if __name__ == "__main__":
    main()
