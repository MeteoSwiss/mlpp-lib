import os
from pathlib import Path

import pytest
import xarray as xr
import numpy as np

from mlpp_lib.datasets import DataLoader, Dataset, DataModule, sample_indices, subset
from mlpp_lib.model_selection import DataSplitter
from mlpp_lib.normalizers import DataTransformer
from .test_model_selection import ValidDataSplitterOptions

ZARR_MISSING = "zarr" not in xr.backends.list_engines()


class TestDataModule:

    features = ["coe:x1", "obs:x3", "dem:x4"]
    targets = ["obs:y1"]
    batch_dims = ["forecast_reference_time", "t", "station"]

    splitter_options = ValidDataSplitterOptions(time="lists", station="lists")
    splitter = DataSplitter(splitter_options.time_split, splitter_options.station_split)

    @pytest.fixture
    def data_transformer(self, features_dataset):
        data_transformer = DataTransformer()
        data_transformer.fit(features_dataset)
        return data_transformer

    @pytest.fixture  # https://docs.pytest.org/en/6.2.x/tmpdir.html
    def write_datasets_zarr(self, tmp_path, features_dataset, targets_dataset):
        features_dataset.to_zarr(tmp_path / "features.zarr", mode="w")
        targets_dataset.to_zarr(tmp_path / "targets.zarr", mode="w")

    @pytest.mark.skipif(ZARR_MISSING, reason="missing zarr")
    @pytest.mark.usefixtures("write_datasets_zarr")
    def test_setup_fit_default_fromfile(self, tmp_path: Path):
        dm = DataModule(
            self.features,
            self.targets,
            self.batch_dims,
            self.splitter,
            data_dir=tmp_path.as_posix() + "/",
        )
        dm.setup("fit")

    def test_setup_fit_default_fromds(self, features_dataset, targets_dataset):
        dm = DataModule(
            features_dataset,
            targets_dataset,
            self.batch_dims,
            self.splitter,
        )
        dm.setup("fit")

    @pytest.mark.skipif(ZARR_MISSING, reason="missing zarr")
    @pytest.mark.usefixtures("write_datasets_zarr")
    def test_setup_test_default_fromfile(self, tmp_path: Path, data_transformer):
        dm = DataModule(
            self.features,
            self.targets,
            self.batch_dims,
            self.splitter,
            data_dir=tmp_path.as_posix() + "/",
            normalizer=data_transformer,
        )
        dm.setup("test")

    @pytest.mark.skipif(ZARR_MISSING, reason="missing zarr")
    @pytest.mark.usefixtures("write_datasets_zarr")
    def test_setup_fit_thinning(self, tmp_path: Path):
        dm = DataModule(
            self.features,
            self.targets,
            self.batch_dims,
            self.splitter,
            data_dir=tmp_path.as_posix() + "/",
            thinning={"forecast_reference_time": 2},
        )
        dm.setup("fit")

    @pytest.mark.skipif(ZARR_MISSING, reason="missing zarr")
    @pytest.mark.usefixtures("write_datasets_zarr")
    def test_setup_fit_weights(self, tmp_path: Path):
        dm = DataModule(
            self.features,
            self.targets,
            self.batch_dims,
            self.splitter,
            data_dir=tmp_path.as_posix() + "/",
            sample_weighting=["coe:x1"],
        )
        dm.setup("fit")


class TestDataset:
    @pytest.fixture
    def dataset(self, features_dataset: xr.Dataset, targets_dataset: xr.Dataset):
        return Dataset.from_xarray_datasets(features_dataset, targets_dataset)

    @pytest.fixture
    def dataset_only_x(self, features_dataset: xr.Dataset):
        return Dataset.from_xarray_datasets(features_dataset)

    @pytest.fixture
    def coords(self, features_dataset):
        dims = list(features_dataset.dims)
        return {dim: features_dataset.coords[dim] for dim in dims}

    @pytest.fixture
    def dims(self, features_dataset):
        return list(features_dataset.dims)

    @pytest.fixture
    def features(self, features_dataset):
        return list(features_dataset.data_vars)

    @pytest.fixture
    def targets(self, targets_dataset):
        return list(targets_dataset.data_vars)

    def test_from_xarray_datasets(self, dataset, dims, coords, features, targets):
        assert dataset.x.shape == (
            *tuple(len(c) for c in coords.values()),
            len(features),
        )
        assert dataset.y.shape == (
            *tuple(len(c) for c in coords.values()),
            len(targets),
        )
        assert dataset.dims == [*dims, "v"]
        assert dataset.coords.keys() == coords.keys()
        assert [len(c) for c in dataset.coords] == [len(c) for c in coords]
        assert dataset.features == features
        assert dataset.targets == targets

    def test_from_xarray_datasets_only_x(self, dataset_only_x, dims, coords, features):
        assert dataset_only_x.x.shape == (
            *tuple(len(c) for c in coords.values()),
            len(features),
        )
        assert dataset_only_x.y is None
        assert dataset_only_x.dims == [*dims, "v"]
        assert dataset_only_x.coords.keys() == coords.keys()
        assert [len(c) for c in dataset_only_x.coords] == [len(c) for c in coords]
        assert dataset_only_x.features == features

    @pytest.mark.parametrize(
        "batch_dims",
        [
            ("forecast_reference_time", "t", "station"),
            ("forecast_reference_time", "station"),
        ],
        ids=lambda x: repr(x),
    )
    def test_stack(self, dataset, dims, coords, features, targets, batch_dims):
        ds = dataset.stack(batch_dims)
        event_dims = tuple(set(dims) - set(batch_dims))
        n_samples = np.prod([len(c) for d, c in coords.items() if d in batch_dims])
        assert ds.x.shape == (
            n_samples,
            *tuple(len(coords[d]) for d in event_dims),
            len(features),
        )
        assert ds.y.shape == (
            n_samples,
            *tuple(len(coords[d]) for d in event_dims),
            len(targets),
        )
        assert ds.dims == ["s", *event_dims, "v"]
        assert ds.coords.keys() == coords.keys()
        assert [len(c) for c in ds.coords] == [len(c) for c in coords]

    @pytest.mark.parametrize(
        "batch_dims",
        [
            ("forecast_reference_time", "t", "station"),
            ("forecast_reference_time", "station"),
        ],
        ids=lambda x: repr(x),
    )
    def test_stack_only_x(self, dataset_only_x, dims, coords, features, batch_dims):
        ds = dataset_only_x.stack(batch_dims)
        event_dims = tuple(set(dims) - set(batch_dims))
        n_samples = np.prod([len(c) for d, c in coords.items() if d in batch_dims])
        assert ds.x.shape == (
            n_samples,
            *tuple(len(coords[d]) for d in event_dims),
            len(features),
        )
        assert ds.y is None
        assert ds.dims == ["s", *event_dims, "v"]
        assert ds.coords.keys() == coords.keys()
        assert [len(c) for c in ds.coords] == [len(c) for c in coords]

    @pytest.mark.parametrize("drop_nans", [True, False], ids=lambda x: f"drop_nans={x}")
    def test_unstack(self, dataset, dims, coords, features, targets, drop_nans):
        batch_dims = ("forecast_reference_time", "t", "station")
        if drop_nans:
            ds = dataset.stack(batch_dims).drop_nans()
        else:
            ds = dataset.stack(batch_dims)

        ds = ds.unstack()
        assert ds.x.shape == (*tuple(len(c) for c in coords.values()), len(features))
        assert ds.y.shape == (*tuple(len(c) for c in coords.values()), len(targets))
        assert ds.dims == (*dims, "v")
        assert ds.coords.keys() == coords.keys()
        assert [len(c) for c in ds.coords] == [len(c) for c in coords]
        assert ds.features == features
        assert ds.targets == targets

    @pytest.mark.parametrize("drop_nans", [True, False], ids=lambda x: f"drop_nans={x}")
    def test_unstack_only_x(self, dataset_only_x, dims, coords, features, drop_nans):
        batch_dims = ("forecast_reference_time", "t", "station")
        if drop_nans:
            ds = dataset_only_x.stack(batch_dims).drop_nans()
        else:
            ds = dataset_only_x.stack(batch_dims)

        ds = ds.unstack()
        assert ds.x.shape == (*tuple(len(c) for c in coords.values()), len(features))
        assert ds.y is None
        assert ds.dims == (*dims, "v")
        assert ds.coords.keys() == coords.keys()
        assert [len(c) for c in ds.coords] == [len(c) for c in coords]
        assert ds.features == features

    def test_drop_nans(self, dataset, dims, coords, features, targets):
        batch_dims = ("forecast_reference_time", "t", "station")
        ds = dataset.stack(batch_dims).drop_nans()
        event_dims = tuple(set(dims) - set(batch_dims))
        n_samples = np.prod([len(c) for d, c in coords.items() if d in batch_dims])
        assert ds.x.shape == (
            ds.mask.sum(),
            *tuple(len(coords[d]) for d in event_dims),
            len(features),
        )
        assert ds.y.shape == (
            ds.mask.sum(),
            *tuple(len(coords[d]) for d in event_dims),
            len(targets),
        )
        assert len(ds.mask) == n_samples
        assert ds.dims == ["s", *event_dims, "v"]
        assert ds.coords.keys() == coords.keys()

    def test_drop_nans_only_x(self, dataset_only_x, dims, coords, features):
        batch_dims = ("forecast_reference_time", "t", "station")
        ds = dataset_only_x.stack(batch_dims).drop_nans()
        event_dims = tuple(set(dims) - set(batch_dims))
        n_samples = np.prod([len(c) for d, c in coords.items() if d in batch_dims])
        assert ds.x.shape == (
            ds.mask.sum(),
            *tuple(len(coords[d]) for d in event_dims),
            len(features),
        )
        assert ds.y is None
        assert len(ds.mask) == n_samples
        assert ds.dims == ["s", *event_dims, "v"]
        assert ds.coords.keys() == coords.keys()

    @pytest.mark.parametrize(
        "batch_dims",
        [
            ("forecast_reference_time", "t", "station"),
            ("forecast_reference_time", "station"),
        ],
        ids=lambda x: repr(x),
    )
    def test_dataset_from_predictions(self, dataset, batch_dims):
        n_samples = 3
        ds = dataset.stack(batch_dims)
        ds = ds.drop_nans()
        predictions = np.random.randn(n_samples, *ds.y.shape)
        ds_pred = ds.dataset_from_predictions(predictions, ensemble_axis=0)
        assert isinstance(ds_pred, xr.Dataset)
        assert ds_pred.sizes["realization"] == n_samples
        assert all([ds_pred.sizes[c] == ds.coords[c].size for c in ds.coords])
        assert list(ds_pred.data_vars) == ds.targets

    @pytest.mark.parametrize(
        "batch_dims",
        [
            ("forecast_reference_time", "t", "station"),
            ("forecast_reference_time", "station"),
        ],
        ids=lambda x: repr(x),
    )
    def test_dataset_from_predictions_only_x(self, dataset_only_x, batch_dims):
        n_samples = 3
        targets = ["obs:y1", "obs:y2"]
        ds = dataset_only_x.stack(batch_dims)
        # Note that here we do not drop nan, hence the mask is not created!
        predictions = np.random.randn(n_samples, *ds.x.shape[:-1], len(targets))
        ds_pred = ds.dataset_from_predictions(
            predictions, ensemble_axis=0, targets=targets
        )
        assert isinstance(ds_pred, xr.Dataset)
        assert ds_pred.sizes["realization"] == n_samples
        assert all([ds_pred.sizes[c] == ds.coords[c].size for c in ds.coords])
        assert list(ds_pred.data_vars) == targets


class _ArrayDataset:
    def __init__(self, n, with_weights=False):
        self.x = np.arange(n, dtype="float32")[:, None].repeat(3, axis=1)
        self.y = np.arange(n, dtype="float32")[:, None]
        self.w = np.ones(n, dtype="float32") if with_weights else None


@pytest.mark.parametrize("block_size", [1, 4])
@pytest.mark.parametrize("with_weights", [False, True])
def test_dataloader(block_size, with_weights):
    from mlpp_lib.datasets import DataLoader

    n, batch_size = 42, 8
    dataset = _ArrayDataset(n, with_weights)
    x_orig = dataset.x.copy()
    loader = DataLoader(dataset, batch_size=batch_size, block_size=block_size)
    assert len(loader) == loader.num_batches == int(np.ceil(n / batch_size))

    batches = [loader[i] for i in range(len(loader))]
    assert all(len(b) == (3 if with_weights else 2) for b in batches)
    assert all(isinstance(b[0], np.ndarray) for b in batches)
    ys = np.concatenate([b[1] for b in batches])[:, 0]
    # all samples are seen exactly once, and they are shuffled
    assert sorted(ys) == list(range(n))
    assert not np.array_equal(ys, np.arange(n))
    # x and y stay aligned
    xs = np.concatenate([b[0] for b in batches])
    np.testing.assert_array_equal(xs[:, 0], ys)
    # blocks keep their internal order
    if block_size > 1:
        full_blocks = ys[: (n // block_size) * block_size].reshape(-1, block_size)
        assert (np.diff(full_blocks, axis=1) == 1).all()
        assert (full_blocks[:, 0] % block_size == 0).all()
    # the dataset itself is not modified
    np.testing.assert_array_equal(dataset.x, x_orig)

    # a new permutation after each epoch
    loader.on_epoch_end()
    ys2 = np.concatenate([loader[i][1] for i in range(len(loader))])[:, 0]
    assert not np.array_equal(ys, ys2)

    with pytest.raises(IndexError):
        loader[len(loader)]


def test_dataloader_no_shuffle_and_fit():
    import keras

    from mlpp_lib.datasets import DataLoader

    dataset = _ArrayDataset(20)
    loader = DataLoader(dataset, batch_size=6, shuffle=False)
    ys = np.concatenate([loader[i][1] for i in range(len(loader))])[:, 0]
    np.testing.assert_array_equal(ys, np.arange(20))

    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(loss="mse", optimizer="sgd")
    history = model.fit(loader, epochs=2, verbose=0)
    assert len(history.history["loss"]) == 2


class TestDataLoader:

    @pytest.fixture
    def dataset(self):
        n = 1000
        x = np.arange(n * 2, dtype="float32").reshape(n, 2)
        y = np.arange(n, dtype="float32")[:, None]
        w = np.ones(n, dtype="float32")
        return Dataset(x, dims=["s", "v"], coords={}, y=y, w=w)

    @pytest.mark.parametrize("block_size", [1, 4])
    def test_sample_indices(self, block_size):
        rng = np.random.default_rng(0)
        idx = sample_indices(rng, 1002, 200, block_size)
        assert len(idx) == 200
        assert idx.max() < 1000  # no index from the incomplete last block
        blocks = idx.reshape(-1, block_size)
        assert np.all(np.diff(blocks[:, 0]) >= 0)
        assert np.all(blocks % block_size == np.arange(block_size))
        assert np.all(np.diff(blocks, axis=1) == 1)

    def test_sample_indices_without_replacement(self):
        rng = np.random.default_rng(0)
        idx = sample_indices(rng, 100, 1000, replace=False)
        assert np.array_equal(idx, np.arange(100))

    def test_random_batches(self, dataset):
        loader = DataLoader(dataset, batch_size=100, shuffle="batch", seed=1)
        x0 = dataset.x.copy()
        x, y, w = loader[0]
        assert x.shape == (100, 2) and y.shape == (100, 1) and w.shape == (100,)
        np.testing.assert_array_equal(x[:, 0], 2 * y[:, 0])  # rows stay aligned
        loader.on_epoch_end()
        np.testing.assert_array_equal(dataset.x, x0)  # no reshuffle of the data
        assert not np.array_equal(loader[0][0], x)
        x_again = DataLoader(dataset, batch_size=100, shuffle="batch", seed=1)[0][0]
        np.testing.assert_array_equal(x_again, x)

    def test_invalid_shuffle(self, dataset):
        with pytest.raises(ValueError):
            DataLoader(dataset, batch_size=100, shuffle="epoch")

    def test_subset(self, dataset):
        sub = subset(dataset, np.array([3, 5]))
        np.testing.assert_array_equal(sub.x, dataset.x[[3, 5]])
        np.testing.assert_array_equal(sub.y, dataset.y[[3, 5]])
        np.testing.assert_array_equal(sub.w, dataset.w[[3, 5]])
