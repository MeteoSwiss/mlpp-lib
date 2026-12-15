import numpy as np
import pytest

from mlpp_lib import callbacks


class TestCallbacks(object):
    @pytest.fixture(autouse=True)
    def init_model(self, get_prob_model):
        n_features = 5
        n_samples = 1000
        x_train = np.random.randn(n_samples, n_features)
        y_train = np.random.randn(n_samples, 1)
        x_val = np.random.randn(int(n_samples * 0.2), n_features)
        y_val = np.random.randn(int(n_samples * 0.2), 1)
        self.train_data = (x_train, y_train)
        self.validation_data = (x_val, y_val)
        self.model = get_prob_model(n_features, 1)

    def _train_with_callback(self, custom_callback):
        return self.model.fit(
            *self.train_data,
            validation_data=self.validation_data,
            batch_size=128,
            epochs=1,
            verbose=0,
            callbacks=[custom_callback],
        )

    def test_EnsembleMetrics(self):
        custom_callback = callbacks.EnsembleMetrics(thresholds=[0, 1])
        custom_callback.add_validation_data(self.validation_data)
        res = self._train_with_callback(custom_callback)
        assert "val_ensstd" in res.history
        assert "val_crps" in res.history
        assert "val_crps_0" in res.history
        assert "val_crps_1" in res.history
        assert "val_bs_0" in res.history
        assert "val_bs_1" in res.history

        invalid = [k for k, v in res.history.items() if isinstance(v[0], np.float32)]
        assert not any(
            invalid
        ), f"Objects of type float32 are not JSON serializable: {invalid}"

    def test_EnsembleMetrics_batched(self):
        """Batched predictions give the same scores (up to sampling noise)."""
        import keras

        logs = {}
        for batch_size in (1_000_000, 17):
            custom_callback = callbacks.EnsembleMetrics(
                n_samples=2000, thresholds=[0], batch_size=batch_size
            )
            custom_callback.set_model(self.model)
            custom_callback.add_validation_data(self.validation_data)
            keras.utils.set_random_seed(0)
            logs[batch_size] = {}
            custom_callback.on_epoch_end(0, logs[batch_size])
        for key, value in logs[17].items():
            np.testing.assert_allclose(value, logs[1_000_000][key], rtol=3e-2)

    @pytest.mark.parametrize("n_val", [1, 50])
    def test_EnsembleMetrics_multi_output(self, get_prob_model, n_val):
        """Scores are computed on the first variable, also for a single sample."""
        model = get_prob_model(5, 2)
        custom_callback = callbacks.EnsembleMetrics(thresholds=[0])
        custom_callback.set_model(model)
        custom_callback.add_validation_data(
            (np.random.randn(n_val, 5), np.random.randn(n_val, 2))
        )
        logs = {}
        custom_callback.on_epoch_end(0, logs)
        assert np.isfinite(logs["val_crps"])

    def test_TimeHistory(self):
        custom_callback = callbacks.TimeHistory()
        res = self._train_with_callback(custom_callback)
        assert "epoch_time" in res.history
