from inspect import getmembers, isclass

import numpy as np
import pytest
import tensorflow as tf
from tensorflow_probability import distributions as tfd

from mlpp_lib import losses
from mlpp_lib import probabilistic_layers


LAYERS = [obj[0] for obj in getmembers(probabilistic_layers, isclass)]


def crps_closed_form_gaussian(obs, mu, sigma):
    loc = (obs - mu) / sigma
    phi = 1.0 / np.sqrt(2.0 * np.pi) * tf.math.exp(-tf.math.square(loc) / 2.0)
    Phi = 0.5 * (1.0 + tf.math.erf(loc / np.sqrt(2.0)))
    crps_closed_form = tf.math.sqrt(tf.math.square(sigma)) * (
        loc * (2.0 * Phi - 1.0) + 2 * phi - 1.0 / tf.math.sqrt(np.pi)
    )
    return crps_closed_form


def test_crps_energy():
    batch_size = 100
    tf.random.set_seed(1234)
    mu = tf.zeros((batch_size, 1))
    sigma = tf.ones((batch_size, 1))
    fct_dist = tfd.Normal(loc=mu, scale=sigma)
    fct_dist = tfd.Independent(fct_dist, reinterpreted_batch_ndims=1)
    fct_dist.shape = fct_dist.batch_shape + fct_dist.event_shape
    obs = tf.zeros((batch_size, 1))

    result = losses.crps_energy(obs, fct_dist)
    good_result = crps_closed_form_gaussian(obs, mu, sigma)

    np.testing.assert_allclose(
        tf.reduce_mean(result), tf.reduce_mean(good_result), atol=1e-2
    )


def test_crps_energy_ensemble():
    batch_size = 100
    tf.random.set_seed(1234)
    mu = tf.zeros((batch_size, 1))
    sigma = tf.ones((batch_size, 1))
    fct_dist = tfd.Normal(loc=mu, scale=sigma)
    fct_ensemble = fct_dist.sample(1000)
    obs = tf.zeros((batch_size, 1))

    result = losses.crps_energy_ensemble(obs, fct_ensemble)
    good_result = crps_closed_form_gaussian(obs, mu, sigma)

    np.testing.assert_allclose(
        tf.reduce_mean(result), tf.reduce_mean(good_result), atol=1e-2
    )


@pytest.mark.parametrize("layer", LAYERS)
def test_weighted_crps_layers(layer):
    event_shape = (1,)
    batch_shape = (10,)
    event_size = event_shape[0]
    layer_class = getattr(probabilistic_layers, layer)
    prob_layer = layer_class(event_size)
    y_pred_dist = prob_layer(
        np.random.random(batch_shape + (layer_class.params_size(event_size),))
    )
    loss = losses.WeightedCRPSEnergy(threshold=0, reduction="none")
    result = loss(tf.zeros(batch_shape + event_shape), y_pred_dist)
    assert result.shape == batch_shape + event_shape


def test_weighted_crps_dtypes():
    """Test various input data types"""

    tf.random.set_seed(1234)
    loss = losses.WeightedCRPSEnergy(threshold=1)
    y_pred_dist = tfd.Normal(loc=tf.zeros((3, 1)), scale=tf.ones((3, 1)))
    y_pred_ens = y_pred_dist.sample(100)
    y_true = tf.zeros((3, 1))

    # prediction is TFP distribution
    tf.random.set_seed(42)
    result = loss(y_true, y_pred_dist)
    assert tf.is_tensor(result)
    assert result.dtype == "float32"
    tf.random.set_seed(42)
    np.testing.assert_allclose(result, loss(y_true.numpy(), y_pred_dist))

    # prediction is TF tensor
    result = loss(y_true, y_pred_ens)
    assert tf.is_tensor(result)
    assert result.dtype == "float32"
    np.testing.assert_allclose(result, loss(y_true.numpy(), y_pred_ens))

    # prediction is numpy array
    result = loss(y_true, y_pred_ens.numpy())
    assert tf.is_tensor(result)
    assert result.dtype == "float32"
    np.testing.assert_allclose(result, loss(y_true.numpy(), y_pred_ens.numpy()))


def test_weighted_crps_high_threshold():
    """Using a very large threshold should set the loss to zero"""
    tf.random.set_seed(1234)
    loss = losses.WeightedCRPSEnergy(threshold=1e6)
    fct_dist = tfd.Normal(loc=tf.zeros((3, 1)), scale=tf.ones((3, 1)))
    obs = tf.zeros((3, 1))
    result = loss(obs, fct_dist)
    assert result == 1e-7


def test_weighted_crps_no_reduction():
    """Passing reduction='none' should return a loss value per sample"""
    tf.random.set_seed(1234)
    loss = losses.WeightedCRPSEnergy(threshold=0, reduction="none")
    fct_dist = tfd.Normal(loc=tf.zeros((3, 1)), scale=tf.ones((3, 1)))
    obs = tf.zeros((3, 1))
    result = loss(obs, fct_dist)
    assert result.shape == obs.shape


def test_weighted_crps_zero_sample_weights():
    """Passing an array of all zeros as sample weights set the total loss to zero"""
    tf.random.set_seed(1234)
    loss = losses.WeightedCRPSEnergy(threshold=0)
    fct_dist = tfd.Normal(loc=tf.zeros((3, 1)), scale=tf.ones((3, 1)))
    obs = tf.zeros((3, 1))
    sample_weights = tf.zeros((3, 1))
    result = loss(obs, fct_dist, sample_weight=sample_weights)
    assert result == 0


def test_multiscale_crps_layer():
    event_shape = (1,)
    batch_shape = (10,)
    event_size = event_shape[0]
    layer_class = getattr(probabilistic_layers, "IndependentGamma")
    prob_layer = layer_class(event_size)
    y_pred_dist = prob_layer(
        np.random.random(batch_shape + (layer_class.params_size(event_size),))
    )
    loss = losses.MultiScaleCRPSEnergy(threshold=0, scales=[1, 2], reduction="none")
    result = loss(tf.zeros(batch_shape + event_shape), y_pred_dist)
    assert result.shape == batch_shape + event_shape


def test_multiscale_crps_array():
    event_shape = (1,)
    batch_shape = (10,)
    event_size = event_shape[0]
    layer_class = getattr(probabilistic_layers, "IndependentGamma")
    prob_layer = layer_class(event_size)
    y_pred_dist = prob_layer(
        np.random.random(batch_shape + (layer_class.params_size(event_size),))
    )
    y_pred = y_pred_dist.sample(3)
    loss = losses.MultiScaleCRPSEnergy(threshold=0, scales=[1, 2], reduction="none")
    result = loss(tf.zeros(batch_shape + event_shape), y_pred)
    assert result.shape == batch_shape + event_shape


def test_energy_score():
    n_events, n_dims = 10, 3
    loss = losses.EnergyScore(reduction=tf.keras.losses.Reduction.NONE)
    fct_dist = tfd.MultivariateNormalDiag(
        loc=tf.zeros((n_events, n_dims)),
        scale_diag=tf.ones((n_events, n_dims)),
    )
    obs = tf.zeros((n_events, n_dims))
    result = loss(obs, fct_dist)
    assert tf.is_tensor(result)
    assert result.dtype == "float32"
    assert result.shape == obs.shape[0]


@pytest.mark.parametrize(
    "metric, scaling, weights",
    (
        ["mae", "standard", None],
        ["crps_energy", "minmax", None],
        ["mse", None, [1.0, 1.5]],
    ),
)
def test_multivariate_loss(metric, scaling, weights):

    tf.random.set_seed(1234)
    loss = losses.MultivariateLoss(metric, scaling, weights)

    if getattr(loss.metric, "loss_type", None) == "probabilistic":
        dist = tfd.Normal(loc=tf.zeros((3, 2)), scale=tf.ones((3, 2)))
        fct = tfd.Independent(dist, reinterpreted_batch_ndims=1)
        fct.shape = (*fct.batch_shape, *fct.event_shape)
    else:
        fct = tf.random.normal((3, 2))

    obs = tf.random.normal((3, 2))

    result = loss(obs, fct).numpy()

    assert isinstance(result, np.float32)


def test_binary_loss_dtypes():
    """Test various input data types"""
    tf.random.set_seed(1234)
    loss = losses.BinaryClassifierLoss(threshold=1)
    y_pred_dist = tfd.Normal(loc=tf.zeros((3, 1)), scale=tf.ones((3, 1)))
    y_pred_ens = y_pred_dist.sample(100)
    y_true = tf.zeros((3, 1))

    # prediction is TFP distribution
    tf.random.set_seed(42)
    result = loss(y_true, y_pred_dist)
    assert tf.is_tensor(result)
    assert result.dtype == "float32"
    tf.random.set_seed(42)
    np.testing.assert_allclose(result, loss(y_true.numpy(), y_pred_dist))

    # prediction is TF tensor
    result = loss(y_true, y_pred_ens)
    assert tf.is_tensor(result)
    assert result.dtype == "float32"
    np.testing.assert_allclose(result, loss(y_true.numpy(), y_pred_ens))

    # prediction is numpy array
    result = loss(y_true, y_pred_ens.numpy())
    assert tf.is_tensor(result)
    assert result.dtype == "float32"
    np.testing.assert_allclose(result, loss(y_true.numpy(), y_pred_ens.numpy()))


def test_combined_loss():
    """"""
    loss_specs = [
        {"BinaryClassifierLoss": {"threshold": 1}, "weight": 0.7},
        {"WeightedCRPSEnergy": {"threshold": 0.1}, "weight": 0.1},
    ]

    combined_loss = losses.CombinedLoss(loss_specs)
    y_pred_dist = tfd.Normal(loc=tf.zeros((3, 1)), scale=tf.ones((3, 1)))
    y_true = tf.zeros((3, 1))

    # prediction is TFP distribution
    tf.random.set_seed(42)
    result = combined_loss(y_true, y_pred_dist)
    assert tf.is_tensor(result)
    assert result.dtype == "float32"


def test_combined_loss_sample_weights():
    """A single combined loss equals the loss itself, with and without sample weights."""
    y_true = tf.constant([[1.0], [8.0], [0.5]])
    y_pred_dist = tfd.Normal(loc=tf.constant([[2.0], [3.0], [0.0]]), scale=tf.ones((3, 1)))
    spec = {"WeightedCRPSEnergy": {"threshold": 0.5, "n_samples": 5000}}
    single = losses.WeightedCRPSEnergy(threshold=0.5, n_samples=5000)
    combined = losses.CombinedLoss([{**spec, "weight": 2.0}])
    for sample_weight in [None, tf.constant([1.0, 0.0, 0.0]), tf.constant([0.0, 1.0, 3.0])]:
        tf.random.set_seed(42)
        expected = single(y_true, y_pred_dist, sample_weight=sample_weight)
        tf.random.set_seed(42)
        result = combined(y_true, y_pred_dist, sample_weight=sample_weight)
        np.testing.assert_allclose(result, 2.0 * expected, rtol=1e-5)


def test_combined_loss_per_sample():
    """Losses of different per-sample shapes add up per sample, without broadcasting."""
    y_true = tf.zeros((4, 1))
    y_pred_dist = tfd.Normal(loc=tf.ones((4, 1)), scale=tf.ones((4, 1)))
    combined = losses.CombinedLoss(
        [
            {"BinaryClassifierLoss": {"threshold": 1}, "weight": 0.7},
            {"WeightedCRPSEnergy": {"threshold": 0.1}, "weight": 0.1},
        ]
    )
    # BinaryClassifierLoss returns (batch,), WeightedCRPSEnergy (batch, 1)
    result = combined.call(y_true, y_pred_dist)
    assert result.shape == (4,)


def test_combined_loss_config():
    loss_specs = [
        {"WeightedCRPSEnergy": {"threshold": 0.1}, "weight": 0.5},
        {"WeightedCRPSEnergy": {"threshold": 5.0}, "weight": 1.0},
    ]
    combined = losses.CombinedLoss(loss_specs, name="combined")
    restored = losses.CombinedLoss.from_config(combined.get_config())
    assert restored.weights == [0.5, 1.0]
    assert [loss.threshold for loss in restored.losses] == [0.1, 5.0]


def test_combined_loss_fit_with_sample_weights():
    from mlpp_lib.models import fully_connected_network

    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 3)).astype("float32")
    y = (x[:, :1] + rng.normal(size=(64, 1))).astype("float32")
    weights = rng.uniform(size=64).astype("float32")
    model = fully_connected_network(
        (3,), 1, hidden_layers=[8], probabilistic_layer="IndependentNormal"
    )
    combined = losses.CombinedLoss(
        [
            {"WeightedCRPSEnergy": {"threshold": 0.0}, "weight": 1.0},
            {"WeightedCRPSEnergy": {"threshold": 1.0}, "weight": 1.0},
        ]
    )
    model.compile(optimizer="adam", loss=combined)
    history = model.fit(x, y, sample_weight=weights, epochs=2, batch_size=16, verbose=0)
    assert np.all(np.isfinite(history.history["loss"]))


@pytest.mark.parametrize("metric", ["mse", "mae"])
def test_multivariate_loss_sample_weights(metric):
    """MultivariateLoss stays per sample, alone and in a CombinedLoss."""
    y_true = tf.zeros((2, 2))
    y_pred = tf.constant([[0.0, 0.0], [10.0, 0.0]])
    sample_weight = tf.constant([1.0, 0.0])
    single = losses.MultivariateLoss(metric)
    combined = losses.CombinedLoss([{"MultivariateLoss": {"metric": metric}}])
    assert float(single(y_true, y_pred, sample_weight=sample_weight)) == 0.0
    assert float(combined(y_true, y_pred, sample_weight=sample_weight)) == 0.0
    # unweighted, the mean over samples and variables is unchanged
    expected = 25.0 if metric == "mse" else 2.5
    assert float(single(y_true, y_pred)) == pytest.approx(expected)


def test_combined_loss_rejects_component_reduction():
    with pytest.raises(ValueError, match="reduction"):
        losses.CombinedLoss([{"MeanSquaredError": {"reduction": "sum"}}])


def test_combined_loss_temporal_sample_weights():
    """Sample weights of shape (batch, time) apply as for a plain Keras loss."""
    rng = np.random.default_rng(0)
    y_true = tf.constant(rng.normal(size=(4, 3, 2)), dtype="float32")
    y_pred = tf.constant(rng.normal(size=(4, 3, 2)), dtype="float32")
    sample_weight = tf.constant(rng.uniform(size=(4, 3)), dtype="float32")
    expected = tf.keras.losses.MeanSquaredError()(y_true, y_pred, sample_weight=sample_weight)
    combined = losses.CombinedLoss([{"MeanSquaredError": {}}])
    result = combined(y_true, y_pred, sample_weight=sample_weight)
    np.testing.assert_allclose(result, expected, rtol=1e-6)


def test_combined_loss_rejects_reduced_component():
    """A loss that already reduced the time axis cannot be combined per element."""

    def batch_only(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred), axis=[1, 2])

    combined = losses.CombinedLoss([{"MeanSquaredError": {}}])
    combined.losses.append(batch_only)
    combined.weights.append(1.0)
    with pytest.raises(ValueError, match="one value per element"):
        combined(tf.zeros((4, 3, 2)), tf.ones((4, 3, 2)))
