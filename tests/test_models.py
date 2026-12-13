import itertools

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras import Model
from numpy.testing import assert_array_equal

from mlpp_lib import models


FCN_OPTIONS = dict(
    input_shape=[(5,)],
    output_size=[1, 2],
    hidden_layers=[[8, 8]],
    activations=["relu", ["relu", "elu"]],
    dropout=[None, 0.1, [0.1, 0.0]],
    mc_dropout=[True, False],
    out_bias_init=["zeros", np.array([0.2]), np.array([0.2, 2.1])],
    probabilistic_layer=[None] + ["IndependentGamma", "MultivariateNormalDiag"],
    skip_connection=[False, True],
)


FCN_SCENARIOS = [
    dict(zip(list(FCN_OPTIONS.keys()), x))
    for x in itertools.product(*FCN_OPTIONS.values())
]


DCN_SCENARIOS = [
    dict(zip(list(FCN_OPTIONS.keys()), x))
    for x in itertools.product(*FCN_OPTIONS.values())
]


def _test_model(model):
    moodel_is_keras = isinstance(model, tf.keras.Model)
    assert moodel_is_keras
    assert isinstance(model, Model)
    assert len(model.layers[-1]._inbound_nodes) > 0
    model_output = model.layers[-1].output
    assert not isinstance(
        model_output, list
    ), "The model output must be a single tensor!"
    assert (
        len(model_output.shape) < 3
    ), "The model output must be a vector or a single value!"


def _test_prediction(model, scenario_kwargs, dummy_input, output_size):
    is_deterministic = (
        scenario_kwargs["dropout"] is None or not scenario_kwargs["mc_dropout"]
    )
    is_probabilistic = scenario_kwargs["probabilistic_layer"] is not None
    if is_probabilistic:
        return

    pred = model(dummy_input)
    assert pred.shape == (32, output_size)
    pred2 = model(dummy_input)

    if is_deterministic:
        assert_array_equal(pred, pred2)
    else:
        with pytest.raises(AssertionError):
            assert_array_equal(pred, pred2)


def _test_prediction_prob(model, scenario_kwargs, dummy_input, output_size):
    is_deterministic = (
        scenario_kwargs["dropout"] is None or not scenario_kwargs["mc_dropout"]
    )
    is_probabilistic = scenario_kwargs["probabilistic_layer"] is not None
    if not is_probabilistic:
        return

    pred1 = model(dummy_input)
    assert pred1.shape == (32, output_size)
    pred2 = model(dummy_input)
    try:
        # Idependent layers have a "distribution" attribute
        pred1_params = pred1.parameters["distribution"].parameters
        pred2_params = pred2.parameters["distribution"].parameters
    except KeyError:
        pred1_params = pred1.parameters
        pred2_params = pred2.parameters

    for param in pred1_params.keys():
        try:
            param_array1 = pred1_params[param].numpy()
            param_array2 = pred2_params[param].numpy()
        except AttributeError:
            continue

        if is_deterministic:
            assert_array_equal(param_array1, param_array2)
        else:
            with pytest.raises(AssertionError):
                assert_array_equal(param_array1, param_array2)


@pytest.mark.parametrize("scenario_kwargs", FCN_SCENARIOS)
def test_fully_connected_network(scenario_kwargs):

    tf.keras.backend.clear_session()

    scenario_kwargs = scenario_kwargs.copy()
    input_shape = scenario_kwargs.pop("input_shape")
    output_size = scenario_kwargs.pop("output_size")
    dummy_input = np.random.randn(32, *input_shape)

    # check that correct errors are raised for some scenarios
    if isinstance(scenario_kwargs["out_bias_init"], np.ndarray):
        if scenario_kwargs["out_bias_init"].shape[-1] != output_size:
            with pytest.raises(AssertionError):
                models.fully_connected_network(
                    input_shape, output_size, **scenario_kwargs
                )
            return
        else:
            model = models.fully_connected_network(
                input_shape, output_size, **scenario_kwargs
            )

    else:
        model = models.fully_connected_network(
            input_shape, output_size, **scenario_kwargs
        )

    _test_model(model)
    _test_prediction(model, scenario_kwargs, dummy_input, output_size)
    _test_prediction_prob(model, scenario_kwargs, dummy_input, output_size)


@pytest.mark.parametrize("scenario_kwargs", FCN_SCENARIOS)
def test_fully_connected_multibranch_network(scenario_kwargs):

    tf.keras.backend.clear_session()

    scenario_kwargs = scenario_kwargs.copy()
    input_shape = scenario_kwargs.pop("input_shape")
    output_size = scenario_kwargs.pop("output_size")
    dummy_input = np.random.randn(32, *input_shape)

    # check that correct errors are raised for some scenarios
    if isinstance(scenario_kwargs["out_bias_init"], np.ndarray):
        if scenario_kwargs["out_bias_init"].shape[-1] != output_size:
            with pytest.raises(AssertionError):
                models.fully_connected_multibranch_network(
                    input_shape, output_size, **scenario_kwargs
                )
            return
        else:
            model = models.fully_connected_multibranch_network(
                input_shape, output_size, **scenario_kwargs
            )

    else:
        model = models.fully_connected_multibranch_network(
            input_shape, output_size, **scenario_kwargs
        )

    _test_model(model)
    _test_prediction(model, scenario_kwargs, dummy_input, output_size)
    _test_prediction_prob(model, scenario_kwargs, dummy_input, output_size)


@pytest.mark.parametrize("scenario_kwargs", DCN_SCENARIOS)
def test_deep_cross_network(scenario_kwargs):

    scenario_kwargs = scenario_kwargs.copy()
    input_shape = scenario_kwargs.pop("input_shape")
    output_size = scenario_kwargs.pop("output_size")
    dummy_input = np.random.randn(32, *input_shape)
    # check that correct errors are raised for some scenarios
    if isinstance(scenario_kwargs["out_bias_init"], np.ndarray):
        if scenario_kwargs["out_bias_init"].shape[-1] != output_size:
            with pytest.raises(AssertionError):
                models.deep_cross_network(input_shape, output_size, **scenario_kwargs)
            return
        else:
            model = models.deep_cross_network(
                input_shape, output_size, **scenario_kwargs
            )

    else:
        model = models.deep_cross_network(input_shape, output_size, **scenario_kwargs)

    _test_model(model)
    _test_prediction(model, scenario_kwargs, dummy_input, output_size)
    _test_prediction_prob(model, scenario_kwargs, dummy_input, output_size)


def test_column_gaussian_noise():
    layer = models.ColumnGaussianNoise(1.0, columns=[1, 3])
    x = tf.zeros((2000, 4))
    noisy = layer(x, training=True).numpy()
    assert np.all(noisy[:, [0, 2]] == 0.0)
    np.testing.assert_allclose(noisy[:, [1, 3]].std(axis=0), 1.0, atol=0.1)
    assert_array_equal(layer(x, training=False), x)
    assert_array_equal(layer(x), x)


def test_fully_connected_network_input_noise(tmp_path):
    model = models.fully_connected_network(
        (5,),
        1,
        hidden_layers=[8],
        dropout=0.1,
        mc_dropout=True,
        probabilistic_layer="IndependentGamma",
        input_noise=0.5,
        input_noise_columns=[3, 4],
    )
    _test_model(model)
    assert model.get_layer("input_noise").columns == [3, 4]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 5)).astype("float32")
    y = rng.gamma(2.0, size=(64, 1)).astype("float32")
    model.compile(optimizer="adam", loss=lambda y_true, dist: -dist.log_prob(y_true))
    model.fit(x, y, epochs=1, verbose=0)
    model.save(tmp_path / "model.keras")
    loaded = tf.keras.models.load_model(
        tmp_path / "model.keras", compile=False, safe_mode=False
    )
    noise = loaded.get_layer("input_noise")
    assert (noise.stddev, noise.columns) == (0.5, [3, 4])


def test_input_noise_off_with_mc_dropout():
    """At inference, MC dropout stays on but the input noise stays off."""
    model = models.fully_connected_network(
        (5,),
        1,
        hidden_layers=[16, 16],
        dropout=0.5,
        mc_dropout=True,
        input_noise=1000.0,
    )
    probe = Model(model.input, [model.get_layer("input_noise").output, model.output])
    x = tf.random.normal((256, 5))
    noisy_in, out_1 = probe(x)
    _, out_2 = probe(x)
    assert_array_equal(noisy_in, x)
    assert not np.allclose(out_1, out_2)
    noisy_in, _ = probe(x, training=True)
    assert np.abs(noisy_in - x).mean() > 100.0
