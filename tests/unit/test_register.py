# Copyright (c) 2026, SAS Institute Inc., Cary, NC, USA.  All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Register.register_classifier.

register_classifier calls several other functions (pickling the model, writing JSON
files, uploading to CAS, importing the model). Those functions have their own tests,
so here they are all replaced with mocks. These tests only check that
register_classifier passes the right data between them.
"""

import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from sasctl.pzmm.register import ImportModel, JSONFiles, PickleModel, Register

MODEL_NAME = "my_model"
PROJECT = "my_project"
FEATURES = ["feature"]
TARGET = "target"


@pytest.fixture
def training_data():
    """A tiny data set with two rows, one feature column and one target column."""
    return pd.DataFrame({"feature": [10, 20], "target": [0, 1]})


@pytest.fixture
def mocks(monkeypatch):
    """Replace every function that register_classifier calls with a mock.

    Each mock returns a small fake value. The tests can then check how
    register_classifier used those values. pytest's monkeypatch puts the original
    functions back after each test.
    """
    fake = SimpleNamespace(
        pickle=MagicMock(return_value={"model.pickle": "pickle data"}),
        # write_var_json is called twice: first for the inputs, then for the outputs.
        write_var_json=MagicMock(
            side_effect=[{"inputVar.json": "inputs"}, {"outputVar.json": "outputs"}]
        ),
        upload=MagicMock(return_value="fake/Public/TRAIN_TABLE"),
        properties=MagicMock(return_value={"ModelProperties.json": "properties"}),
        metadata=MagicMock(return_value={"fileMetadata.json": "metadata"}),
        import_model=MagicMock(return_value="registered model"),
    )

    monkeypatch.setattr(PickleModel, "pickle_trained_model", fake.pickle)
    monkeypatch.setattr(JSONFiles, "write_var_json", fake.write_var_json)
    monkeypatch.setattr(JSONFiles, "upload_training_data", fake.upload)
    monkeypatch.setattr(JSONFiles, "write_model_properties_json", fake.properties)
    monkeypatch.setattr(JSONFiles, "write_file_metadata_json", fake.metadata)
    monkeypatch.setattr(ImportModel, "import_model", fake.import_model)
    # Stops the test from trying to connect to a real SAS Viya server.
    monkeypatch.setattr("sasctl.pzmm.register.current_session", MagicMock())

    return fake


def register(training_data, model=None, **kwargs):
    """Call register_classifier with sensible example arguments."""
    return Register.register_classifier(
        MODEL_NAME,
        model or MagicMock(),
        training_data,
        FEATURES,
        TARGET,
        PROJECT,
        **kwargs,
    )


def test_returns_the_result_of_import_model(training_data, mocks):
    result = register(training_data)

    assert result == "registered model"


def test_input_data_is_the_feature_columns_of_training_data(training_data, mocks):
    register(training_data)

    expected = training_data[FEATURES]
    # The same input data is used for the input variable file and the score code.
    input_for_variables = mocks.write_var_json.call_args_list[0].kwargs["input_data"]
    input_for_score_code = mocks.import_model.call_args.kwargs["input_data"]
    pd.testing.assert_frame_equal(input_for_variables, expected)
    pd.testing.assert_frame_equal(input_for_score_code, expected)


def test_input_data_is_the_train_set_when_one_is_given(training_data, mocks):
    train_set = training_data.iloc[[1]]  # Only the second row

    register(training_data, train_set=train_set)

    expected = train_set[FEATURES]
    input_for_variables = mocks.write_var_json.call_args_list[0].kwargs["input_data"]
    input_for_score_code = mocks.import_model.call_args.kwargs["input_data"]
    pd.testing.assert_frame_equal(input_for_variables, expected)
    pd.testing.assert_frame_equal(input_for_score_code, expected)


def test_an_empty_train_set_is_not_replaced_by_training_data(training_data, mocks):
    empty_train_set = training_data.iloc[[]]  # No rows

    register(training_data, train_set=empty_train_set)

    input_for_score_code = mocks.import_model.call_args.kwargs["input_data"]
    assert input_for_score_code.empty


def test_all_of_training_data_is_uploaded_even_with_a_train_set(training_data, mocks):
    register(training_data, train_set=training_data.iloc[[1]])

    upload_args = mocks.upload.call_args.args
    assert upload_args[1] == MODEL_NAME
    assert upload_args[2] is training_data


def test_uploaded_table_is_used_in_the_model_properties(training_data, mocks):
    register(training_data)

    properties_kwargs = mocks.properties.call_args.kwargs
    assert properties_kwargs["train_table"] == "fake/Public/TRAIN_TABLE"
    assert properties_kwargs["target_variable"] == TARGET


def test_all_model_files_are_passed_to_import_model(training_data, mocks):
    register(training_data)

    assert mocks.import_model.call_args.kwargs["model_files"] == {
        "model.pickle": "pickle data",
        "inputVar.json": "inputs",
        "outputVar.json": "outputs",
        "ModelProperties.json": "properties",
        "fileMetadata.json": "metadata",
    }


def test_import_model_receives_the_names_and_predict_method(training_data, mocks):
    model = MagicMock()

    register(training_data, model=model)

    import_kwargs = mocks.import_model.call_args.kwargs
    assert import_kwargs["model_prefix"] == MODEL_NAME
    assert import_kwargs["project"] == PROJECT
    assert import_kwargs["model_file_name"] == "my_model.pickle"
    assert import_kwargs["predict_method"][0] is model.predict_proba


def test_upload_warning_stops_registration(training_data, mocks):
    def upload_that_warns(*args, **kwargs):
        # The real upload function warns from inside write_json_files.py. A fake
        # defined in this test file would have a different module name, so
        # warn_explicit is used to pretend the warning came from that module.
        warnings.warn_explicit(
            message="A table with the name MY_MODEL_train_data already exists in "
            "the specified caslib. If this is not intentional, rename the data.",
            category=UserWarning,
            filename="write_json_files.py",
            lineno=1,
            module="sasctl.pzmm.write_json_files",
        )

    mocks.upload.side_effect = upload_that_warns

    with pytest.raises(UserWarning, match="already exists"):
        register(training_data)

    # Nothing after the upload step should have run.
    mocks.properties.assert_not_called()
    mocks.metadata.assert_not_called()
    mocks.import_model.assert_not_called()
