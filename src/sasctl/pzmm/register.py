# Copyright (c) 2021, SAS Institute Inc., Cary, NC, USA.  All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings
from typing import Any, List, Optional

import pandas as pd

from sasctl import pzmm
from ..core import current_session
from .import_model import ImportModel
from .pickle_model import PickleModel
from .write_json_files import JSONFiles


class Register:

    @classmethod
    def register_classifier(
        cls,
        model_name: str,
        model: Any,
        training_data: pd.DataFrame,
        feature_columns: List[str],
        target_column: str,
        project: str,
        train_set: Optional[pd.DataFrame] = None,

    ) :

        """
        A wrapper function to register a classifier model with SAS Model Manager.

        The function creates the following files and stores them in the model_files dictionary:
        1. Serializes trained model
        2. Input variables
        3. Output variables
        4. Model properties
        5. Model metadata 
        
        The training_data is uploaded to CAS using SWAT. The model upload and scoring are handled using
        the existing pzmm ImportModel class.
        
        Parameters
        ----------
        model_name : str
            Name of the model to be registered.
        model : Any
            Trained model object to be registered.
        training_data : pandas.DataFrame
            Input dataframe containing the training data set in a pandas.DataFrame format. This is the complete data before any preprocessing.
        feature_columns : list of str
            List of column names to be used as features for the model.
        target_column : str
            Name of the target column for the model.
        project : str
            Name of the project to which the model belongs.
        train_set : pandas.DataFrame, optional
            Training subset used for model input variables and score code. Defaults to training_data.
        
        Returns
        -------
        response : RestObj
            JSON response of the get_project() call to model repository service.

        Raises
        ------
        UserWarning
            If the training data upload reports a CAS status.

        """

        # Create a pickle of the model.
        model_files = PickleModel.pickle_trained_model(model_prefix=model_name,trained_model=model)

        # Write input variable mapping to dictionary.
        input_data = (training_data if train_set is None else train_set)[feature_columns]
        model_files.update(JSONFiles.write_var_json(input_data=input_data, is_input=True))

       
        score_metrics = ["EM_CLASSIFICATION", "EM_EVENTPROBABILITY"] #NOTE optional parameter, see below.
        event_probability_variable = score_metrics[1]

        # Set output variables and assign an event threshold, then write output variable mapping. 
        # Do the example values i.e. A and 0.5 change for a binary classification model? 
        output_var = pd.DataFrame(columns=score_metrics, data=[["A", 0.5]])
        model_files.update(JSONFiles.write_var_json(output_var, is_input=False))

        # Upload the training data to the SAS server and get the training table reference.
        # If helper raises a duplicate-table warning, it will be caught and prevent the model import. 
        with current_session().as_swat() as conn:
            # The helper reports any CAS status as a duplicate-table warning.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "error",
                    message=r"A table with the name .* already exists in the specified caslib\.",
                    category=UserWarning,
                    module=r"sasctl\.pzmm\.write_json_files",
                )
                training_table = JSONFiles.upload_training_data(
                    conn, model_name, training_data, None
                )

        # Write model properties
        model_properties = JSONFiles.write_model_properties_json(
            model_name=model_name,
            # Target variable to make predictions about (BAD in this case)
            target_variable=target_column,
            # Possible values for the target variable (1 or 0 for binary classification of BAD)
            target_values=["1", "0"], #NOTE accounted for as an optional parameter, default value of ["1", "0"], the ordering matters.
            model_desc="", #NOTE accounted for as an optional parameter {model_description}, default value is an empty string.
            model_algorithm="", #NOTE accounted for as an optional parameter {model_algorithm}, default value is an empty string.
            modeler=current_session().username, #NOTE accounted for as an optional parameter {model_author}, default value is authenticated user.
            train_table=training_table, #TODO is the train_table the whole training dataset or just the train_set? 
        )

        ## Replace the eventProbVar variable
        ## Write model properties generates a default eventProbVar based on target_values, which is replaced with the actual event probability variable used in the model.
        if model_properties is None:
            raise RuntimeError("Model properties were not generated.")

        model_properties_json = model_properties.get("ModelProperties.json")
        if model_properties_json is None:
            raise RuntimeError("ModelProperties.json was not generated.")

        properties = json.loads(model_properties_json)
        properties["eventProbVar"] = event_probability_variable
        model_properties["ModelProperties.json"] = json.dumps(properties, indent=4)
        model_files.update(model_properties)

        # Write model metadata to dictionary so that SAS Model Manager can identify all model files. 
        model_files.update(pzmm.JSONFiles.write_file_metadata_json(model_prefix=model_name))

        # Create requirements from the in-memory pickle and score-code imports
        # without writing model files into the caller's working directory.
        with TemporaryDirectory() as model_directory:
            for file_name, file_data in model_files.items():
                if Path(file_name).suffix in {".pickle", ".pkl"}:
                    (Path(model_directory) / Path(file_name).name).write_bytes(file_data)
            (Path(model_directory) / "_score_imports.py").write_text(
                "import pandas\nimport numpy\n"
            )
            requirements = JSONFiles.create_requirements_json(
                model_path=model_directory
            )
        model_files["requirements.json"] = json.dumps(requirements, indent=4)
        
        return ImportModel.import_model(
            model_files=model_files,
            model_prefix=model_name,
            project=project, #NOTE confirmed with sophia, this should be manditory. 
            input_data=input_data, #TODO Need to confirm that generating missing values from the full dataset is OK.
            predict_method=[model.predict_proba, [int, int]], #NOTE accounted for as an optional parameter {predict_method}, default value is "predict_proba".
            score_metrics=score_metrics, #NOTE accounted for as an optional parameters {event_classification_column} and {event_probability_column}, default values are EM_CLASSIFICATION and EM_EVENTPROBABILITY respectively.
            model_file_name=model_name + ".pickle",
            overwrite_model=True, #TODO probably don't want to overwrite existing models with the same name in production.
            target_values=["0", "1"],
            missing_values=True # Does the data include missing values? #NOTE accounted for as an optional parameter, default value of ["0", "1"], the ordering matters.
        )

    
