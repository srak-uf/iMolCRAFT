"""The helpers for the YAML input files: unknown keys and templates"""
import os
import subprocess
import sys
import warnings

import pytest
import yaml

import imolcraft
from imolcraft import config


def test_an_unknown_key_is_reported_with_the_name_that_was_meant():
    with pytest.warns(UserWarning) as record:
        config.warn_unknown_keys(
            {"temprature_K": 300, "neff": 50},
            ("temperature_K", "neff"),
            "the sampling section",
        )
    assert len(record) == 1
    message = str(record[0].message)
    assert "the sampling section" in message
    assert "'temprature_K' (did you mean 'temperature_K'?)" in message
    # the guess already says what to write
    assert "Valid keys" not in message


def test_an_unknown_key_without_a_guess_lists_the_valid_ones():
    with pytest.warns(UserWarning, match="Valid keys are: params, software, type"):
        config.warn_unknown_keys(
            {"basis": "6-31g(d)"}, ("type", "software", "params"), "the charge section"
        )


def test_several_unknown_keys_share_one_warning():
    with pytest.warns(UserWarning) as record:
        config.warn_unknown_keys({"b": 1, "a": 2, 3: 4}, ("known",), "a section")
    assert len(record) == 1
    assert "'3', 'a', 'b'" in str(record[0].message)


def test_known_keys_raise_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        config.warn_unknown_keys({"type": "resp"}, ("type", "software"), "a section")


def test_a_section_that_is_not_a_mapping_has_no_key_to_check():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        config.warn_unknown_keys(["type", {}], ("type",), "a section")


@pytest.mark.parametrize("kind", config.TEMPLATES)
def test_a_template_is_a_yaml_mapping(kind):
    assert isinstance(yaml.safe_load(config.template(kind)), dict)


def test_an_unknown_template_is_refused():
    with pytest.raises(ValueError, match="Unknown template"):
        config.template("exporter")


def test_the_command_line_prints_the_template(capsys):
    assert config.main(["trainer"]) == 0
    assert capsys.readouterr().out == config.template("trainer")


def test_the_module_runs_as_a_command():
    """As a user starts it, in an interpreter of its own"""
    out = subprocess.run(
        [sys.executable, "-m", "imolcraft.config", "crafter"],
        capture_output=True, text=True, check=True,
        cwd=os.path.dirname(os.path.dirname(imolcraft.__file__)),
    )
    assert out.stdout == config.template("crafter")
