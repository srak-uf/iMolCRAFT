"""Running the external programs: a missing one and a failed run are reported"""
import pytest

from imolcraft import external


def _fake_program(directory, name, body):
    """An executable shell script called ``name`` in ``directory``"""
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def bin_dir(tmp_path, monkeypatch):
    """The only directory on PATH, to be filled with fake programs"""
    directory = tmp_path / "bin"
    directory.mkdir()
    monkeypatch.setenv("PATH", str(directory))
    return directory


def test_run_shell_returns_what_the_program_printed(bin_dir):
    _fake_program(bin_dir, "antechamber", 'echo "to stdout $1"; echo "to stderr" >&2')
    output = external.run_shell("antechamber -i")
    assert output.splitlines() == ["to stdout -i", "to stderr"]


def test_a_missing_program_is_named_with_where_to_get_it(bin_dir, tmp_path):
    # the input exists, so the shell would get as far as creating the log
    com = tmp_path / "scan.com"
    com.write_text("# hf/sto-3g\n")
    log = tmp_path / "scan.log"
    with pytest.raises(FileNotFoundError, match="g16 not found on PATH.*Gaussian 16"):
        external.run_shell(f"g16 < {com} > {log}")
    # nothing was started, so the shell left no empty log to be mistaken for one
    assert not log.exists()


def test_a_missing_program_outside_the_table_is_still_named(bin_dir):
    with pytest.raises(FileNotFoundError, match="^nosuchprogram not found on PATH.$"):
        external.run_shell("nosuchprogram --version")


def test_a_failed_run_is_reported_with_its_command_and_output(bin_dir):
    _fake_program(bin_dir, "parmchk2", 'echo "Cannot open file"; exit 3')
    with pytest.raises(RuntimeError) as error:
        external.run_shell("parmchk2 -i x.mol2")
    message = str(error.value)
    assert "parmchk2 failed with exit code 3: parmchk2 -i x.mol2" in message
    assert "Cannot open file" in message


def test_a_failed_run_is_left_to_the_caller_without_check(bin_dir):
    _fake_program(bin_dir, "antechamber", 'echo "Fatal Error!"; exit 1')
    assert "Fatal Error!" in external.run_shell("antechamber", check=False)


def test_the_output_is_printed_only_when_asked_for(bin_dir, capsys):
    _fake_program(bin_dir, "packmol", 'echo "step 1"; echo "step 2"')
    assert external.run_shell("packmol") == "step 1\nstep 2\n"
    assert capsys.readouterr().out == ""

    assert external.run_shell("packmol", echo=True) == "step 1\nstep 2\n"
    assert capsys.readouterr().out == "step 1\nstep 2\n"


def test_the_command_line_lists_what_is_found_and_what_is_missing(
    bin_dir, monkeypatch, capsys
):
    packmol = _fake_program(bin_dir, "packmol", "")
    gmx = _fake_program(bin_dir, "gmx_mpi", "")
    monkeypatch.setenv(external.GMX_BIN_ENV, "gmx_mpi")

    assert external.main([]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(external.PROGRAMS)
    assert f"{'packmol':<12} {packmol}" in lines
    # GROMACS is looked up under the name the calculator would use
    assert f"{'gmx_mpi':<12} {gmx}" in lines
    g16 = next(line for line in lines if line.startswith("g16"))
    assert "not found" in g16 and "Gaussian 16" in g16


def test_gromacs_is_looked_up_under_the_variable_the_calculator_reads():
    from imolcraft.calculator.gmx import GMX_ENV

    assert external.GMX_BIN_ENV == GMX_ENV["gmx_bin"]
