"""Running the external programs: a missing one and a failed run are reported"""
import os
import signal
import subprocess
import sys
import time

import pytest

import imolcraft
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


def test_an_output_of_an_earlier_run_is_removed_once_the_program_is_found(
    bin_dir, tmp_path
):
    old = tmp_path / "x.mol2"
    old.write_text("old")
    with pytest.raises(FileNotFoundError):
        external.run_shell("antechamber", output=str(old))
    assert old.read_text() == "old"

    _fake_program(bin_dir, "antechamber", "exit 0")
    external.run_shell("antechamber", output=str(old))
    assert not old.exists()


def test_an_interrupted_run_does_not_go_on_in_the_background(tmp_path):
    """The signal goes to Python alone, as from the stop button of a notebook"""
    _fake_program(
        tmp_path, "slow", f': > "{tmp_path}/started"; sleep 2; : > "{tmp_path}/result"'
    )
    root = os.path.dirname(os.path.dirname(imolcraft.__file__))
    # Python raises KeyboardInterrupt only if it did not inherit an ignored
    # SIGINT, which is what a test run started as a background job of a
    # shell without job control (a batch script) hands down: ask for the
    # handler by name.
    # The second command keeps a shell between Python and the program
    python = subprocess.Popen(
        [sys.executable, "-c",
         "import signal; signal.signal(signal.SIGINT, signal.default_int_handler); "
         "from imolcraft.external import run_shell; run_shell('slow ; true')"],
        cwd=root, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
    )
    deadline = time.time() + 30
    while not (tmp_path / "started").exists() and time.time() < deadline:
        time.sleep(0.05)
    python.send_signal(signal.SIGINT)
    _, err = python.communicate(timeout=30)

    assert "KeyboardInterrupt" in err
    time.sleep(2.5)
    assert (tmp_path / "started").exists()
    assert not (tmp_path / "result").exists()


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


#: The end of a Gaussian log, whose last line is what marks a finished job.
G16_LOG_END = (
    " Job cpu time:       0 days  0 hours  0 minutes 19.2 seconds.\n"
    " Normal termination of Gaussian 16 at Thu Apr 30 22:45:09 2026.\n"
)


@pytest.fixture
def g16_job(bin_dir, tmp_path):
    """
    A Gaussian input, its log and a fake g16 that finishes normally

    The fake puts the route line of the input it was given into its log, so
    that a log can be told from the log of another input, and every start of
    it adds a line to ``runs``.
    """
    com = tmp_path / "scan.com"
    log = tmp_path / "scan.log"
    com.write_text("# hf/sto-3g\n\ntitle\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n")
    _fake_program(
        bin_dir, "g16",
        f'echo run >> "{tmp_path}/runs"; read route; echo " result of $route"; '
        f"printf '{G16_LOG_END}'",
    )
    return com, log, tmp_path / "runs"


def _runs(runs):
    return len(runs.read_text().splitlines())


def test_run_g16_does_not_run_a_finished_input_again(g16_job, capsys):
    com, log, runs = g16_job
    external.run_g16(str(com), str(log), reuse=True)
    external.run_g16(str(com), str(log), reuse=True)

    assert _runs(runs) == 1
    assert log.read_text() == " result of # hf/sto-3g\n" + G16_LOG_END
    assert f"Reusing {log}" in capsys.readouterr().out


def test_run_g16_reuses_nothing_unless_asked_to(g16_job):
    """The default runs every time, and leaves a record a later call can use"""
    com, log, runs = g16_job
    external.run_g16(str(com), str(log))
    external.run_g16(str(com), str(log))
    assert _runs(runs) == 2

    external.run_g16(str(com), str(log), reuse=True)
    assert _runs(runs) == 2


def test_run_g16_runs_a_changed_input(g16_job):
    """The log of another level of theory is not the result of this one"""
    com, log, runs = g16_job
    external.run_g16(str(com), str(log), reuse=True)
    com.write_text(com.read_text().replace("sto-3g", "6-31g"))
    external.run_g16(str(com), str(log), reuse=True)
    assert _runs(runs) == 2
    assert log.read_text().startswith(" result of # hf/6-31g\n")


def test_run_g16_runs_again_after_an_unfinished_log(g16_job):
    """A job killed by the queue leaves a log without the last line"""
    com, log, runs = g16_job
    external.run_g16(str(com), str(log), reuse=True)
    log.write_text(" SCF Done:  E(RHF) =  -1.1\n")
    external.run_g16(str(com), str(log), reuse=True)
    assert _runs(runs) == 2


def test_run_g16_does_not_reuse_an_unfinished_log_its_record_matches(g16_job):
    com, log, runs = g16_job
    log.write_text(" SCF Done:  E(RHF) =  -1.1\n")
    record = external._g16_record(com.read_bytes(), str(log))
    (com.parent / "scan.log.record").write_bytes(record)
    external.run_g16(str(com), str(log), reuse=True)
    assert _runs(runs) == 1


@pytest.mark.parametrize("name", ["C1'C2'", "with space", "a$HOME;b"])
def test_run_g16_runs_and_records_the_files_it_was_given(g16_job, tmp_path, name):
    """
    Unquoted, C1'C2'.com made the shell run C1C2.com, and an old log under
    the name asked for was recorded as the result
    """
    com, _, runs = g16_job
    (tmp_path / "C1C2.com").write_text("# another input\n")
    job, log = tmp_path / f"{name}.com", tmp_path / f"{name}.log"
    job.write_text(com.read_text())
    log.write_text(" result of # another input\n" + G16_LOG_END)

    external.run_g16(str(job), str(log))
    assert log.read_text() == " result of # hf/sto-3g\n" + G16_LOG_END
    external.run_g16(str(job), str(log), reuse=True)
    assert _runs(runs) == 1


@pytest.mark.parametrize("reuse", [False, True])
def test_a_damaged_record_only_means_running_again(g16_job, tmp_path, reuse):
    com, log, runs = g16_job
    external.run_g16(str(com), str(log))
    record = tmp_path / "scan.log.record"
    good = record.read_bytes()
    record.write_bytes(b"\xff")
    external.run_g16(str(com), str(log), reuse=reuse)
    assert _runs(runs) == 2
    assert record.read_bytes() == good


def test_run_g16_notices_changed_line_ends(g16_job):
    com, log, runs = g16_job
    external.run_g16(str(com), str(log))
    com.write_bytes(com.read_bytes().replace(b"\n", b"\r\n"))
    external.run_g16(str(com), str(log), reuse=True)
    assert _runs(runs) == 2


def test_run_g16_does_not_trust_a_log_it_has_no_record_of(g16_job):
    """A finished log alone could have come from any input"""
    com, log, runs = g16_job
    log.write_text(G16_LOG_END)
    external.run_g16(str(com), str(log), reuse=True)
    assert _runs(runs) == 1


def test_run_g16_does_not_trust_a_log_that_was_replaced(g16_job):
    """
    Gaussian run by hand on another input, or a log copied in from elsewhere,
    leaves a finished log under the name the record still vouches for
    """
    com, log, runs = g16_job
    external.run_g16(str(com), str(log), reuse=True)
    log.write_text(" result of # hf/6-31g\n" + G16_LOG_END)

    external.run_g16(str(com), str(log), reuse=True)
    assert _runs(runs) == 2
    assert log.read_text() == " result of # hf/sto-3g\n" + G16_LOG_END


def test_run_g16_does_not_record_a_log_that_does_not_say_it_finished(
    bin_dir, tmp_path
):
    """An exit code of zero is not enough to vouch for a log"""
    com = tmp_path / "scan.com"
    com.write_text("# hf/sto-3g\n")
    _fake_program(
        bin_dir, "g16", f'echo run >> "{tmp_path}/runs"; echo " SCF Done:  E(RHF) = -1.1"'
    )
    external.run_g16(str(com), str(tmp_path / "scan.log"), reuse=True)
    external.run_g16(str(com), str(tmp_path / "scan.log"), reuse=True)

    assert not (tmp_path / "scan.log.record").exists()
    assert _runs(tmp_path / "runs") == 2


@pytest.mark.parametrize("end, finished", [
    (" Normal termination of Gaussian 16 at Thu Apr 30 22:45:09 2026.\n", True),
    (" Normal termination of Gaussian 09 at Thu Apr 30 22:45:09 2026.", True),
    # cut off inside the last line
    (" Normal termination of Gaussian 16 at Thu Apr 30 22:4", False),
    (" Normal termination of Gaussian", False),
    (" Error termination via Lnk1e in /g16/l9999.exe at Thu Apr 30 2026.\n", False),
    ("", False),
])
def test_only_a_whole_termination_line_marks_a_finished_log(tmp_path, end, finished):
    log = tmp_path / "scan.log"
    log.write_text(" SCF Done:  E(RHF) =  -1.1\n" + end)
    assert external._g16_finished(str(log)) is finished


def test_a_missing_log_is_not_finished(tmp_path):
    assert external._g16_finished(str(tmp_path / "scan.log")) is False


def test_a_changed_input_that_fails_to_start_does_not_adopt_the_old_log(
    g16_job, bin_dir
):
    """
    The old log stays on disk when Gaussian is not found for the new input,
    and must not be read as its result once Gaussian is back
    """
    com, log, runs = g16_job
    external.run_g16(str(com), str(log), reuse=True)
    com.write_text(com.read_text().replace("sto-3g", "6-31g"))
    g16 = bin_dir / "g16"
    g16.rename(bin_dir / "g16.hidden")
    with pytest.raises(FileNotFoundError):
        external.run_g16(str(com), str(log), reuse=True)
    assert log.read_text() == " result of # hf/sto-3g\n" + G16_LOG_END

    (bin_dir / "g16.hidden").rename(g16)
    external.run_g16(str(com), str(log), reuse=True)
    assert _runs(runs) == 2
    assert log.read_text() == " result of # hf/6-31g\n" + G16_LOG_END


def test_a_failed_gaussian_run_leaves_no_record(bin_dir, tmp_path):
    com = tmp_path / "scan.com"
    com.write_text("# hf/sto-3g\n")
    _fake_program(bin_dir, "g16", 'echo " Error termination"; exit 1')
    with pytest.raises(RuntimeError, match="g16 failed with exit code 1"):
        external.run_g16(str(com), str(tmp_path / "scan.log"), reuse=True)
    assert not (tmp_path / "scan.log.record").exists()
