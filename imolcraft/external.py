#!/usr/bin/env python
"""
The external programs iMolCRAFT starts as shell commands.

Gaussian, antechamber, parmchk2, packmol and Psi4 are run through
:func:`run_shell`, so that a program that is not installed and a run that
failed are reported where they happen, with the command, instead of surfacing
later as an output file that is missing or cannot be read.

``python -m imolcraft.external`` lists the programs and where each one was
found, which answers whether an environment is complete before a long run
finds out.
"""
import argparse
import hashlib
import os
import re
import shlex
import shutil
import subprocess

_CONDA = (
    "It comes with the conda environment of env.yml / env_cuda.yml: activate "
    "imc_cpu or imc_cuda."
)

#: The programs, what each is needed for and where it comes from.
PROGRAMS = {
    "antechamber": ("GAFF atom types and AM1-BCC / RESP charges", _CONDA),
    "parmchk2": ("the GAFF parameters antechamber leaves out", _CONDA),
    "packmol": ("packing a liquid box", _CONDA),
    "psi4": ("geometry optimization with software: psi4", _CONDA),
    "gmx": ("MD sampling with software: gromacs", _CONDA),
    "g16": (
        "software: g16 and the QM dihedral / distance scans",
        "Gaussian 16 is not part of the conda environment: load its module "
        "or source its profile so that g16 is on PATH.",
    ),
}

#: Environment variable naming the GROMACS executable, as GMXCalculator reads
#: it (``GMX_ENV["gmx_bin"]``); repeated here to keep this module free of the
#: scientific stack.
GMX_BIN_ENV = "IMOLCRAFT_GMX_BIN"

#: Lines of a failed program's output quoted in the error.
_OUTPUT_TAIL = 20

#: The last line of the log of a Gaussian job that ran to its end, whole, so
#: that a log cut off inside it does not pass, and how much of the end of the
#: log is read to find it.
_G16_NORMAL_END = re.compile(r"\s*Normal termination of Gaussian \d+ at .+\.")
_G16_TAIL_BYTES = 1024


def _kill_tree(process):
    """Kill the shell of a command together with the program it started."""
    # imported here: only an interrupted run needs it
    import psutil

    try:
        shell = psutil.Process(process.pid)
        tree = [shell, *shell.children(recursive=True)]
    except psutil.NoSuchProcess:
        return
    for member in tree:
        try:
            member.kill()
        except psutil.NoSuchProcess:
            pass


def run_shell(cmd, check=True, echo=False, output=None):
    """
    Run the shell command of an external program to its end.

    Parameters
    ----------
    cmd : str
        The command, starting with the name of the program. It goes through
        the shell, so redirections work.
    check : bool, optional
        Whether a non-zero exit code is an error. Default True. False is for
        the caller that judges the run by what it left behind.
    echo : bool, optional
        Whether to print the output while the program runs, for one whose
        progress is worth watching. Default False.
    output : str, optional
        File the command writes, for the caller that judges the run by it. One
        left by an earlier run is removed before the program starts, so that
        it is not taken for the result of this one.

    Returns
    -------
    str
        What the program printed, standard error included.

    Raises
    ------
    FileNotFoundError
        The program is not on PATH. Checked before anything is started, so
        that the shell does not leave an empty output file behind.
    RuntimeError
        The program ended with a non-zero exit code and ``check`` is True.

    Notes
    -----
    A run that is interrupted, with the stop button of a notebook for
    instance, kills the program: left running, it would go on writing files
    the next run writes as well.
    """
    program = shlex.split(cmd)[0]
    if shutil.which(program) is None:
        purpose, source = PROGRAMS.get(program, ("", ""))
        needed = f", needed for {purpose}" if purpose else ""
        raise FileNotFoundError(
            f"{program} not found on PATH{needed}. {source}".rstrip()
        )
    if output is not None and os.path.exists(output):
        os.remove(output)
    lines = []
    with subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    ) as process:
        try:
            for line in process.stdout:
                if echo:
                    print(line, end="", flush=True)
                lines.append(line)
            process.wait()
        except BaseException:
            _kill_tree(process)
            raise
    if check and process.returncode != 0:
        tail = "".join(lines[-_OUTPUT_TAIL:]).rstrip()
        raise RuntimeError(
            f"{program} failed with exit code {process.returncode}: {cmd}"
            + (f"\n{tail}" if tail else "")
        )
    return "".join(lines)


def _g16_finished(logfile):
    """Whether ``logfile`` is the log of a Gaussian job that ran to its end."""
    try:
        with open(logfile, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(f.tell() - _G16_TAIL_BYTES, 0))
            lines = f.read().decode(errors="replace").strip().splitlines()
    except OSError:
        return False
    return bool(lines) and _G16_NORMAL_END.fullmatch(lines[-1]) is not None


def _g16_record(job, logfile):
    """What ties a log to its input: the digests of the input and of the log."""
    with open(logfile, "rb") as f:
        log_digest = hashlib.file_digest(f, "sha256").hexdigest()
    return f"input {hashlib.sha256(job).hexdigest()}\nlog {log_digest}\n".encode()


def run_g16(comfile, logfile, reuse=False):
    """
    Run Gaussian on ``comfile`` into ``logfile``, or reuse a finished run.

    A job that ends normally leaves a record next to its log, as
    ``<logfile>.record``: the digests of the input it ran and of the log. With
    ``reuse=True``, when the same input is asked for again and the log is
    still the one that run wrote, the log already holds the result and
    Gaussian is not started. That is what lets a script killed half way
    through its scans pick up where it stopped.

    The record is what ties a log to an input, since a log alone could have
    come from any. Gaussian is therefore run even then for an input that
    differs in a single byte, for a log that did not end normally, for a log
    that was replaced or edited since, and for a log without a readable record
    (Gaussian run by hand, or by an earlier version).

    Three things the record cannot see. An input that reads another file, a
    checkpoint through ``guess=read`` for instance, gives a result the input
    alone does not determine, and of an input of several steps (``--Link1--``)
    only the last line of the log is looked at: do not reuse such jobs. And
    two processes running the same input and log names at once overwrite each
    other, as they always did.

    Parameters
    ----------
    comfile : str
        Gaussian input file.
    logfile : str
        Log file Gaussian writes.
    reuse : bool, optional
        Whether a finished run of the same input may stand in for a new one.
        Default False, which starts Gaussian whatever is on disk. The record is
        written either way, so a run made without it can be reused later.

    Raises
    ------
    FileNotFoundError, RuntimeError
        As :func:`run_shell`. A failed run leaves no record behind.
    """
    record = f"{logfile}.record"
    with open(comfile, "rb") as f:
        job = f.read()

    if reuse and os.path.exists(record) and _g16_finished(logfile):
        with open(record, "rb") as f:
            recorded = f.read()
        if recorded == _g16_record(job, logfile):
            print(f"Reusing {logfile}: Gaussian already ran this input")
            return

    # the log is about to be overwritten, so its record no longer holds
    if os.path.exists(record):
        os.remove(record)
    # quoted, or the shell could run and write other files than the recorded ones
    cmd = f"g16 < {shlex.quote(comfile)}  > {shlex.quote(logfile)}"
    print(cmd)
    output = run_shell(cmd)
    if output:
        print(output, end="")
    # an exit code of zero is not taken on trust: the log has to say so too
    if _g16_finished(logfile):
        with open(record, "wb") as f:
            f.write(_g16_record(job, logfile))


def main(argv=None):
    """
    Command line: ``python -m imolcraft.external``.

    Prints one line per program with the path it was found at, or what it is
    needed for and where to get it when it is missing. GROMACS is looked up
    under the name ``$IMOLCRAFT_GMX_BIN`` gives, as the calculator does.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0, whatever is missing: no workflow needs every program.
    """
    argparse.ArgumentParser(
        prog="python -m imolcraft.external",
        description="List the external programs iMolCRAFT starts and where "
                    "each one was found.",
    ).parse_args(argv)

    for program, (purpose, source) in PROGRAMS.items():
        if program == "gmx":
            program = os.environ.get(GMX_BIN_ENV) or program
        path = shutil.which(program)
        if path is None:
            print(f"{program:<12} not found: needed for {purpose}. {source}")
        else:
            print(f"{program:<12} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
