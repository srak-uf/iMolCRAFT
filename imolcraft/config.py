#!/usr/bin/env python
"""
Help with the YAML files the crafter and the trainer read.

A YAML reader takes a key it does not know for one that is absent and goes on
with the default, so a misspelled setting changes a run without a word.
:func:`warn_unknown_keys` reports such keys together with the name that was
probably meant; :class:`~imolcraft.crafter.molinfo.Crafter` and
:func:`~imolcraft.trainer.dmff_utils.parser_dmffyaml` call it on every section
they read. :func:`template` returns a commented file to start a new one
from, and is available from the shell as well::

    python -m imolcraft.config trainer > dmff.yml
    python -m imolcraft.config crafter > craft_params.yml

Nothing here imports the scientific stack, so the command answers at once.
"""
import argparse
import difflib
import importlib.resources
import warnings

#: The YAML files a template is shipped for: ``crafter`` is the one
#: ``Crafter`` reads, ``trainer`` the one ``parser_dmffyaml`` reads.
TEMPLATES = ("crafter", "trainer")


def warn_unknown_keys(given, known, where):
    """
    Warn about the keys of a YAML section that nothing reads.

    A warning rather than an error, so that a file which ran before keeps
    running: an unread key may just as well be a note the author left there.

    Parameters
    ----------
    given : dict
        The section as read. Anything else has no key to check and is left to
        whoever uses it.
    known : iterable of str
        Keys the section may carry.
    where : str
        The section as the message should name it, e.g.
        ``"the sampling section"``.
    """
    if not isinstance(given, dict):
        return
    known = sorted(known)
    unknown = sorted(str(key) for key in set(given) - set(known))
    if not unknown:
        return

    guesses = {key: difflib.get_close_matches(key, known, n=1) for key in unknown}
    described = [
        f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key)
        for key, close in guesses.items()
    ]
    message = f"Unknown keys in {where}: {', '.join(described)}."
    # the whole list only when a guess is missing, where it is the one hint left
    if not all(guesses.values()):
        message += f" Valid keys are: {', '.join(known)}."
    warnings.warn(message, stacklevel=2)


def template(kind):
    """
    A commented YAML file to start one of the inputs from.

    Parameters
    ----------
    kind : {'crafter', 'trainer'}
        ``"crafter"`` for the file :class:`~imolcraft.crafter.molinfo.Crafter`
        reads, ``"trainer"`` for the one
        :func:`~imolcraft.trainer.dmff_utils.parser_dmffyaml` reads.

    Returns
    -------
    str
        The text of the file.
    """
    if kind not in TEMPLATES:
        raise ValueError(
            f"Unknown template: {kind!r}. Must be one of {list(TEMPLATES)}."
        )
    path = importlib.resources.files("imolcraft.data") / "templates" / f"{kind}.yml"
    return path.read_text(encoding="utf-8")


def main(argv=None):
    """
    Command line: ``python -m imolcraft.config {crafter,trainer}``.

    Prints the template to the standard output, to be redirected into the
    file to edit.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0.
    """
    p = argparse.ArgumentParser(
        prog="python -m imolcraft.config",
        description="Print a commented template of a YAML input file.")
    p.add_argument("kind", choices=TEMPLATES,
                   help="crafter: the file Crafter reads; "
                        "trainer: the file parser_dmffyaml reads")
    a = p.parse_args(argv)
    print(template(a.kind), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
