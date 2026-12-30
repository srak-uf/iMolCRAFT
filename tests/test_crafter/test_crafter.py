from imolcraft.config import template
from imolcraft.crafter import molinfo
from imolcraft.crafter.molinfo import Crafter
import inspect
import os
import shutil
import warnings
import numpy as np
from ase import Atoms
from ase.io import write
from ase.units import Hartree
import pytest


class TestCrafter_crystal:
    @pytest.fixture
    def init_crafter(self):
        self.crafter = Crafter()

    def test_loadyaml(self, init_crafter):
        self.crafter.from_yaml(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "craft_params.yml"
            )
        )
        ffparams = self.crafter.params_geoopt
        params_charge = self.crafter.params_charge
        params_ff = self.crafter.params_ff
        structure = self.crafter.structure
        assert ffparams['basis'] == '6-311+g(2d,p)'
        assert ffparams['method'] == 'wb97xd'
        assert ffparams['software'] == 'psi4'
        assert params_charge['type'] == 'resp'
        assert params_charge['basis'] == '6-31g(d)'
        assert params_charge['method'] == 'hf'
        assert params_charge['software'] == 'psi4'
        assert params_ff['fftype'] == 'gaff-2.11'
        assert params_ff['iontype'] == 'amber/ions/ionsff99_tip3p.xml'
        assert params_ff['charge_scale_ion'] == 0.8
        assert params_ff['charge_scale_neutral'] == 1.0
        assert structure['type'] == 'crystal'
        assert structure['repeat'] == [1, 1, 2]

    def test_prep_woqm(self, init_crafter):
        import tempfile
        import shutil
        
        # Create a temporary directory for this test
        test_dir = tempfile.mkdtemp()
        original_dir = os.getcwd()
        
        try:
            os.chdir(test_dir)
            
            self.crafter.from_yaml(
                os.path.join(
                    os.path.dirname(__file__),
                    "..",
                    "data",
                    "craft_params.yml"
                )
            )
            self.crafter.prep(do_opt=False, do_charge=False)
            assert len(self.crafter.molatoms) == 8
            assert self.crafter.mol_info["MOL_0"]["netcharge"] == -1  # BH4-
            assert self.crafter.mol_info["MOL_1"]["netcharge"] == 1  # Li+
            
            # Check that PDB files with bonds were created by get_molecule_off() in subdirectories
            assert os.path.exists("MOL_0/MOL_0_bonds.pdb"), "MOL_0/MOL_0_bonds.pdb was not created"
            assert os.path.exists("MOL_1/MOL_1_bonds.pdb"), "MOL_1/MOL_1_bonds.pdb was not created"
            
        finally:
            os.chdir(original_dir)
            shutil.rmtree(test_dir)

    @pytest.mark.qm
    def test_prep_and_build(self, init_crafter):
        import tempfile
        import shutil
        
        # Create a temporary directory for this test
        test_dir = tempfile.mkdtemp()
        original_dir = os.getcwd()
        
        try:
            os.chdir(test_dir)
            
            self.crafter.from_yaml(
                os.path.join(
                    os.path.dirname(__file__),
                    "..",
                    "data",
                    "craft_params.yml"
                )
            )
            # The level of theory of the yaml only makes Psi4 slower
            self.crafter.params_geoopt.update(method="hf", basis="6-31g")
            self.crafter.prep(do_opt=True, do_charge=True)
            assert len(self.crafter.mol_info["MOL_0"]["partial_charges"]) == 5
            MOL0_charges = self.crafter.mol_info["MOL_0"]["partial_charges"]
            assert np.isclose(np.sum(MOL0_charges), -0.8)
            assert np.isclose(MOL0_charges[0], 0.11043248565777526, atol=1e-4)
            assert np.isclose(MOL0_charges[1], MOL0_charges[2], atol=1e-4)
            assert np.isclose(MOL0_charges[1], MOL0_charges[3], atol=1e-4)
            assert np.isclose(MOL0_charges[1], MOL0_charges[4], atol=1e-4)

            self.crafter.build()
            
            # Verify that PDB files with bonds were created in subdirectories
            assert os.path.exists("supercell_bonds.pdb"), "supercell_bonds.pdb was not created"
            assert os.path.exists("MOL_0/MOL_0_bonds.pdb"), "MOL_0/MOL_0_bonds.pdb was not created"
            assert os.path.exists("MOL_1/MOL_1_bonds.pdb"), "MOL_1/MOL_1_bonds.pdb was not created"
            
        finally:
            os.chdir(original_dir)
            shutil.rmtree(test_dir)


class TestCrafter_liquid:
    @pytest.fixture
    def init_crafter(self):
        self.crafter = Crafter()
        self.crafter.from_yaml(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "data",
                "craft_params.yml"
            )
        )
        self.crafter.structure = {}
        self.crafter.structure["type"] = "liquid"
        self.crafter.structure["molecules"] = ["CH4.pdb"]
        atoms = Atoms('CH4', [(-1.397, 1.740, 0.000),
                              (-1.041, 0.731, 0.000),
                              (-1.041, 2.244, 0.874),
                              (-1.041, 2.244, -0.874),
                              (-2.467, 1.740, 0.000)])
        write("CH4.pdb", atoms)

    @pytest.mark.qm
    def test_prep_liq(self, init_crafter):
        self.crafter.structure["fixed_property"] = "nmols"
        self.crafter.structure["priority_property"] = "cell"
        self.crafter.structure["nmols"] = [5]
        self.crafter.structure["density_kgm3"] = 0.5
        self.crafter.structure["cell_A"] = [10.0, 10.0, 10.0]
        self.crafter.prep(do_opt=False, do_charge=True)
        self.crafter.build()


class TestCrafter_function():
    @pytest.fixture
    def init_crafter(self):
        self.crafter = Crafter()
        self.atoms = Atoms("CH3CH3",
                           positions=[[-2.79452060, 1.06849313, 0.00000000],
                                      [-2.43786617, 0.05968313, 0.00000000],
                                      [-2.43784776, 1.57289132, -0.87365150],
                                      [-3.86452060, 1.06850632, 0.00000000],
                                      [-2.28117838, 1.79444941, 1.25740497],
                                      [-2.63623472, 2.80382250, 1.25642745],
                                      [-2.63944749, 1.29118098, 2.13105486],
                                      [-1.21118019, 1.79274272, 1.25838372]])

    def test_append_fromAtomsList(self, init_crafter):
        self.crafter.append_fromAtomsList([self.atoms], "ethane")
        assert "ethane" in self.crafter.mol_info
        assert self.crafter.mol_info["ethane"]["aseatoms_list"][0] == self.atoms

    def test_get_partial_charges(self, init_crafter):
        self.crafter.append_fromAtomsList([self.atoms], "ethane")
        self.crafter.get_partial_charges(software="psi4")
        assert len(self.crafter.mol_info["ethane"]["partial_charges"]) == 8
        assert np.isclose(
            np.sum(self.crafter.mol_info["ethane"]["partial_charges"]), 0.0, atol=1e-4)

    def test_get_ffxml(self, init_crafter):
        self.crafter.append_fromAtomsList([self.atoms], "ethane")
        self.crafter.params_ff = {
            "fftype": "gaff-2.11"
        }
        self.crafter.get_partial_charges(software="psi4")
        self.crafter.get_ffxml()


def test_get_dihedral_qm_passes_reuse_on_to_the_scan(tmp_path, monkeypatch):
    from imolcraft.calculator import DihedralCalculator

    calls = []
    monkeypatch.setattr(
        DihedralCalculator, "do_qmscan", lambda self, **kwargs: calls.append(kwargs)
    )
    ethane = Atoms(
        "CH3CH3",
        positions=[
            [-2.79452060, 1.06849313, 0.0],
            [-2.43786617, 0.05968313, 0.0],
            [-2.43784776, 1.57289132, -0.87365150],
            [-3.86452060, 1.06850632, 0.0],
            [-2.28117838, 1.79444941, 1.25740497],
            [-2.63623472, 2.80382250, 1.25642745],
            [-2.63944749, 1.29118098, 2.13105486],
            [-1.21118019, 1.79274272, 1.25838372],
        ],
    )
    crafter = Crafter()
    crafter.append_fromAtomsList([ethane], "E")
    crafter.mol_info["E"]["netcharge"] = 0

    crafter.get_dihedral_qm()
    crafter.get_dihedral_qm(reuse=True)
    assert calls == [
        {"do_calc": True, "reuse": False},
        {"do_calc": True, "reuse": True},
    ]


#: Two steps of a Gaussian optimization of water, reduced to what ASE reads.
G16_OPT_LOG = """
 Input orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.000000    0.000000    0.000000
      2          1           0        1.100000    0.000000    0.000000
      3          1           0        0.000000    1.100000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RHF) =  -74.9000000000     A.U. after    9 cycles
 Input orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          8           0        0.010000    0.010000    0.000000
      2          1           0        0.980000    0.000000    0.000000
      3          1           0        0.000000    0.980000    0.000000
 ---------------------------------------------------------------------
 SCF Done:  E(RHF) =  -74.9600000000     A.U. after    9 cycles
"""


def test_g16_optstructure_is_the_optimized_geometry(tmp_path, monkeypatch):
    """Gaussian is replaced by a script that prints the log above"""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "opt.log").write_text(G16_OPT_LOG)
    g16 = tmp_path / "g16"
    g16.write_text(
        f'#!/bin/sh\necho run >> "{tmp_path}/runs"\ncat "{tmp_path}/opt.log"\n'
    )
    g16.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)

    water = Atoms("OH2", positions=[[0, 0, 0], [1.1, 0, 0], [0, 1.1, 0]])
    crafter = Crafter()
    crafter.append_fromAtomsList([water], "W")
    crafter.mol_info["W"]["netcharge"] = 0
    crafter.get_optstructure(software="g16")

    stable = crafter.mol_info["W"]["aseatoms_stable"]
    assert stable.positions[1] == pytest.approx([0.98, 0.0, 0.0])
    assert stable.get_potential_energy() == pytest.approx(-74.96 * Hartree)
    # reading the energy of the moved atoms must not start Gaussian again
    assert (tmp_path / "runs").read_text().splitlines() == ["run"]


#: The level of theory of RESP written directly under ``charge``, as the test
#: YAML still has it. Nothing reads it there: it belongs under charge.params.
MISPLACED_RESP_LEVEL = "  basis: 6-31g(d)\n  method: hf\n"


def _edited_craft_yaml(tmp_path, old="", new="", misplaced=False):
    """
    The test YAML in tmp_path with ``old`` replaced once by ``new``

    The misplaced level of theory is taken out unless ``misplaced`` asks for it,
    so that only the edit under test can raise a warning.
    """
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    shutil.copy(os.path.join(data_dir, "LiBH4.cif"), tmp_path / "LiBH4.cif")
    with open(os.path.join(data_dir, "craft_params.yml")) as f:
        text = f.read()
    assert MISPLACED_RESP_LEVEL in text
    if not misplaced:
        text = text.replace(MISPLACED_RESP_LEVEL, "")
    assert old in text
    (tmp_path / "craft_params.yml").write_text(text.replace(old, new, 1))
    return str(tmp_path / "craft_params.yml")


def test_from_yaml_reads_a_valid_file_without_a_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        Crafter(_edited_craft_yaml(tmp_path))


def test_from_yaml_reports_a_level_of_theory_outside_charge_params(tmp_path):
    """It was dropped without a word, and RESP ran at its default level"""
    message = "the charge section.*'basis', 'method'.*Valid keys are: keys, params, software, type"
    with pytest.warns(UserWarning, match=message):
        Crafter(_edited_craft_yaml(tmp_path, misplaced=True))


@pytest.mark.parametrize("old, new, message", [
    ("charge_scale_ion:", "charge_scale_ions:",
     r"the forcefield section.*'charge_scale_ions' \(did you mean 'charge_scale_ion'\?\)"),
    # a key of a liquid in the structure of a crystal
    ("  repeat: [1,1,2]\n", "  repeat: [1,1,2]\n  nmols: [1, 1]\n",
     r"the structure section \(type crystal\).*'nmols'"),
    # Psi4 takes the method and the basis only
    ("  software: psi4\ncharge:", "  software: psi4\n  opt: maxcycle=256\ncharge:",
     r"the geoopt section \(software psi4\).*'opt'"),
    ("  type: crystal\n", "  type: cristal\n", "structure.type is 'cristal'"),
    # not hashable, which made the check itself fail
    ("  type: crystal\n", "  type: [crystal]\n", r"structure.type is \['crystal'\]"),
])
def test_from_yaml_reports_an_unknown_key(tmp_path, old, new, message):
    with pytest.warns(UserWarning, match=message):
        Crafter(_edited_craft_yaml(tmp_path, old, new))


def test_from_yaml_leaves_the_keywords_of_gaussian_alone(tmp_path):
    """With g16 every further key of geoopt is handed to the ASE calculator"""
    yml = _edited_craft_yaml(
        tmp_path,
        "  software: psi4\ncharge:",
        "  software: g16\n  opt: maxcycle=256\n  nprocshared: 8\ncharge:",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        crafter = Crafter(yml)
    assert crafter.params_geoopt["nprocshared"] == 8


def test_from_yaml_knows_the_arguments_the_sections_are_passed_as(tmp_path):
    """
    prep() hands geoopt to get_optstructure and charge to get_partial_charges
    as keyword arguments, so their own arguments are keys of the YAML too
    """
    def arguments(method):
        return {
            name for name, parameter in inspect.signature(method).parameters.items()
            if parameter.kind is parameter.POSITIONAL_OR_KEYWORD
        } - {"self"}

    assert arguments(Crafter.get_optstructure) <= set(molinfo.PSI4_GEOOPT_KEYS)
    # params_ff is given by prep() itself and cannot come from the section
    assert arguments(Crafter.get_partial_charges) - {"params_ff"} <= set(
        molinfo.CHARGE_KEYS
    )

    yml = _edited_craft_yaml(
        tmp_path, "  software: psi4\ncharge:",
        "  software: psi4\n  rmsd: 0.1\n  do_calc: false\ncharge:\n  keys: []",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert Crafter(yml).params_geoopt["rmsd"] == 0.1


def test_from_yaml_leaves_a_section_that_is_not_a_mapping_alone(tmp_path):
    """It was never looked into before something used it, e.g. prep(do_opt=False)"""
    yml = tmp_path / "craft_params.yml"
    text = open(_edited_craft_yaml(tmp_path)).read()
    yml.write_text("geoopt: disabled\n" + text[text.index("charge:"):])
    assert Crafter(str(yml)).params_geoopt == "disabled"


def test_from_yaml_names_the_missing_sections(tmp_path):
    yml = tmp_path / "craft_params.yml"
    text = open(_edited_craft_yaml(tmp_path)).read()
    yml.write_text(text[:text.index("forcefield:")] + text[text.index("structure:"):])
    with pytest.raises(KeyError, match=r"Missing sections.*\['forcefield'\]"):
        Crafter(str(yml))


def test_from_yaml_accepts_an_empty_section(tmp_path):
    """A section left empty reads as None, e.g. geoopt when prep(do_opt=False)"""
    yml = tmp_path / "craft_params.yml"
    text = open(_edited_craft_yaml(tmp_path)).read()
    yml.write_text("geoopt:\n" + text[text.index("charge:"):])
    assert Crafter(str(yml)).params_geoopt is None


def test_the_crafter_template_is_read_without_a_warning(tmp_path):
    (tmp_path / "craft_params.yml").write_text(template("crafter"))
    (tmp_path / "structure.cif").touch()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        crafter = Crafter(str(tmp_path / "craft_params.yml"))
    assert crafter.structure["type"] == "crystal"


def test_the_liquid_block_of_the_crafter_template_is_read_without_a_warning(tmp_path):
    """It replaces the crystal section, as the template says"""
    text = template("crafter")
    head = text[:text.index("# A crystal")]
    block = text[text.index("# structure:\n"):]
    liquid = "".join(line.removeprefix("# ") for line in block.splitlines(True))
    (tmp_path / "craft_params.yml").write_text(head + liquid)
    for name in ("Li.pdb", "BF4.pdb", "SL.pdb"):
        (tmp_path / name).touch()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        crafter = Crafter(str(tmp_path / "craft_params.yml"))
    assert crafter.structure["type"] == "liquid"
    assert len(crafter.structure["molecules"]) == 3
