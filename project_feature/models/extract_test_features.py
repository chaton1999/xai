#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extract PhysNet features and test-set prediction errors for one checkpoint.

Python compatibility
--------------------
Compatible with Python 3.5:
    - no f-strings
    - no variable annotations
    - no "from __future__ import annotations"

The script uses the supplied DataContainer and DataProvider settings from training.
When --test_set_npz exists, it verifies the split metadata AND all reference arrays
before evaluating a model. A different split is rejected, even with --overwrite.
structure_ids are positions in test-set order, not original dataset row indices.

One output NPZ is written per model/checkpoint.

Main saved arrays
-----------------
Reference data:
    structure_ids        (Ntest,)
    Z                    (Ntest, Natoms)
    R                    (Ntest, Natoms, 3)
    E_ref                (Ntest,)
    F_ref                (Ntest, Natoms, 3)
    D_ref                (Ntest, 3)
    Q_total_ref          (Ntest,)

Predictions:
    E_pred               (Ntest,)
    F_pred               (Ntest, Natoms, 3)
    D_pred               (Ntest, 3)
    Q_atom_pred          (Ntest, Natoms)
    Q_total_pred         (Ntest,)

Features:
    act_interaction      (Ntest, Nmodules, Natoms, Nfeatures)
    act_output           (Ntest, Nmodules, Natoms, Nfeatures)

Checkpoint-level errors:
    EMAE_eV
    ERMSE_eV
    EME_eV

    FMAE_eVA
    FRMSE_eVA
    FME_eVA

    DMAE
    DRMSE
    DME

    QTOTAL_MAE
    QTOTAL_RMSE
    QTOTAL_ME

Important
---------
QTOTAL errors refer to total molecular charge:

    Q_total_pred = sum_a q_a

They are not atom-wise partial-charge errors.
The calculator may constrain its returned charges to the requested total charge.
Consequently these charge metrics need not equal raw-charge metrics in predict_mae.py.
Dipoles are sum(q_i R_i); reference dipoles must use the same units and origin.
"""

import argparse
import os
import re
import sys
import shlex
import tempfile

import numpy as np

# Import legacy PhysNet/ASE only when needed, so --help works without TensorFlow.


# ============================================================
# Constants
# ============================================================

EV_TO_KCAL = 23.06035


# ============================================================
# Argument parser
# ============================================================

class MyArgumentParser(argparse.ArgumentParser):

    def convert_arg_line_to_args(self, arg_line):
        line = arg_line.strip()

        if not line:
            return []

        if line.startswith("#"):
            return []

        return shlex.split(line, comments=True)


parser = MyArgumentParser(
    fromfile_prefix_chars="@",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter
)


# ============================================================
# Architecture arguments from the PhysNet input file
# ============================================================

parser.add_argument("--restart", type=str, default=None)

parser.add_argument("--num_features", type=int, default=128)
parser.add_argument("--num_basis", type=int, default=64)
parser.add_argument("--num_blocks", type=int, default=5)

parser.add_argument("--num_residual_atomic", type=int, default=2)
parser.add_argument("--num_residual_interaction", type=int, default=3)
parser.add_argument("--num_residual_output", type=int, default=1)

parser.add_argument("--cutoff", type=float, default=10.0)

parser.add_argument("--use_electrostatic", type=int, default=1)
parser.add_argument("--use_dispersion", type=int, default=0)

parser.add_argument("--grimme_s6", type=float, default=1.0000)
parser.add_argument("--grimme_s8", type=float, default=2.3550)
parser.add_argument("--grimme_a1", type=float, default=0.5238)
parser.add_argument("--grimme_a2", type=float, default=3.5016)


# ============================================================
# Dataset and split arguments
# ============================================================

parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--num_train", type=int, required=True)
parser.add_argument("--num_valid", type=int, required=True)
parser.add_argument("--seed", type=int, required=True)

parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--valid_batch_size", type=int, default=1)


# ============================================================
# Training parameters saved as metadata
# ============================================================

parser.add_argument("--force_weight", type=float, default=np.nan)
parser.add_argument("--charge_weight", type=float, default=np.nan)
parser.add_argument("--dipole_weight", type=float, default=np.nan)

parser.add_argument("--max_steps", type=int, default=0)
parser.add_argument("--learning_rate", type=float, default=np.nan)
parser.add_argument("--ema_decay", type=float, default=np.nan)
parser.add_argument("--keep_prob", type=float, default=np.nan)
parser.add_argument("--l2lambda", type=float, default=np.nan)
parser.add_argument("--nhlambda", type=float, default=np.nan)
parser.add_argument("--decay_steps", type=int, default=0)
parser.add_argument("--decay_rate", type=float, default=np.nan)

parser.add_argument("--summary_interval", type=int, default=0)
parser.add_argument("--validation_interval", type=int, default=0)
parser.add_argument("--save_interval", type=int, default=0)
parser.add_argument("--record_run_metadata", type=int, default=0)


# ============================================================
# Extraction arguments
# ============================================================

parser.add_argument(
    "--model_name",
    type=str,
    required=True,
    help="Model label stored in the output NPZ"
)

parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Checkpoint prefix, for example model.ckpt-200"
)

parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output NPZ for one checkpoint"
)

parser.add_argument(
    "--test_set_npz",
    type=str,
    default=None,
    help="Shared reference NPZ: create if missing, otherwise validate split and arrays"
)

parser.add_argument(
    "--test_set_traj",
    type=str,
    default=None,
    help="Optional ASE trajectory containing the fixed test structures"
)

parser.add_argument(
    "--export_test_only",
    action="store_true",
    help="Export the exact test set and stop"
)

parser.add_argument(
    "--validate_test_only",
    action="store_true",
    help="Create or validate shared test references and stop before loading a model"
)

parser.add_argument(
    "--overwrite",
    action="store_true",
    help="Overwrite existing output"
)

parser.add_argument(
    "--float64",
    action="store_true",
    help="Save features as float64 instead of float32"
)

parser.add_argument(
    "--charge",
    type=int,
    default=0,
    help="Total molecular charge passed to NNCalculator"
)


args, unknown_args = parser.parse_known_args()

if unknown_args:
    print("Ignoring unused input arguments:")
    for item in unknown_args:
        print("  {}".format(item))


# ============================================================
# Basic helpers
# ============================================================

def make_parent_directory(path):
    parent = os.path.dirname(os.path.abspath(path))

    if parent and not os.path.isdir(parent):
        os.makedirs(parent)


def as_scalar(value):
    array = np.asarray(value)

    if array.size == 0:
        raise ValueError("Cannot obtain scalar from empty array")

    return float(array.reshape(-1)[0])


def get_checkpoint_step(checkpoint):
    match = re.search(r"model\.ckpt-(\d+)$", checkpoint)

    if match is None:
        return -1

    return int(match.group(1))


def check_checkpoint(checkpoint):
    index_file = checkpoint + ".index"
    data_file = checkpoint + ".data-00000-of-00001"

    missing = []

    if not os.path.isfile(index_file):
        missing.append(index_file)

    if not os.path.isfile(data_file):
        missing.append(data_file)

    if missing:
        message = [
            "Incomplete checkpoint:",
            "  prefix: {}".format(checkpoint),
            "Missing required files:"
        ]

        for item in missing:
            message.append("  {}".format(item))

        raise IOError("\n".join(message))


def atomic_write_npz(output_file, payload):
    make_parent_directory(output_file)
    fd, temporary_file = tempfile.mkstemp(
        prefix=".extract_", suffix=".npz.tmp",
        dir=os.path.dirname(os.path.abspath(output_file))
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **payload)
        os.rename(temporary_file, output_file)
    finally:
        if os.path.exists(temporary_file):
            os.unlink(temporary_file)


def mae_rmse_me(reference, prediction):
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)

    difference = prediction - reference

    mae = float(np.mean(np.abs(difference)))
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    me = float(np.mean(difference))

    return mae, rmse, me


# ============================================================
# Exact test-set extraction
# ============================================================

def convert_batch_to_structure(batch, structure_id):
    Z = np.asarray(batch["Z"], dtype=np.int32).reshape(-1)
    R = np.asarray(batch["R"], dtype=np.float64).reshape(-1, 3)
    F_ref = np.asarray(batch["F"], dtype=np.float64).reshape(-1, 3)

    if len(Z) != R.shape[0]:
        raise ValueError(
            "Structure {}: Z/R atom-count mismatch: {} versus {}".format(
                structure_id,
                len(Z),
                R.shape[0]
            )
        )

    if F_ref.shape != R.shape:
        raise ValueError(
            "Structure {}: force shape {} differs from R shape {}".format(
                structure_id,
                F_ref.shape,
                R.shape
            )
        )

    D_ref = np.asarray(batch["D"], dtype=np.float64).reshape(-1)

    if D_ref.size == 2:
        D_ref = np.append(D_ref, 0.0)

    if D_ref.size != 3:
        raise ValueError(
            "Structure {}: expected three dipole components, got {}".format(
                structure_id,
                D_ref.shape
            )
        )

    return {
        "structure_id": int(structure_id),
        "Z": Z,
        "R": R,
        "E_ref": as_scalar(batch["E"]),
        "F_ref": F_ref,
        "D_ref": D_ref,
        "Q_total_ref": as_scalar(batch["Q"])
    }


def load_exact_test_set():
    from training.DataContainer import DataContainer
    from training.DataProvider import DataProvider

    print("============================================================")
    print("Loading exact DataProvider test set")
    print("============================================================")
    print("Dataset   : {}".format(args.dataset))
    print("num_train : {}".format(args.num_train))
    print("num_valid : {}".format(args.num_valid))
    print("seed      : {}".format(args.seed))

    data = DataContainer(args.dataset)

    provider = DataProvider(
        data,
        args.num_train,
        args.num_valid,
        args.batch_size,
        args.valid_batch_size,
        seed=args.seed
    )

    print("Number of test structures: {}".format(provider.ntest))

    structures = []

    for structure_id in range(provider.ntest):
        batch = provider.get_test_data(structure_id)

        structures.append(
            convert_batch_to_structure(
                batch=batch,
                structure_id=structure_id
            )
        )

    if not structures:
        raise RuntimeError("No test structures were obtained")

    atom_counts = np.asarray(
        [len(item["Z"]) for item in structures],
        dtype=np.int32
    )

    unique_atom_counts = np.unique(atom_counts)

    if unique_atom_counts.size != 1:
        raise RuntimeError(
            "This script expects a fixed atom count. Found: {}".format(
                unique_atom_counts.tolist()
            )
        )

    return structures


def stack_reference_data(structures):
    references = {
        "structure_ids": np.asarray(
            [item["structure_id"] for item in structures],
            dtype=np.int64
        ),

        "Z": np.stack(
            [item["Z"] for item in structures],
            axis=0
        ),

        "R": np.stack(
            [item["R"] for item in structures],
            axis=0
        ),

        "E_ref": np.asarray(
            [item["E_ref"] for item in structures],
            dtype=np.float64
        ),

        "F_ref": np.stack(
            [item["F_ref"] for item in structures],
            axis=0
        ),

        "D_ref": np.stack(
            [item["D_ref"] for item in structures],
            axis=0
        ),

        "Q_total_ref": np.asarray(
            [item["Q_total_ref"] for item in structures],
            dtype=np.float64
        )
    }

    for key, value in references.items():
        if not np.all(np.isfinite(value)):
            raise ValueError("Non-finite reference values in '{}'".format(key))
    return references


def save_test_set_npz(output_file, references):
    if os.path.isfile(output_file):
        expected_metadata = {
            "dataset": np.asarray([os.path.abspath(args.dataset)]),
            "num_train": np.asarray([args.num_train]),
            "num_valid": np.asarray([args.num_valid]),
            "seed": np.asarray([args.seed])
        }
        with np.load(output_file, allow_pickle=False) as existing:
            for key, expected in list(expected_metadata.items()) + list(references.items()):
                if key not in existing.files or not np.array_equal(existing[key], expected):
                    raise ValueError(
                        "Shared test-set mismatch for '{}': {}. "
                        "Check dataset, split settings and structure order. "
                        "Use a different reference path for a different dataset; "
                        "--overwrite never replaces a different shared test set.".format(
                            key, output_file
                        )
                    )
        print("Validated shared test-set NPZ: {}".format(output_file))
        return

    payload = dict(references)

    payload.update({
        "dataset": np.asarray(
            [os.path.abspath(args.dataset)]
        ),

        "num_train": np.asarray(
            [args.num_train],
            dtype=np.int64
        ),

        "num_valid": np.asarray(
            [args.num_valid],
            dtype=np.int64
        ),

        "seed": np.asarray(
            [args.seed],
            dtype=np.int64
        )
    })

    atomic_write_npz(output_file, payload)

    print("Saved fixed test-set NPZ:")
    print("  {}".format(output_file))


def save_test_set_trajectory(output_file, structures):
    from ase import Atoms
    from ase.io import Trajectory

    if os.path.isfile(output_file):
        print("Keeping existing test-set trajectory:")
        print("  {}".format(output_file))
        return

    make_parent_directory(output_file)

    fd, temporary_file = tempfile.mkstemp(
        prefix=".test_set_", suffix=".traj",
        dir=os.path.dirname(os.path.abspath(output_file))
    )
    os.close(fd)
    trajectory = Trajectory(temporary_file, mode="w")

    try:
        for structure in structures:
            atoms = Atoms(
                numbers=structure["Z"],
                positions=structure["R"]
            )

            atoms.info["test_structure_id"] = int(
                structure["structure_id"]
            )

            atoms.info["E_ref_eV"] = float(
                structure["E_ref"]
            )

            atoms.info["Q_total_ref"] = float(
                structure["Q_total_ref"]
            )

            atoms.info["D_ref_x"] = float(
                structure["D_ref"][0]
            )

            atoms.info["D_ref_y"] = float(
                structure["D_ref"][1]
            )

            atoms.info["D_ref_z"] = float(
                structure["D_ref"][2]
            )

            atoms.arrays["F_ref"] = np.asarray(
                structure["F_ref"],
                dtype=np.float64
            )

            trajectory.write(atoms)

    finally:
        trajectory.close()

    os.rename(temporary_file, output_file)

    print("Saved fixed test-set trajectory:")
    print("  {}".format(output_file))


# ============================================================
# Calculator construction
# ============================================================

def initialize_calculator(checkpoint, atoms0):
    from NNCalculator_energy_module_out.NNCalculator import NNCalculator

    calculator = NNCalculator(
        checkpoint=checkpoint,
        atoms=atoms0,
        charge=args.charge,

        F=args.num_features,
        K=args.num_basis,
        num_blocks=args.num_blocks,

        num_residual_atomic=args.num_residual_atomic,
        num_residual_interaction=args.num_residual_interaction,
        num_residual_output=args.num_residual_output,

        sr_cut=args.cutoff,

        use_electrostatic=(args.use_electrostatic == 1),
        use_dispersion=(args.use_dispersion == 1),

        s6=args.grimme_s6,
        s8=args.grimme_s8,
        a1=args.grimme_a1,
        a2=args.grimme_a2
    )

    required_attributes = (
        "representation",
        "output_representation"
    )

    for name in required_attributes:
        if not hasattr(calculator, name):
            raise RuntimeError(
                "Modified NNCalculator does not expose '{}'".format(name)
            )

    return calculator


def validate_feature_array(
    array,
    expected_modules,
    expected_atoms,
    expected_features,
    name,
    structure_id
):
    expected_shape = (
        expected_modules,
        expected_atoms,
        expected_features
    )

    if array.shape != expected_shape:
        raise ValueError(
            "{} shape mismatch for structure {}:\n"
            "  expected {}\n"
            "  obtained {}".format(
                name,
                structure_id,
                expected_shape,
                array.shape
            )
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Non-finite values in {} for structure {}".format(
                name,
                structure_id
            )
        )


# ============================================================
# Feature and prediction extraction
# ============================================================

def extract_checkpoint(checkpoint, structures):
    from ase import Atoms

    atoms0 = Atoms(
        numbers=structures[0]["Z"],
        positions=structures[0]["R"]
    )

    calculator = initialize_calculator(
        checkpoint=checkpoint,
        atoms0=atoms0
    )

    interaction_list = []
    output_list = []

    E_pred_list = []
    F_pred_list = []
    D_pred_list = []

    Q_atom_pred_list = []
    Q_total_pred_list = []

    total_structures = len(structures)

    for structure_index, structure in enumerate(structures):
        atoms = Atoms(
            numbers=structure["Z"],
            positions=structure["R"]
        )

        atoms.set_calculator(calculator)

        # Trigger model evaluation.
        E_pred = atoms.get_potential_energy()

        # These values normally reuse the ASE calculation cache.
        F_pred = np.asarray(atoms.get_forces(), dtype=np.float64)
        Q_atom_pred = np.asarray(atoms.get_charges(), dtype=np.float64).reshape(-1)
        if F_pred.shape != structure["R"].shape or Q_atom_pred.shape != structure["Z"].shape:
            raise ValueError("Prediction shape mismatch for structure {}".format(structure_index))
        for name, values in (("energy", E_pred), ("forces", F_pred), ("charges", Q_atom_pred)):
            if not np.all(np.isfinite(values)):
                raise ValueError("Non-finite predicted {} at structure {}".format(name, structure_index))

        R = atoms.get_positions()

        D_pred = np.dot(Q_atom_pred, R)
        D_pred = np.asarray(D_pred, dtype=np.float64).reshape(-1)

        if D_pred.size == 2:
            D_pred = np.append(D_pred, 0.0)

        if D_pred.size != 3:
            raise ValueError(
                "Unexpected predicted dipole shape for structure {}: {}".format(
                    structure_index,
                    D_pred.shape
                )
            )

        Q_total_pred = float(np.sum(Q_atom_pred))

        # ----------------------------------------------------
        # Interaction representation
        # ----------------------------------------------------
        interaction_full = np.asarray(
            calculator.representation
        )

        if interaction_full.shape[0] == args.num_blocks + 1:
            interaction = interaction_full[1:]

        elif interaction_full.shape[0] == args.num_blocks:
            interaction = interaction_full

        else:
            raise ValueError(
                "Unexpected interaction representation shape for "
                "structure {}: {}".format(
                    structure_index,
                    interaction_full.shape
                )
            )

        # ----------------------------------------------------
        # Output-block representation
        # ----------------------------------------------------
        output = np.asarray(
            calculator.output_representation
        )

        validate_feature_array(
            array=interaction,
            expected_modules=args.num_blocks,
            expected_atoms=len(structure["Z"]),
            expected_features=args.num_features,
            name="act_interaction",
            structure_id=structure_index
        )

        validate_feature_array(
            array=output,
            expected_modules=args.num_blocks,
            expected_atoms=len(structure["Z"]),
            expected_features=args.num_features,
            name="act_output",
            structure_id=structure_index
        )

        interaction_list.append(np.array(interaction, copy=True))
        output_list.append(np.array(output, copy=True))

        E_pred_list.append(float(E_pred))

        F_pred_list.append(
            np.asarray(F_pred, dtype=np.float64)
        )

        D_pred_list.append(D_pred)

        Q_atom_pred_list.append(
            np.asarray(Q_atom_pred, dtype=np.float64)
        )

        Q_total_pred_list.append(Q_total_pred)

        print(
            "Structure {:4d}/{:4d} | "
            "E={: .10f} | "
            "interaction={} | output={}".format(
                structure_index + 1,
                total_structures,
                float(E_pred),
                interaction.shape,
                output.shape
            )
        )

    storage_dtype = np.float64 if args.float64 else np.float32

    extracted = {
        "act_interaction": np.asarray(
            interaction_list,
            dtype=storage_dtype
        ),

        "act_output": np.asarray(
            output_list,
            dtype=storage_dtype
        ),

        "E_pred": np.asarray(
            E_pred_list,
            dtype=np.float64
        ),

        "F_pred": np.asarray(
            F_pred_list,
            dtype=np.float64
        ),

        "D_pred": np.asarray(
            D_pred_list,
            dtype=np.float64
        ),

        "Q_atom_pred": np.asarray(
            Q_atom_pred_list,
            dtype=np.float64
        ),

        "Q_total_pred": np.asarray(
            Q_total_pred_list,
            dtype=np.float64
        )
    }

    # Try to close the TensorFlow session.
    for session_name in ("sess", "session"):
        session = getattr(calculator, session_name, None)

        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    return extracted


# ============================================================
# Error calculation
# ============================================================

def calculate_errors(references, extracted):
    E_mae, E_rmse, E_me = mae_rmse_me(
        references["E_ref"],
        extracted["E_pred"]
    )

    F_mae, F_rmse, F_me = mae_rmse_me(
        references["F_ref"].reshape(-1),
        extracted["F_pred"].reshape(-1)
    )

    D_mae, D_rmse, D_me = mae_rmse_me(
        references["D_ref"].reshape(-1),
        extracted["D_pred"].reshape(-1)
    )

    Q_mae, Q_rmse, Q_me = mae_rmse_me(
        references["Q_total_ref"],
        extracted["Q_total_pred"]
    )

    metrics = {
        "EMAE_eV": np.asarray([E_mae], dtype=np.float64),
        "ERMSE_eV": np.asarray([E_rmse], dtype=np.float64),
        "EME_eV": np.asarray([E_me], dtype=np.float64),

        "EMAE_kcalmol": np.asarray(
            [E_mae * EV_TO_KCAL],
            dtype=np.float64
        ),

        "ERMSE_kcalmol": np.asarray(
            [E_rmse * EV_TO_KCAL],
            dtype=np.float64
        ),

        "EME_kcalmol": np.asarray(
            [E_me * EV_TO_KCAL],
            dtype=np.float64
        ),

        "FMAE_eVA": np.asarray([F_mae], dtype=np.float64),
        "FRMSE_eVA": np.asarray([F_rmse], dtype=np.float64),
        "FME_eVA": np.asarray([F_me], dtype=np.float64),

        "FMAE_kcalmolA": np.asarray(
            [F_mae * EV_TO_KCAL],
            dtype=np.float64
        ),

        "FRMSE_kcalmolA": np.asarray(
            [F_rmse * EV_TO_KCAL],
            dtype=np.float64
        ),

        "FME_kcalmolA": np.asarray(
            [F_me * EV_TO_KCAL],
            dtype=np.float64
        ),

        "DMAE": np.asarray([D_mae], dtype=np.float64),
        "DRMSE": np.asarray([D_rmse], dtype=np.float64),
        "DME": np.asarray([D_me], dtype=np.float64),

        "QTOTAL_MAE": np.asarray([Q_mae], dtype=np.float64),
        "QTOTAL_RMSE": np.asarray([Q_rmse], dtype=np.float64),
        "QTOTAL_ME": np.asarray([Q_me], dtype=np.float64)
    }

    return metrics


# ============================================================
# Save checkpoint result
# ============================================================

def save_checkpoint_output(
    output_file,
    checkpoint,
    references,
    extracted,
    metrics
):
    checkpoint_step = get_checkpoint_step(checkpoint)

    payload = {}

    payload.update(references)
    payload.update(extracted)
    payload.update(metrics)

    payload.update({
        "model_name": np.asarray([args.model_name]),

        "checkpoint_path": np.asarray(
            [os.path.abspath(checkpoint)]
        ),

        "checkpoint_step": np.asarray(
            [checkpoint_step],
            dtype=np.int64
        ),

        "feature_order": np.asarray(
            ["structure,module,atom,feature"]
        ),

        "charge_definition": np.asarray([
            "calculator-returned charges, potentially constrained to total charge"
        ]),

        "act_interaction_description": np.asarray([
            "interaction-block representation; initial embedding removed"
        ]),

        "act_output_description": np.asarray([
            "output-block representation x_i^l before final output projection"
        ]),

        "use_electrostatic": np.asarray(
            [args.use_electrostatic],
            dtype=np.int8
        ),

        "use_dispersion": np.asarray(
            [args.use_dispersion],
            dtype=np.int8
        ),

        "force_weight": np.asarray(
            [args.force_weight],
            dtype=np.float64
        ),

        "charge_weight": np.asarray(
            [args.charge_weight],
            dtype=np.float64
        ),

        "dipole_weight": np.asarray(
            [args.dipole_weight],
            dtype=np.float64
        ),

        "num_features": np.asarray(
            [args.num_features],
            dtype=np.int64
        ),

        "num_blocks": np.asarray(
            [args.num_blocks],
            dtype=np.int64
        ),

        "dataset": np.asarray(
            [os.path.abspath(args.dataset)]
        ),

        "num_train": np.asarray(
            [args.num_train],
            dtype=np.int64
        ),

        "num_valid": np.asarray(
            [args.num_valid],
            dtype=np.int64
        ),

        "seed": np.asarray(
            [args.seed],
            dtype=np.int64
        )
    })

    atomic_write_npz(output_file, payload)

    print("Saved:")
    print("  {}".format(output_file))


# ============================================================
# Main
# ============================================================

def main():
    print("============================================================")
    print("PhysNet fixed-test-set extraction")
    print("============================================================")
    print("Model             : {}".format(args.model_name))
    print("use_electrostatic : {}".format(args.use_electrostatic))
    print("use_dispersion    : {}".format(args.use_dispersion))
    print("W_F               : {}".format(args.force_weight))
    print("W_q               : {}".format(args.charge_weight))
    print("W_d               : {}".format(args.dipole_weight))
    print("============================================================")

    structures = load_exact_test_set()
    references = stack_reference_data(structures)

    print("Reference shapes:")
    for key in sorted(references.keys()):
        print(
            "  {:16s} {}".format(
                key,
                references[key].shape
            )
        )

    if args.test_set_npz is not None:
        save_test_set_npz(
            output_file=os.path.abspath(args.test_set_npz),
            references=references
        )

    if args.test_set_traj is not None:
        save_test_set_trajectory(
            output_file=os.path.abspath(args.test_set_traj),
            structures=structures
        )

    if args.export_test_only or args.validate_test_only:
        if args.test_set_npz is None and args.test_set_traj is None:
            parser.error("Supply --test_set_npz and/or --test_set_traj for reference export")
        print("Test-set export finished.")
        return

    if args.checkpoint is None:
        parser.error(
            "--checkpoint is required for extraction"
        )

    if args.output is None:
        parser.error(
            "--output is required unless --export_test_only is used"
        )

    checkpoint = os.path.abspath(args.checkpoint)
    output_file = os.path.abspath(args.output)

    check_checkpoint(checkpoint)

    if os.path.isfile(output_file) and not args.overwrite:
        print("Output already exists; skipping:")
        print("  {}".format(output_file))
        return

    print("Checkpoint:")
    print("  {}".format(checkpoint))

    extracted = extract_checkpoint(
        checkpoint=checkpoint,
        structures=structures
    )

    metrics = calculate_errors(
        references=references,
        extracted=extracted
    )

    print("============================================================")
    print("Checkpoint metrics")
    print("============================================================")
    print(
        "EMAE   = {: .8f} eV = {: .8f} kcal/mol".format(
            metrics["EMAE_eV"][0],
            metrics["EMAE_kcalmol"][0]
        )
    )
    print(
        "FMAE   = {: .8f} eV/A = {: .8f} kcal/mol/A".format(
            metrics["FMAE_eVA"][0],
            metrics["FMAE_kcalmolA"][0]
        )
    )
    print(
        "DMAE   = {: .8f}".format(
            metrics["DMAE"][0]
        )
    )
    print(
        "QTM MAE = {: .8f}".format(
            metrics["QTOTAL_MAE"][0]
        )
    )

    save_checkpoint_output(
        output_file=output_file,
        checkpoint=checkpoint,
        references=references,
        extracted=extracted,
        metrics=metrics
    )

    print("Interaction feature shape:")
    print("  {}".format(extracted["act_interaction"].shape))

    print("Output feature shape:")
    print("  {}".format(extracted["act_output"].shape))

    print("============================================================")
    print("Finished successfully")
    print("============================================================")


if __name__ == "__main__":
    main()
