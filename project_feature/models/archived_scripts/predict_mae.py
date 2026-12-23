#!/usr/bin/env python3
import os
import re
import argparse
import numpy as np
import tensorflow as tf

from neural_network.NeuralNetwork import *
from neural_network.activation_fn import *
from training.DataContainer import *
from training.DataProvider import *


# ============================================================
# Notes
# ============================================================
# This script evaluates all complete checkpoints in a directory.
#
# It evaluates TEST SET only.
#
# For every checkpoint, it computes:
#   Energy MAE/RMSE
#   Force MAE/RMSE
#   Dipole MAE/RMSE
#   Total charge MAE/RMSE
#
# Output:
#   checkpoint_mae_test.dat
#   best_checkpoint_by_test_energy_mae.dat
#
# Optional:
#   --save_predictions
#   writes one Energy_test_step_XXXX.dat file per checkpoint.
#
# Checkpoint type:
#   elec:
#       .meta file is NOT required
#       required files:
#           model.ckpt-N.index
#           model.ckpt-N.data-00000-of-00001
#
#   noelec:
#       .meta file IS required
#       required files:
#           model.ckpt-N.index
#           model.ckpt-N.meta
#           model.ckpt-N.data-00000-of-00001
#
# Run examples:
#
#   python predict_mae.py @run_malonaldehyde_tl.inp \
#       --checkpoint_dir elec \
#       --ckpt_type elec
#
#   python predict_mae.py @run_malonaldehyde_tl.inp \
#       --checkpoint_dir noelec \
#       --ckpt_type noelec
#
# Important:
#   Energy unit from model: eV
#   Force unit from model : eV/Angstrom
#   Energy conversion    : 1 eV = 23.06035 kcal/mol
# ============================================================


EV_TO_KCAL = 23.06035


# ============================================================
# Argument parser that ignores blank lines/comments in @input files
# ============================================================
class MyArgumentParser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, arg_line):
        arg_line = arg_line.strip()

        if not arg_line:
            return []

        if arg_line.startswith("#"):
            return []

        return [arg_line]


parser = MyArgumentParser(fromfile_prefix_chars='@')


# ============================================================
# Original training/input arguments
# ============================================================
parser.add_argument("--restart", type=str, default=None)

parser.add_argument("--num_features", type=int)
parser.add_argument("--num_basis", type=int)
parser.add_argument("--num_blocks", type=int)
parser.add_argument("--num_residual_atomic", type=int)
parser.add_argument("--num_residual_interaction", type=int)
parser.add_argument("--num_residual_output", type=int)
parser.add_argument("--cutoff", type=float)

parser.add_argument("--use_electrostatic", type=int)
parser.add_argument("--use_dispersion", type=int)

parser.add_argument("--grimme_s6", default=None, type=float)
parser.add_argument("--grimme_s8", default=None, type=float)
parser.add_argument("--grimme_a1", default=None, type=float)
parser.add_argument("--grimme_a2", default=None, type=float)

parser.add_argument("--dataset", type=str)
parser.add_argument("--num_train", type=int)
parser.add_argument("--num_valid", type=int)
parser.add_argument("--seed", type=int)

parser.add_argument("--max_steps", type=int)
parser.add_argument("--learning_rate", type=float)
parser.add_argument("--ema_decay", type=float)
parser.add_argument("--keep_prob", type=float)
parser.add_argument("--l2lambda", type=float)
parser.add_argument("--nhlambda", type=float)
parser.add_argument("--decay_steps", type=int)
parser.add_argument("--decay_rate", type=float)

parser.add_argument("--batch_size", type=int)
parser.add_argument("--valid_batch_size", type=int)

parser.add_argument("--force_weight", type=float)
parser.add_argument("--charge_weight", type=float)
parser.add_argument("--dipole_weight", type=float)

parser.add_argument("--summary_interval", type=int)
parser.add_argument("--validation_interval", type=int)
parser.add_argument("--save_interval", type=int)
parser.add_argument("--record_run_metadata", type=int)


# ============================================================
# Arguments for checkpoint scanning
# ============================================================
parser.add_argument(
    "--checkpoint_dir",
    type=str,
    default="elec",
    help="Directory containing model.ckpt-* checkpoint files"
)

parser.add_argument(
    "--ckpt_type",
    type=str,
    choices=["elec", "noelec", "auto"],
    default="auto",
    help=(
        "Checkpoint type. "
        "'elec' means .meta is not required. "
        "'noelec' means .meta is required. "
        "'auto' accepts checkpoints with .index and .data files."
    )
)

parser.add_argument(
    "--outfile",
    type=str,
    default="checkpoint_mae_test.dat",
    help="Output summary file"
)

parser.add_argument(
    "--pred_dir",
    type=str,
    default="checkpoint_predictions",
    help="Directory to save optional per-checkpoint prediction files"
)

parser.add_argument(
    "--save_predictions",
    action="store_true",
    help="Save Energy_test_step_XXXX.dat for every checkpoint"
)

args = parser.parse_args()


# ============================================================
# Checkpoint discovery
# ============================================================
def find_complete_checkpoints(checkpoint_dir, ckpt_type="auto"):
    """
    Finds all complete checkpoints in checkpoint_dir.

    ckpt_type:
        elec:
            Requires:
                model.ckpt-N.index
                model.ckpt-N.data-00000-of-00001

            Does NOT require:
                model.ckpt-N.meta

        noelec:
            Requires:
                model.ckpt-N.index
                model.ckpt-N.meta
                model.ckpt-N.data-00000-of-00001

        auto:
            Accepts checkpoints with:
                model.ckpt-N.index
                model.ckpt-N.data-00000-of-00001

            This is useful when you do not want to care about .meta.

    Returns:
        [(step, checkpoint_prefix), ...]
    """

    if not os.path.isdir(checkpoint_dir):
        raise RuntimeError(
            "Checkpoint directory does not exist: {}".format(checkpoint_dir)
        )

    files = os.listdir(checkpoint_dir)

    steps = set()

    pattern = re.compile(
        r"model\.ckpt-(\d+)\.(index|meta|data-00000-of-00001)$"
    )

    for fname in files:
        match = pattern.match(fname)

        if match:
            steps.add(int(match.group(1)))

    checkpoints = []

    for step in sorted(steps):
        prefix = os.path.join(checkpoint_dir, "model.ckpt-{}".format(step))

        index_file = prefix + ".index"
        meta_file = prefix + ".meta"
        data_file = prefix + ".data-00000-of-00001"

        has_index = os.path.isfile(index_file)
        has_meta = os.path.isfile(meta_file)
        has_data = os.path.isfile(data_file)

        if ckpt_type == "elec":
            complete = has_index and has_data

        elif ckpt_type == "noelec":
            complete = has_index and has_meta and has_data

        elif ckpt_type == "auto":
            complete = has_index and has_data

        else:
            raise ValueError("Unknown ckpt_type: {}".format(ckpt_type))

        if complete:
            checkpoints.append((step, prefix))

    return checkpoints


checkpoints = find_complete_checkpoints(
    args.checkpoint_dir,
    ckpt_type=args.ckpt_type
)

if len(checkpoints) == 0:
    raise RuntimeError(
        "No complete checkpoints found in {} for ckpt_type='{}'.\n"
        "For elec, required files are:\n"
        "    model.ckpt-N.index\n"
        "    model.ckpt-N.data-00000-of-00001\n"
        "For noelec, required files are:\n"
        "    model.ckpt-N.index\n"
        "    model.ckpt-N.meta\n"
        "    model.ckpt-N.data-00000-of-00001".format(
            args.checkpoint_dir,
            args.ckpt_type
        )
    )

print("Found {} complete checkpoints in {}".format(
    len(checkpoints),
    args.checkpoint_dir
))
print("Checkpoint type:", args.ckpt_type)
print("First checkpoint:", checkpoints[0])
print("Last checkpoint :", checkpoints[-1])


# ============================================================
# Load dataset
# ============================================================
data = DataContainer(args.dataset)

data_provider = DataProvider(
    data,
    args.num_train,
    args.num_valid,
    args.batch_size,
    args.valid_batch_size,
    seed=args.seed
)

print("Number of test structures:", data_provider.ntest)


# ============================================================
# Build neural network
# ============================================================
nn = NeuralNetwork(
    F=args.num_features,
    K=args.num_basis,
    sr_cut=args.cutoff,
    num_blocks=args.num_blocks,
    num_residual_atomic=args.num_residual_atomic,
    num_residual_interaction=args.num_residual_interaction,
    num_residual_output=args.num_residual_output,
    use_electrostatic=(args.use_electrostatic == 1),
    use_dispersion=(args.use_dispersion == 1),
    s6=args.grimme_s6,
    s8=args.grimme_s8,
    a1=args.grimme_a1,
    a2=args.grimme_a2,
    activation_fn=shifted_softplus,
    seed=None,
    scope="neural_network"
)


# ============================================================
# Placeholders
# ============================================================
Eref = tf.placeholder(tf.float32, shape=[None, ], name="Eref")
Fref = tf.placeholder(tf.float32, shape=[None, 3], name="Fref")
Z = tf.placeholder(tf.int32, shape=[None, ], name="Z")
Dref = tf.placeholder(tf.float32, shape=[None, 3], name="Dref")
Qref = tf.placeholder(tf.float32, shape=[None, ], name="Qref")
R = tf.placeholder(tf.float32, shape=[None, 3], name="R")
idx_i = tf.placeholder(tf.int32, shape=[None, ], name="idx_i")
idx_j = tf.placeholder(tf.int32, shape=[None, ], name="idx_j")
batch_seg = tf.placeholder(tf.int32, shape=[None, ], name="batch_seg")


# ============================================================
# Model graph
# ============================================================
atomic_outputs = nn.atomic_properties(Z, R, idx_i, idx_j)

# Compatible with original and modified NeuralNetwork.py
Ea = atomic_outputs[0]
Qa = atomic_outputs[1]
Dij = atomic_outputs[2]

ef_outputs = nn.energy_and_forces_from_atomic_properties(
    Ea,
    Qa,
    Dij,
    Z,
    R,
    idx_i,
    idx_j,
    Qref,
    batch_seg
)

# Compatible with:
#   original: energy, forces
#   modified: energy, forces, E_disp
energy = ef_outputs[0]
forces = ef_outputs[1]

# Total predicted charge per structure
Qtot = tf.segment_sum(Qa, batch_seg)

# Dipole from predicted charges
QR = tf.stack(
    [
        Qa * R[:, 0],
        Qa * R[:, 1],
        Qa * R[:, 2]
    ],
    axis=1
)

D = tf.segment_sum(QR, batch_seg)


# ============================================================
# Helper functions
# ============================================================
def fill_feed_dict(batch):
    return {
        Eref: batch["E"],
        Fref: batch["F"],
        Z: batch["Z"],
        Dref: batch["D"],
        Qref: batch["Q"],
        R: batch["R"],
        idx_i: batch["idx_i"],
        idx_j: batch["idx_j"],
        batch_seg: batch["batch_seg"]
    }


def mae_rmse(ref, pred):
    ref = np.asarray(ref, dtype=float)
    pred = np.asarray(pred, dtype=float)

    diff = pred - ref

    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))

    return mae, rmse


def evaluate_checkpoint(sess, checkpoint_path, save_prediction_file=None):
    """
    Restore checkpoint and evaluate test set.

    Returns a dictionary with:
        E_mae_eV, E_rmse_eV
        F_mae_eVA, F_rmse_eVA
        D_mae, D_rmse
        Q_mae, Q_rmse
    """

    nn.restore(sess, checkpoint_path)

    E_ref_list = []
    E_pred_list = []

    F_ref_list = []
    F_pred_list = []

    D_ref_list = []
    D_pred_list = []

    Q_ref_list = []
    Q_pred_list = []

    for i in range(data_provider.ntest):

        batch = data_provider.get_test_data(i)
        feed_dict = fill_feed_dict(batch)

        E_pred, F_pred, D_pred, Q_pred = sess.run(
            [
                energy,
                forces,
                D,
                Qtot
            ],
            feed_dict=feed_dict
        )

        # Energy
        E_ref_list.append(
            float(np.asarray(batch["E"]).reshape(-1)[0])
        )
        E_pred_list.append(
            float(np.asarray(E_pred).reshape(-1)[0])
        )

        # Forces
        F_ref_list.append(
            np.asarray(batch["F"], dtype=float).reshape(-1)
        )
        F_pred_list.append(
            np.asarray(F_pred, dtype=float).reshape(-1)
        )

        # Dipole
        D_ref_list.append(
            np.asarray(batch["D"], dtype=float).reshape(-1)
        )
        D_pred_list.append(
            np.asarray(D_pred, dtype=float).reshape(-1)
        )

        # Total charge
        Q_ref_list.append(
            float(np.asarray(batch["Q"]).reshape(-1)[0])
        )
        Q_pred_list.append(
            float(np.asarray(Q_pred).reshape(-1)[0])
        )

    E_ref_arr = np.asarray(E_ref_list, dtype=float)
    E_pred_arr = np.asarray(E_pred_list, dtype=float)

    F_ref_arr = np.concatenate(F_ref_list)
    F_pred_arr = np.concatenate(F_pred_list)

    D_ref_arr = np.concatenate(D_ref_list)
    D_pred_arr = np.concatenate(D_pred_list)

    Q_ref_arr = np.asarray(Q_ref_list, dtype=float)
    Q_pred_arr = np.asarray(Q_pred_list, dtype=float)

    E_mae_eV, E_rmse_eV = mae_rmse(E_ref_arr, E_pred_arr)
    F_mae_eVA, F_rmse_eVA = mae_rmse(F_ref_arr, F_pred_arr)
    D_mae, D_rmse = mae_rmse(D_ref_arr, D_pred_arr)
    Q_mae, Q_rmse = mae_rmse(Q_ref_arr, Q_pred_arr)

    if save_prediction_file is not None:
        with open(save_prediction_file, "w") as f:
            f.write(
                "# index  E_ref_eV  E_pred_eV  error_eV  error_kcalmol  "
                "Q_ref_total  Q_pred_total\n"
            )

            for i, eref, epred, qref, qpred in zip(
                range(len(E_ref_arr)),
                E_ref_arr,
                E_pred_arr,
                Q_ref_arr,
                Q_pred_arr
            ):
                err = epred - eref

                f.write(
                    "{}  {:.12f}  {:.12f}  {:.12f}  {:.12f}  "
                    "{:.12f}  {:.12f}\n".format(
                        i,
                        eref,
                        epred,
                        err,
                        err * EV_TO_KCAL,
                        qref,
                        qpred
                    )
                )

    return {
        "E_mae_eV": E_mae_eV,
        "E_rmse_eV": E_rmse_eV,

        "F_mae_eVA": F_mae_eVA,
        "F_rmse_eVA": F_rmse_eVA,

        "D_mae": D_mae,
        "D_rmse": D_rmse,

        "Q_mae": Q_mae,
        "Q_rmse": Q_rmse,
    }


# ============================================================
# Evaluate all checkpoints
# ============================================================
if args.save_predictions:
    if not os.path.isdir(args.pred_dir):
        os.makedirs(args.pred_dir)

results = []

with tf.Session() as sess:

    for n, (step, ckpt_path) in enumerate(checkpoints, start=1):

        print(
            "Evaluating checkpoint {}/{}: step {}".format(
                n,
                len(checkpoints),
                step
            )
        )

        pred_file = None

        if args.save_predictions:
            pred_file = os.path.join(
                args.pred_dir,
                "Energy_test_step_{}.dat".format(step)
            )

        metrics = evaluate_checkpoint(
            sess,
            ckpt_path,
            save_prediction_file=pred_file
        )

        E_mae_kcal = metrics["E_mae_eV"] * EV_TO_KCAL
        E_rmse_kcal = metrics["E_rmse_eV"] * EV_TO_KCAL

        F_mae_kcal = metrics["F_mae_eVA"] * EV_TO_KCAL
        F_rmse_kcal = metrics["F_rmse_eVA"] * EV_TO_KCAL

        results.append(
            (
                step,
                ckpt_path,

                metrics["E_mae_eV"],
                E_mae_kcal,
                metrics["E_rmse_eV"],
                E_rmse_kcal,

                metrics["F_mae_eVA"],
                F_mae_kcal,
                metrics["F_rmse_eVA"],
                F_rmse_kcal,

                metrics["D_mae"],
                metrics["D_rmse"],

                metrics["Q_mae"],
                metrics["Q_rmse"],
            )
        )

        print(
            "step {:8d} | "
            "EMAE={: .6f} kcal/mol | "
            "ERMSE={: .6f} kcal/mol | "
            "FMAE={: .6f} kcal/mol/A | "
            "FRMSE={: .6f} kcal/mol/A | "
            "DMAE={: .6f} | "
            "DRMSE={: .6f} | "
            "QMAE={: .6f} | "
            "QRMSE={: .6f}".format(
                step,
                E_mae_kcal,
                E_rmse_kcal,
                F_mae_kcal,
                F_rmse_kcal,
                metrics["D_mae"],
                metrics["D_rmse"],
                metrics["Q_mae"],
                metrics["Q_rmse"],
            )
        )


# ============================================================
# Save summary file
# ============================================================
with open(args.outfile, "w") as f:
    f.write(
        "# step  checkpoint_path  "
        "EMAE_eV  EMAE_kcalmol  ERMSE_eV  ERMSE_kcalmol  "
        "FMAE_eVA  FMAE_kcalmolA  FRMSE_eVA  FRMSE_kcalmolA  "
        "DMAE  DRMSE  QMAE  QRMSE\n"
    )

    for row in results:
        f.write(
            "{}  {}  "
            "{:.12f}  {:.12f}  {:.12f}  {:.12f}  "
            "{:.12f}  {:.12f}  {:.12f}  {:.12f}  "
            "{:.12f}  {:.12f}  {:.12f}  {:.12f}\n".format(
                row[0],
                row[1],
                row[2],
                row[3],
                row[4],
                row[5],
                row[6],
                row[7],
                row[8],
                row[9],
                row[10],
                row[11],
                row[12],
                row[13],
            )
        )

print()
print("Saved:", args.outfile)


# ============================================================
# Save best checkpoint by energy MAE
# ============================================================
results_sorted = sorted(results, key=lambda x: x[3])
best = results_sorted[0]

best_file = "best_checkpoint_by_test_energy_mae.dat"

with open(best_file, "w") as f:
    f.write("# Best checkpoint by test-set energy MAE\n")
    f.write(
        "# step  checkpoint_path  "
        "EMAE_eV  EMAE_kcalmol  ERMSE_eV  ERMSE_kcalmol  "
        "FMAE_eVA  FMAE_kcalmolA  FRMSE_eVA  FRMSE_kcalmolA  "
        "DMAE  DRMSE  QMAE  QRMSE\n"
    )

    f.write(
        "{}  {}  "
        "{:.12f}  {:.12f}  {:.12f}  {:.12f}  "
        "{:.12f}  {:.12f}  {:.12f}  {:.12f}  "
        "{:.12f}  {:.12f}  {:.12f}  {:.12f}\n".format(
            best[0],
            best[1],
            best[2],
            best[3],
            best[4],
            best[5],
            best[6],
            best[7],
            best[8],
            best[9],
            best[10],
            best[11],
            best[12],
            best[13],
        )
    )

print("Saved:", best_file)
print()
print("Best checkpoint by test energy MAE:")
print("step            :", best[0])
print("checkpoint path :", best[1])
print("EMAE            : {:.8f} eV = {:.6f} kcal/mol".format(best[2], best[3]))
print("ERMSE           : {:.8f} eV = {:.6f} kcal/mol".format(best[4], best[5]))
print("FMAE            : {:.8f} eV/A = {:.6f} kcal/mol/A".format(best[6], best[7]))
print("FRMSE           : {:.8f} eV/A = {:.6f} kcal/mol/A".format(best[8], best[9]))
print("DMAE            : {:.8f}".format(best[10]))
print("DRMSE           : {:.8f}".format(best[11]))
print("QMAE            : {:.8f}".format(best[12]))
print("QRMSE           : {:.8f}".format(best[13]))
