"""Draw the saved PennyLane QCBM architecture using Qiskit."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qprior-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qiskit
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

ROOT = Path(__file__).resolve().parent


def layer_circuit(n, layer, params=None):
    circuit = QuantumCircuit(n, name=f"Layer {layer + 1}")
    for wire in range(n):
        for axis, gate in enumerate((circuit.rx, circuit.ry, circuit.rz)):
            angle = (Parameter(f"t{wire}{'xyz'[axis]}") if params is None
                     else float(params[layer, wire, axis]))
            gate(angle, wire)
    for wire in range(n - 1):
        circuit.cx(wire, wire + 1)
    if n > 2:
        circuit.cx(n - 1, 0)
    return circuit


def save_drawing(circuit, stem, title, note, fold=-1):
    fig = circuit.draw(output="mpl", fold=fold, initial_state=True,
                       style={"name": "iqp", "fontsize": 10, "subfontsize": 8})
    fig.suptitle(title, fontsize=14, y=.995)
    fig.text(.5, .012, note, ha="center", fontsize=9)
    fig.subplots_adjust(top=.94, bottom=.075)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT /
                        "models/qprior_winning/static_v1_corrected/cond_user_itemtype")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/research_graphs/circuit")
    args = parser.parse_args()
    report = json.loads((args.model_dir / "qcbm_report.json").read_text())
    params = np.load(args.model_dir / "qcbm_state.npz")["params"]
    n, layers = report["n_qubits"], report["layers"]
    assert params.shape == (layers, n, 3)
    full = QuantumCircuit(n, name="Trained QCBM")
    overview = QuantumCircuit(n)
    for layer in range(layers):
        block = layer_circuit(n, layer, params)
        full.compose(block, inplace=True)
        overview.append(block.to_gate(label=f"Layer {layer+1}"), range(n))

    # PennyLane wire 0 is the most significant bit; Qiskit qubit 0 is the least.
    probabilities = Statevector.from_instruction(full).probabilities(qargs=list(reversed(range(n))))
    learned = np.load(args.model_dir / "qcbm_prior.npy")
    expected = probabilities[:len(learned)]
    expected /= expected.sum()
    max_error = float(np.max(np.abs(expected - learned)))
    assert np.allclose(expected, learned, atol=1e-10, rtol=1e-8), max_error
    assert full.num_parameters == 0
    assert full.count_ops()["cx"] == layers * n
    args.out_dir.mkdir(parents=True, exist_ok=True)
    overview.measure_all()
    save_drawing(overview, args.out_dir / "qcbm_overview",
                 f"Current QCBM: {n} qubits | {layers} layers | {params.size} trained angles",
                 "Each layer: RX, RY, RZ on every qubit, then ordered ring CNOTs. Read out in the Z basis.")
    one_layer = layer_circuit(n, 0)
    save_drawing(one_layer, args.out_dir / "qcbm_one_layer",
                 "Inside one layer: rotations followed by an ordered CNOT ring",
                 "t0x, t0y, t0z, ... are independent angles; each of the 6 layers has its own 36 angles.")
    measured = full.copy()
    measured.measure_all()
    save_drawing(measured, args.out_dir / "qcbm_full_trained",
                 "Complete trained QCBM (angles in radians)",
                 "6 layers | 216 single-qubit rotations | 72 CNOTs | checkpoint epoch 300", fold=38)
    (args.out_dir / "qcbm_full_trained.qasm").write_text(qasm3.dumps(measured))
    (args.out_dir / "verification.json").write_text(json.dumps({
        "model_dir": str(args.model_dir), "qiskit_version": qiskit.__version__,
        "n_qubits": n, "layers": layers, "trainable_angles": params.size,
        "gate_counts_without_measurement": dict(full.count_ops()),
        "max_probability_error_vs_saved_pennylane_model": max_error,
        "probability_order": "q0 is most significant, matching PennyLane",
    }, indent=2))
    (args.out_dir / "README.md").write_text(
        "# Current QCBM drawn with Qiskit\n\n"
        "Source: `train_winning_qprior.py`, corrected static-v1 saved checkpoint. "
        "The overview contains six composite gates; the one-layer drawing expands "
        "the exact RX/RY/RZ and ordered ring CNOT structure. "
        "The full drawing and OpenQASM 3 file contain all trained angles. "
        "Measurements illustrate Z-basis readout: the original exact simulator "
        "returns probabilities, while the finite-shot variant samples the saved distribution.\n\n"
        "Reproduce: `python3 draw_qcbm_qiskit.py` (requires qiskit, pylatexenc, "
        "matplotlib, numpy). The drawing script checks its statevector against "
        "the saved PennyLane output, correcting the qubit ordering convention.\n")
    print(json.dumps({"output": str(args.out_dir), "max_probability_error": max_error}))


if __name__ == "__main__":
    main()
