# CUDA Neural Network

A from-scratch GPU-accelerated feedforward neural network trained on MNIST, written in CUDA C++. Forward passes use **cuBLAS SGEMM/SGEMV** for batched matrix math; backward passes use custom **warp-shuffle reduction kernels** for input-hidden gradient accumulation. No deep learning frameworks — just raw CUDA, cuBLAS, and math.

---

## Architecture

```
Input Layer        Hidden Layer       Output Layer
  784 units   →     128 units    →     10 units
 (28×28 px)      (sigmoid + bias)   (digit 0–9)
```

- **Activation:** sigmoid on every layer
- **Weight init:** Xavier uniform — `±sqrt(6 / (fan_in + fan_out))`
- **Bias:** encoded as a fixed `-1.0` neuron appended to each layer's activation vector
- **Batch size:** configurable (default 32)
- **Loss:** implicit MSE via output-error gradient `o*(1-o)*(target-o)`

---

## How the GPU is Used

### Forward Pass — cuBLAS GEMM/GEMV

Single-sample inference uses `cublasSgemv`; batched training uses `cublasSgemm`. Both paths:

1. Pack inputs into a flat row-major device buffer
2. Multiply against the weight matrix on-device
3. Apply `sigmoid_inplace` kernel in-place — one thread per activation, fused with `__expf`

```
Layer 1:  d_output1 (H×B) = d_w1 (H×I+1) · d_input (I+1×B)   → sigmoid
Layer 2:  d_output2 (O×B) = d_w2 (O×H+1) · d_hidden (H+1×B)  → sigmoid
```

### Backward Pass — Custom CUDA Kernels

Input-hidden gradients are computed by `back_prop_kernel` (single) and `back_prop_kernel_batch` (batch):

- **One CUDA block per hidden unit** (or per `batch × hidden_unit` pair in batch mode)
- Threads handle the weighted sum over output units with a **warp-level `__shfl_xor_sync` reduction** — no shared memory needed for the reduction step
- Batch mode uses **`atomicAdd`** to accumulate gradients across the batch dimension
- Hidden-output weight deltas are accumulated on the CPU; input-hidden deltas on the GPU

### Weight Update — `weight_update_kernel`

```cuda
weights[i] += deltas[i];
deltas[i]   = 0.f;      // reset in the same pass
```

A lazy **`weightsDirty` flag** avoids redundant host→device weight uploads between steps.

---

## File Structure

```
.
├── main.cpp                   # Entry point — loads data, constructs network, runs trainer
├── neuralNetwork.h/.cu        # Network class: forward pass, accuracy eval, weight I/O
├── neuralNetworkTrainer.h/.cu # Trainer class: backprop kernels, training loop, logging
├── dataReader.h/.cpp          # CSV loader — splits data into train/gen/validation sets
├── dataEntry.h                # dataEntry and trainingDataSet structs
├── CycleTimer.h               # High-resolution wall-clock timer (POSIX)
├── exclusiveScan.cu_inl       # Exclusive scan utility (parallel prefix sum)
├── Makefile                   # nvcc + g++ build
└── NN_Cuda_SyedZainRaza.pdf   # Project report with design decisions and benchmarks
```

---

## Requirements

| Dependency | Version |
|------------|---------|
| CUDA Toolkit | ≥ 10.0 |
| cuBLAS | ships with CUDA |
| g++ | ≥ 7 (C++14) |
| GPU | Compute Capability ≥ 7.5 (sm_75) |

To target an older GPU, change `-arch=sm_75` in the Makefile to match your device (e.g. `sm_61` for Pascal, `sm_86` for Ampere).

---

## Build

```bash
make          # produces ./neural_network
make clean    # remove build artifacts
```

The Makefile compiles `.cu` files with `nvcc -O3` and `.cpp` files with `g++ -O3`, then links everything together with `-lcublas`.

---

## Dataset

The network expects MNIST in CSV format:

```
label,pixel_0,pixel_1,...,pixel_783
5,0,0,0,...,255,128,...
```

Download:

```bash
# Kaggle MNIST CSV (recommended)
kaggle competitions download -c digit-recognizer

# Or from the web
wget https://www.openml.org/data/get_csv/52667/mnist_784.arff  # then convert to CSV
```

Place `mnist_train.csv` in the working directory before running.

---

## Run

```bash
./neural_network
```

Default config (set in `main.cpp`):

| Parameter | Value |
|-----------|-------|
| Input units | 784 |
| Hidden units | 128 |
| Output units | 10 |
| Batch size | 32 |
| Learning rate | 0.01 |
| Max epochs | 100 |
| Early stop accuracy | 90% |
| Log file | `training_log.csv` |

Training prints per-epoch timing — total, forward, and backprop wall time:

```
---------------------------------------------------------
Found 1 CUDA device(s)
Device 0: NVIDIA GeForce RTX 2080
   SMs:        46
   Global mem: 8192 MB
   CUDA Cap:   7.5
---------------------------------------------------------

 Training Starts:
----
 LR: 0.01  MaxEpochs: 100  BatchMode: 1
 Inputs: 784  Hidden: 128  Outputs: 10
----

Epoch 0 — Total: 1.2341s  Forward: 0.4821s  Backprop: 0.7510s
Epoch 0  Train: 62.4%  Gen: 59.1%
Epoch 1 — Total: 1.1982s  Forward: 0.4734s  Backprop: 0.7241s
...

Training Complete — Elapsed Epochs: 47
 Validation Accuracy: 91.3%

Total program time: 58.4s
```

---

## Customizing the Network

All parameters are constructor arguments — no config files needed:

```cpp
// neuralNetwork(inputs, hidden, outputs, batchSize)
neuralNetwork network(784, 256, 10, 64);

// setTrain(learningRate, useBatchMode)
trainer.setTrain(0.005, true);

// setStop(maxEpochs, targetAccuracy%)
trainer.setStop(200, 95.0);
```

To add more hidden layers, extend `neuralNetwork` with additional weight matrices and additional `cublasSgemm` + `sigmoid_inplace` calls in `feedForwardBatch`.

---

## GPU Memory Layout

| Buffer | Shape | Owner |
|--------|-------|-------|
| `d_input` | `B × (I+1)` | `neuralNetwork` |
| `d_hidden` | `B × (H+1)` | `neuralNetwork` |
| `d_output1` | `B × H` | `neuralNetwork` |
| `d_output2` | `B × O` | `neuralNetwork` |
| `d_w1` | `(I+1) × H` | `neuralNetwork` |
| `d_w2` | `(H+1) × O` | `neuralNetwork` |
| `d_dInp` | `(I+1) × H` | `nnTrain` |
| `d_dOut` | `(H+1) × O` | `nnTrain` |
| `d_oErrG` | `B × (O+1)` | `nnTrain` |

`B` = batch size, `I` = inputs, `H` = hidden, `O` = outputs.

---

## References

- [cuBLAS Library Documentation](https://docs.nvidia.com/cuda/cublas/)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- LeCun et al., "Gradient-Based Learning Applied to Document Recognition" (1998) — MNIST
- Xavier Glorot & Yoshua Bengio, "Understanding the difficulty of training deep feedforward neural networks" (2010) — weight initialization
