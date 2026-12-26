# 🧠 32-Bit RISC-V AI SoC (`CV32E40P` + `INT8` KWS Accelerator) — TEKNOFEST 2026 Chip Design Competition

<p align="left">
  <img src="https://img.shields.io/badge/Tools-OpenLane_%7C_SkyWater_130nm_%7C_UVM_%7C_Spike_ISS-blue" alt="Tools" />
  <img src="https://img.shields.io/badge/Core-CV32E40P_RISC--V_%7C_32--bit_4--Stage-orange" alt="Core" />
  <img src="https://img.shields.io/badge/Domain-Edge_AI_SoC_%7C_TEKNOFEST_2026-purple" alt="Domain" />
  <img src="https://img.shields.io/badge/Target_Speedup-12x_(4--MAC_+_Pipeline)_%7C_100--150_MHz-brightgreen" alt="Performance" />
</p>

---

## 📌 Project Overview

Designed by Team **WM_MIKRO** (Karabük University, Application ID `4822637`) for the **TEKNOFEST 2026 Chip Design Competition** (*Microcontroller Design Category*), this project architects, models, and verifies an open-source, microcontroller-class **System-on-Chip (SoC)** tailored for low-power edge AI keyword spotting (KWS). Built on the **PULPissimo** platform, the SoC integrates the `32-bit` **CV32E40P** RISC-V processor core, an **AXI4 / AXI-Lite** interconnect, a zero-CPU-load **uDMA** subsystem, essential peripherals, and a custom quantized (`INT8`) **Tiny Conv Hardware Accelerator (HWPE)** targeting the **TensorFlow Lite Micro Speech** model. The design follows a full RTL-to-GDSII open-source ASIC flow using **OpenLane**, **Yosys**, **OpenSTA**, and the **SkyWater `130 nm` PDK**, backed by a 4-layer self-checking verification plan (**UVM** + **Spike ISS**). Architectural roadmapping projects a **`12×` compute speedup** and **`100–150 MHz` `Fmax`** by scaling the baseline `1`-MAC accelerator to `4` parallel MAC units with a `3-stage` pipeline.

---

## ⚙️ System Specifications & Design Parameters

### Core SoC & Memory Map (`Memory-Mapped I/O`)

| Address Base | Subsystem / Block | Capacity / Configuration | Role |
| :---: | :--- | :---: | :--- |
| `0x0000_0000` | **BootROM** | `512 B`–`1 kB` | First-stage autonomous bootloader (configures QSPI Flash) |
| `0x1000_0000` | **Instruction Memory** | `8 kB` | Stores executable firmware loaded from external QSPI Flash |
| `0x2000_0000` | **Data Memory** | `8 kB` | Runtime stack, heap, and system data |
| `0x3000_0000` | **AI Accelerator (`Tiny Conv`)** | `30 kB` dedicated block | CSR control registers, interrupt status, and local KWS buffers |
| `0x4000_0000` | **Peripherals** | AXI/AXI-Lite + APB-to-AXI Bridge | `GPIO`, `Timer`, `Dual UART`, `I2C`, `QSPI`, `JTAG` |

### Processor & Peripheral Subsystem

| Block | Pin / Config | Protocol / Speed | Technical Capacity & System Role |
| :--- | :--- | :--- | :--- |
| **CV32E40P Core** | `32-bit`, `4-stage` pipeline | RISC-V ISA (OpenHW Group) | System control, C/C++ firmware execution, CSR & ISR handling |
| **uDMA Subsystem** | Autonomous DMA engine | PULPissimo native | Offloads peripheral-to-memory data transfers with zero CPU load |
| **GPIO** | `32-pin` array | Digital I/O | `16` fixed inputs, `16` fixed outputs for external hardware interfacing |
| **Standard Timer** | Internal timer | AXI / APB (via bridge) | Cycle counting, synchronization, and competition compliance |
| **UART ×2 (`Dual UART`)** | `2` independent channels | Asynchronous serial | Channel 1: general logging; Channel 2: dedicated AI data streaming |
| **I2C Master** | `SCL` / `SDA` pins | Synchronous I2C (`400 kHz`) | Fixed reference clock for stable external sensor communication |
| **QSPI Master** | `4` data lines, `CS`, `CLK` | SPI (`x1`, `x2`, `x4 SDR`) | `256-byte` page read/write for fast autonomous Flash booting |
| **JTAG TAP** | Test Access Port | `IEEE 1149.1` | Boundary scan, register monitoring, and FPGA hardware debugging |

### AI Accelerator (`Tiny Conv` HWPE) Specifications

| Parameter | Specification |
| :--- | :--- |
| **Target Model** | Quantized **TensorFlow Lite Micro Speech** (`8-bit INT8`, `4` output classes) |
| **Data RAM** | `6 KB` True Dual-Port RAM (`1,960 B` input features + `4,000 B` intermediate results) |
| **Weight ROM** | `16.6 KB` Single-Port ROM (read-only quantized model weights) |
| **SoC Shared Memory** | `30 kB` dedicated block over RTL-level buses |
| **Compute Datapath** | `8-bit INT8` multiplier + adder, `32-bit` accumulator, bit-shift & saturation clamping |
| **Control & Synchronization** | FSM-sequenced layer execution with asynchronous completion interrupt to CPU |

---

## 🏗️ System Architecture & Methodology

### 1. SoC Integration, Autonomous Boot & uDMA Strategy
The **CV32E40P** core connects to on-chip SRAM, the **AI Accelerator**, and memory-mapped peripherals via an **AXI4-compatible interconnect**, supplemented by an **APB-to-AXI Bridge** for legacy timer IP. On reset, the core executes the **BootROM** first-stage bootloader (`512 B`–`1 kB`), configures the **QSPI Master**, copies the **RISC-V GCC**-compiled firmware from external QSPI Flash into the `8 kB` instruction memory, and hands off control to the main application. The integrated **uDMA** handles peripheral-to-memory transfers independently so the processor can enter sleep mode during continuous audio streaming.

<p align="center">
  <img src="media/soc_block_diagram_en.jpeg" alt="32-bit CV32E40P RISC-V SoC Block Diagram with AXI4 Interconnect and AI Accelerator" width="90%" />
</p>

<p align="center">
  <img src="media/udma_data_transfer_comparison.jpeg" alt="uDMA Zero-Load Data Transfer Strategy vs Conventional Core Polling" width="90%" />
</p>

### 2. Quantized KWS Model & HWPE Memory Architecture
The custom **HWPE** accelerator executes the **TFLite Micro Speech** inference pipeline without burdening the main CPU core:
- **`Reshape_1` → `Reshape`:** Transforms raw `1×1960` audio features into a `1×49×40×1` spectrogram tensor.
- **`DepthwiseConv2D`:** Weights `<1×10×8×8>`, bias `<8>`, `depth_multiplier = 8`, `stride_h = 2`, `stride_w = 2` → outputs `1×25×20×8` (`4,000` elements × `80` filter weights = `320,000` MAC operations).
- **`ReLU` → `FullyConnected`:** Weights `<4×4000>`, bias `<4>` → outputs `1×4` (`16,000` MAC operations).
- **`Softmax` (`beta = 1`) / `ArgMax`:** Produces final `1×4` keyword classification and raises an asynchronous interrupt for the RISC-V ISR to read and transmit via the dedicated UART TX port.

<p align="center">
  <img src="media/tflite_micro_speech_model_detailed.jpg" alt="Detailed TFLite Micro Speech Neural Network Architecture and Tensor Shapes" width="85%" />
</p>

<p align="center">
  <img src="media/ai_accelerator_hwpe_memory_integration.jpeg" alt="HWPE AI Accelerator Shared 30 KB Dedicated Memory Integration" width="90%" />
</p>

<p align="center">
  <img src="media/ai_dataflow_and_interrupt_sync_cycle.jpeg" alt="AI Inference Dataflow and Asynchronous Interrupt Synchronization Cycle" width="90%" />
</p>

### 3. Open-Source ASIC Flow & 4-Layer Verification Plan
Physical implementation follows the **OpenLane** RTL-to-GDSII flow on the **SkyWater `130 nm` PDK**:
1. **RTL Design:** Verilog/SystemVerilog modeling of CPU, peripherals, and HWPE accelerator.
2. **Functional Verification:** RTL simulation and directed boot/MMIO tests.
3. **Logic Synthesis:** Gate-level netlist generation via **Yosys**.
4. **Static Timing Analysis (STA):** Timing closure checks via **OpenSTA**.
5. **Place & Route (P&R):** Standard-cell placement and routing in **OpenLane**.
6. **Physical Verification:** **DRC** and **LVS** sign-off before `GDSII` export.

<p align="center">
  <img src="media/verification_methodology_pyramid.jpg" alt="4-Layer Self-Checking Verification Methodology Pyramid" width="88%" />
</p>

---

## 📊 Results & Performance Analysis

### AI Accelerator Architectural Scaling (Projected)

To overcome the `320,000` (`DepthwiseConv2D`) + `16,000` (`FullyConnected`) iteration bottleneck and single-cycle combinational path limit (`25–50 MHz`), the design defines a four-stage scaling roadmap combining **spatial parallelism** (`4` parallel MACs) and **temporal parallelism** (`3-stage` pipeline):

| Metric | Baseline (`1` MAC) | `4` Parallel MACs | `3-Stage` Pipeline | Target (`4` MACs + `3-Stage` Pipeline) |
| :--- | :---: | :---: | :---: | :---: |
| **Parallelism Method** | None | Spatial parallelism | Temporal parallelism | **Spatial + Temporal combined** |
| **MAC Compute Units** | `1` unit | `4` parallel MACs | `1` unit | **`4` parallel MACs** |
| **Supported `Fmax`** | `25–50 MHz` | `25–50 MHz` | `100–150 MHz` | **`100–150 MHz`** |
| **Flip-Flop Area (Registers)** | `~196` registers | `~280` registers | `~280` registers | **`~414` registers** |
| **Total Speedup Factor** | `1×` | `4×` | `3×` | **`12×`** |

<p align="center">
  <img src="media/ai_accelerator_optimization_performance_table.jpg" alt="Projected AI Accelerator Performance Scaling Table" width="90%" />
</p>

### Competition Execution Timeline (2026)

| Phase | Schedule | Key Deliverables |
| :--- | :--- | :--- |
| **OTR (Preliminary Design)** | Until `March 16, 2026` | Baseline AI Accelerator (`1`-MAC) & Preliminary Design Report |
| **DTR (Detail Design)** | `March 17 – May 15, 2026` | RISC-V integration, `4`-MAC + `3-stage` pipeline optimization & DTR |
| **Final Phase** | `May 16 – July 31, 2026` | FPGA prototyping, UVM verification, OpenLane ASIC flow & `GDSII` |
| **Competition** | `August – September 2026` | Final presentation and evaluation |

### Verification & Physical Implementation Targets

| Metric | Status / Target |
| :--- | :--- |
| **AI Inference Error Margin (vs. Spike ISS)** | `< 10%` target (self-checking) |
| **Post-Synthesis Area (`µm²`) & Power (`mW`)** | `[TBD]` (pending OpenLane synthesis) |
| **Post-Route `Fmax` (OpenSTA)** | `[TBD]` (target `100–150 MHz`) |
| **FPGA Utilization (`LUT` / `FF` / `BRAM` / `DSP`)** | `[TBD]` (Final Phase) |
| **DRC / LVS Sign-Off & `GDSII` Generation** | `[TBD]` (Final Phase) |

---

## 🧠 Engineering Insights, Trade-Offs & Notes

1. **Why `4` Parallel MACs Over Larger Arrays:** Choosing `4` parallel MAC units cleanly divides both the `320,000` **DepthwiseConv2D** operations and `16,000` **FullyConnected** operations with zero idle lanes, while keeping register overhead modest (`~414` flip-flops combined with pipelining vs. `~196` baseline).
2. **Breaking the Critical Path with a `3-Stage` Pipeline:** Running all four sequential MAC operations in a single clock cycle caps the baseline accelerator at `25–50 MHz`. Inserting pipeline registers increases flip-flop count modestly (`~196` → `~280` registers for `1` MAC) while unlocking a `3×` clock-frequency boost (`100–150 MHz`), compounding with `4` parallel MACs for **`12×` total throughput**.
3. **Dual-UART & uDMA Decoupling:** Separating general system logging (`UART 1`) from continuous AI data streaming (`UART 2`) eliminates serial bandwidth contention. Pairing this with **uDMA** and interrupt-driven wake-up minimizes active CPU cycles and dynamic power during audio capture.
4. **Split Memory Hierarchy for Deterministic Access:** Isolating read-only model weights (`16.6 KB` Single-Port ROM) from read/write activations (`6 KB` True Dual-Port RAM holding `1,960 B` input features and `4,000 B` intermediate results) prevents structural memory hazards and avoids unnecessary area/power overhead from an all-SRAM implementation.
5. **Pre-Silicon Sign-Off Discipline:** Combining **UVM** (`AXI`/`AXI-Lite` Driver, Monitor, Scoreboard), SPI Flash VIP boot simulation, and **Spike ISS** golden-model comparison catches protocol, boot, and quantization errors before committing to FPGA bring-up and **SkyWater `130 nm`** physical implementation.

---

## 📂 Repository Structure & Downloads

* 📄 **[Download Preliminary Design Report (PDF)](files/2026_OTR_Cip_Tasarim_Yarismasi_Mikrodenetleyici_Tasarim%20V3.1%20.pdf)** *(Team WM_MIKRO OTR v3.1)*
* 🖼️ **`media/`** - English & Turkish SoC block diagrams, uDMA transfer comparison, HWPE `30 kB` memory integration, AI interrupt sync cycle, detailed/simple TFLite Micro Speech model graphs, peripheral specs, 4-layer verification pyramid, and projected `12×` MAC/pipeline performance table.
* 📂 **`files/`** - `2026_OTR_Cip_Tasarim_Yarismasi_Mikrodenetleyici_Tasarim V3.1 .pdf`, `RISC-V_AI_SoC_Design.pdf`, and `TEKNOFEST_2026_MCU_Architecture_Selection.pdf`.
* 🔗 **RTL / FPGA Companion Repository:** [MohamadMounir/RISCV-SOC-FPGA](https://github.com/MohamadMounir/RISCV-SOC-FPGA)

### Team (`WM_MIKRO` — Karabük University)
- **Wis Alibrahim** — Team Captain *(Mechatronics Engineering)*
- **Mohamad Abbara** — Technical Lead / Vice Captain *(Electrical-Electronics Engineering)*
- **Ola Shkair** — AI & Algorithm Development *(Electrical-Electronics Engineering)*
- **Hassan Hatem** — Hardware Development *(Electrical-Electronics Engineering)*
- **Mohamad Sidahmed** — System Integration & Testing *(Electrical-Electronics Engineering)*

---

### Missing / Pending Values (`[TBD]`)
- OpenLane/Yosys post-synthesis cell count, die area (`µm²`), and dynamic/static power (`mW`).
- OpenSTA post-route timing sign-off (`Fmax` and slack).
- FPGA prototype utilization (`LUT`, `FF`, `BRAM`, `DSP`) and measured KWS inference latency/accuracy.
- Final `DRC`/`LVS` sign-off reports and `GDSII` metrics (scheduled for DTR and Final phases).
